"""Ordinary FP32 model and suffix; no differentiated or stabilized operations."""
from contextlib import contextmanager
from collections import Counter, defaultdict
import hashlib
import time

import torch
import torch.nn.functional as F
from quantizer import encode_activation, decode_activation


def quant(x):
    return decode_activation(*encode_activation(x, 'a8'))


from ordered import linear as linear_ordered, norm

def unused_original_norm(x):
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-8)


class Meter:
    def __init__(self, device='cpu'):
        self.device = str(device)
        self.counts = Counter()
        self.seconds = defaultdict(float)
        self.role = 'unclassified'
        self._timing_stack = []

    def sync(self):
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()

    @contextmanager
    def section(self, role):
        old = self.role
        self.role = role
        self.sync()
        start = time.perf_counter()
        self._timing_stack.append(0.)
        try:
            yield
        finally:
            self.sync()
            elapsed = time.perf_counter() - start
            child_time = self._timing_stack.pop()
            self.seconds[role] += elapsed-child_time
            if self._timing_stack:
                self._timing_stack[-1] += elapsed
            self.role = old

    def add(self, kind, layer, batch, count=1):
        self.counts[f'{self.role}/{kind}/l{layer}/B{batch}'] += count

    def report(self):
        return dict(seconds=dict(self.seconds), calls=dict(self.counts))


class Network:
    """Same graph as v6, generalized only for small correctness fixtures."""
    def __init__(self, codes, scales, meter=None):
        self.codes = [c.detach().clone() for c in codes]
        self.scales = scales.detach().clone()
        assert len(codes) >= 2 and len(codes) % 2 == 0
        assert all(c.dtype == torch.int8 and bool((c.abs() <= 1).all()) for c in codes)
        assert len(scales) == len(codes) and bool((scales > 0).all())
        self.blocks = (len(codes) - 2) // 2
        self.last = len(codes) - 1
        self.version = 0
        self.meter = meter or Meter(codes[0].device)
        self._mats = [c.float() * s for c, s in zip(self.codes, self.scales)]

    def digest(self):
        return hashlib.sha256(b''.join(c.cpu().numpy().tobytes() for c in self.codes)
                              + self.scales.cpu().numpy().tobytes()).hexdigest()

    @torch.no_grad()
    def forward(self, x, trace=False):
        self.meter.add('full', 0, len(x))
        t = dict(inputs=[], outputs=[], prequant=[], a8=[], a8scale=[], residuals=[],
                 merges=[], norms=[], relu=[], version=self.version)

        def lin(z, l):
            q = quant(z)
            o = linear_ordered(q, self._mats[l])
            self.meter.add('linear', l, len(x))
            if trace:
                codes, scale = encode_activation(z, 'a8')
                t['prequant'].append(z)
                t['a8'].append(codes)
                t['a8scale'].append(scale)
                t['inputs'].append(q)
                t['outputs'].append(o)
            return o

        h = lin(x, 0)
        for b in range(self.blocks):
            n = norm(h)
            a = lin(n, 1 + 2*b)
            r = F.relu(a)
            if trace:
                t['residuals'].append(h)
                t['norms'].append(n)
                t['relu'].append(r)
            h = h + .5 * lin(r, 2 + 2*b)
            if trace:
                t['merges'].append(h)
        n = norm(h)
        z = lin(n, self.last)
        if trace:
            t['norms'].append(n)
            t['logits'] = z
            return t
        return z

    @torch.no_grad()
    def suffix(self, output, layer, t):
        if t['version'] != self.version:
            raise RuntimeError('Stale trace after model change')
        self.meter.add('suffix', layer, len(output))
        if layer == self.last:
            return output

        def lin(z, l):
            self.meter.add('linear', l, len(output))
            return linear_ordered(quant(z), self._mats[l])

        if layer == 0:
            h, start = output, 0
        elif layer % 2:
            b = (layer - 1) // 2
            h = t['residuals'][b] + .5 * lin(F.relu(output), layer + 1)
            start = b + 1
        else:
            b = (layer - 2) // 2
            h = t['residuals'][b] + .5 * output
            start = b + 1
        for b in range(start, self.blocks):
            h = h + .5 * lin(F.relu(lin(norm(h), 1+2*b)), 2+2*b)
        return lin(norm(h), self.last)

    def inject(self, t, layer, receiver, d):
        output = t['outputs'][layer].clone()
        output[:, receiver] += d
        return self.suffix(output, layer, t)

    @contextmanager
    def changed(self, edges):
        """Edges are (layer, receiver, source, delta); rollback even on exception."""
        keys = [(l, v, u) for l, v, u, _ in edges]
        if len(keys) != len(set(keys)):
            raise ValueError('Repeated edge')
        for l, v, u, d in edges:
            if d not in (-1, 1) or not -1 <= int(self.codes[l][v, u]) + d <= 1:
                raise ValueError('Illegal non-adjacent ternary transition')
        old = [(l, v, u, int(self.codes[l][v, u])) for l, v, u, _ in edges]
        saved_mats = self._mats.copy()
        version = self.version
        try:
            for l, v, u, d in edges:
                self.codes[l][v, u] += d
            for l in set(e[0] for e in edges):
                self._mats[l] = self.codes[l].float() * self.scales[l]
            self.version += 1
            yield
        finally:
            for l, v, u, value in old:
                self.codes[l][v, u] = value
            self._mats = saved_mats
            self.version = version

    def commit(self, edges):
        with self.changed(edges):
            codes = [c.clone() for c in self.codes]
        self.codes = codes
        self._mats = [c.float()*s for c, s in zip(codes, self.scales)]
        self.version += 1


def reachability(net):
    """Boolean weight graph only: omit RMSNorm/A8 coupling, never cut ReLU."""
    c = [x.cpu() != 0 for x in net.codes]
    result = [None] * len(c)
    result[-1] = torch.eye(c[-1].shape[0], dtype=torch.bool)
    h = c[-1].T.clone()
    for b in reversed(range(net.blocks)):
        i, j = 1 + 2*b, 2 + 2*b
        result[j] = h.clone()
        result[i] = (c[j].T.int() @ h.int()) > 0
        h = h | ((c[i].T.int() @ result[i].int()) > 0)
    result[0] = h
    return result
