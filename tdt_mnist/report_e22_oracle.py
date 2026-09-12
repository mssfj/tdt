"""Independent raw-vote replay, trained-state Oracle verification and E22 report."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import run_e21_oracle as previous
from counter_retention import POLICIES, numpy_accumulate

HERE = Path(__file__).resolve().parent
if HERE.name == 'sources':
    HERE = HERE.parents[2]
OLD = HERE/'results/e21-oracle-20260912-r3'
base = previous.base
read = previous.read_csv


def select(weights, idx, c, counts, scale):
    current = weights[idx].astype(np.int64)
    score = np.full((len(idx), 2), -np.inf, dtype=np.float32)
    targets = np.zeros((len(idx), 2), dtype=np.int8)
    for edge in (0, 1):
        direction = np.where(current == edge-1, 1, -1)
        support = c[:, edge].astype(np.float32)*direction.astype(np.float32)
        eligible = ((current == edge-1) | (current == edge)) & (support >= 8)
        value = support*np.float32(scale)/np.maximum(counts[:, edge], 1).astype(np.float32)
        score[:, edge] = np.where(eligible, value, -np.inf)
        targets[:, edge] = np.where(current == edge-1, edge, edge-1)
    choice = np.argmax(score, axis=1)
    best = score[np.arange(len(idx)), choice]
    eligible = np.flatnonzero(np.isfinite(best))
    chosen = eligible[np.argsort(-best[eligible], kind='stable')[:32]]
    proposal = weights.copy()
    proposal[idx[chosen]] = targets[chosen, choice[chosen]]
    return proposal


def audit_run(root, condition, seed, vx, vy, ox, oy):
    out = root/'runs'/f'{condition}-seed{seed}'
    summary = json.loads((out/'summary.json').read_text())
    assert summary['complete'] and summary['oracle_events'] == 60
    cfg = json.loads((out/'config.json').read_text())
    assert cfg['measurements'] == 128 and cfg['max_fires'] == 32 and cfg['threshold'] == 8
    assert tuple(cfg['policy']) == POLICIES[condition]
    ls = np.load(out/'candidate_losses.npy', mmap_mode='r')
    ix = np.load(out/'selected_indices.npy', mmap_mode='r')
    raw = np.load(out/'encoded_votes.npy', mmap_mode='r')
    assert ls.shape == (3000, 256) and ix.shape == (3000, 128) and raw.shape == (3000, 128, 128)
    assert np.isfinite(ls).all() and int(raw.max()) <= 5
    metrics, firing = read(out/'metrics.csv'), read(out/'firing.csv')
    assert len(metrics) == len(firing) == 3000
    m = base.ResidualTDT(seed, 8, 76, 'a8')
    w = m.weights.numpy().copy()
    c = np.zeros((len(w), 2), dtype=np.int8)
    counts = np.zeros((len(w), 2), dtype=np.int32)
    born = np.full(len(w), -1, dtype=np.int32)
    birth_scale = np.zeros(len(w), dtype=np.float64)
    seen = np.zeros(len(w), dtype=np.int32)
    seen_total = np.zeros(len(w), dtype=np.int64)
    last_from = np.full(len(w), 2, dtype=np.int8)
    last_fire = np.zeros(len(w), dtype=np.int32)
    mode, ttl = POLICIES[condition]
    scale, total = .02, 0
    checks = []
    event_rows = read(out/'sets.csv')
    assert len(event_rows) == 120
    by_event = {(int(r['step']), r['policy']): r for r in event_rows}
    assert {s for s, _ in by_event} == set(previous.AUDIT_STEPS)
    for step, (metric, fire) in enumerate(zip(metrics, firing), 1):
        assert int(metric['step']) == int(fire['step']) == step
        assert float(metric['scale']) == scale
        idx = ix[step-1].astype(np.int64)
        assert len(np.unique(idx)) == 128
        if mode == 'reset':
            clear = idx
        elif ttl:
            clear = idx[(born[idx] >= 0) & (step-born[idx] >= ttl)]
        else:
            clear = np.array([], dtype=np.int64)
        c[clear], counts[clear], born[clear], birth_scale[clear] = 0, 0, -1, 0
        new = idx[born[idx] < 0]
        born[new], birth_scale[new] = step, scale
        encoded = raw[step-1]
        votes = encoded.astype(np.int16)//2-1
        edges = (encoded % 2).astype(np.int64)
        before_c, before_counts = c[idx].copy(), counts[idx].copy()
        updated, measured, saturated = numpy_accumulate(before_c, before_counts, votes, edges)
        assert saturated == int(metric['saturated_votes'])
        assert abs(float(metric['saturation_rate'])-saturated/16384) < 1e-15
        proposal = select(w, idx, updated, measured, scale)
        changes = np.flatnonzero(proposal != w)
        expected_action = ';'.join(f'{i}:{int(proposal[i])}' for i in changes)
        assert fire['action'] == expected_action, (condition, seed, step, 'selection')
        assert len(changes) == int(metric['fires']) <= 32
        assert np.all(np.abs(proposal[changes].astype(np.int16)-w[changes]) == 1)
        if step in previous.AUDIT_STEPS:
            saved = torch.load(out/'events'/f'event-{step:04d}.pt', weights_only=False)
            assert np.array_equal(saved['weights'].numpy(), w)
            assert np.array_equal(saved['prior']['c'].numpy(), before_c)
            assert np.array_equal(saved['prior']['counts'].numpy(), before_counts)
            assert np.array_equal(saved['prior']['born'].numpy(), born[idx])
            assert np.array_equal(saved['c'].numpy(), updated) and np.array_equal(saved['counts'].numpy(), measured)
            assert np.array_equal(saved['votes'].numpy(), votes) and np.array_equal(saved['edges'].numpy(), edges)
            assert np.array_equal(saved['indices'].numpy(), idx)
            assert np.array_equal(saved['proposals'][0].numpy(), proposal)
            fc, fn, _ = numpy_accumulate(np.zeros_like(before_c), np.zeros_like(before_counts), votes, edges)
            fresh = select(w, idx, fc, fn, scale)
            assert np.array_equal(saved['proposals'][1].numpy(), fresh)
            for offset, policy in enumerate(('actual', 'fresh')):
                row = by_event[(step, policy)]
                delta = float(saved['candidate_losses'][-2+offset]-saved['candidate_losses'][0])
                assert float(row['delta']) == delta
                assert abs(float(row['interaction'])-(delta-float(row['single_delta_sum']))) < 1e-12
            if step in (25, 1525, 2975):
                losses = []
                for candidate in (w, proposal, fresh):
                    candidate = torch.from_numpy(candidate).cuda()
                    sums = [F.cross_entropy(m(ox[j:j+256], weights=candidate), oy[j:j+256], reduction='none').double().sum().item()
                            for j in range(0, 4096, 256)]
                    losses.append(sum(sums)/4096)
                expected = saved['candidate_losses'][[0, -2, -1]].numpy()
                error = float(np.max(np.abs(expected-losses)))
                derror = float(np.max(np.abs((expected-expected[0])-(np.asarray(losses)-losses[0]))))
                assert error <= previous.TIE and derror <= previous.TIE
                checks.append(dict(condition=condition, seed=seed, step=step, loss_error=error, delta_error=derror))
        c[idx], counts[idx] = updated, measured
        reverse = (last_fire[changes] > 0) & (last_from[changes] == proposal[changes])
        assert int(reverse.sum()) == int(metric['reverse_fires'])
        assert int((step-last_fire[changes][reverse]).sum()) == int(metric['reverse_gap_sum'])
        last_from[changes], last_fire[changes] = w[changes], step
        total += len(changes)
        seen[idx], seen_total[idx] = step, total
        clear = idx if mode == 'reset' else changes if mode == 'fired' else np.array([], dtype=np.int64)
        c[clear], counts[clear], born[clear], birth_scale[clear] = 0, 0, -1, 0
        w = proposal
        absolute = np.abs(ls[step-1, ::2]-ls[step-1, 1::2])
        scale = max(1e-5, .9*scale+.1*float(np.sort(absolute)[64]))
        assert scale == float(metric['new_scale']) and total == int(metric['total_fires'])
    final = torch.load(out/'model-step3000.pt', weights_only=False)
    assert np.array_equal(final['weights'].numpy(), w) and final['scale'] == scale
    for name, arr in dict(c=c, counts=counts, born=born, birth_scale=birth_scale,
                          last_seen=seen, last_seen_total=seen_total, last_from=last_from, last_fire=last_fire).items():
        assert np.array_equal(final['bank'][name].numpy(), arr), (condition, seed, name)
    m.weights.copy_(torch.from_numpy(w))
    assert base.evaluate(m, vx, vy) == summary['validation'] and total == summary['total_fires']
    if condition == 'E22a':
        old = OLD/'runs'/f'E21a-seed{seed}'
        assert np.array_equal(ls, np.load(old/'candidate_losses.npy', mmap_mode='r'))
        assert np.array_equal(ix, np.load(old/'selected_indices.npy', mmap_mode='r'))
        assert firing == read(old/'firing.csv')
        assert torch.equal(final['weights'], torch.load(old/'model-step3000.pt', weights_only=False)['weights'])
    return checks, metrics, summary


def aggregate(root, diagnostics):
    per_seed, bins = [], []
    for condition in POLICIES:
        for seed in range(3):
            out = root/'runs'/f'{condition}-seed{seed}'
            rows = read(out/'sets.csv')
            for stage in ('all', 'early', 'middle', 'late'):
                actual = [r for r in rows if r['policy'] == 'actual' and (stage == 'all' or r['stage'] == stage)]
                fresh = {r['step']: r for r in rows if r['policy'] == 'fresh'}
                fired = [r for r in actual if int(r['fires'])]
                n = sum(int(r['fires']) for r in actual)
                metrics, summary = diagnostics[(condition, seed)]
                per_seed.append(dict(condition=condition, seed=seed, stage=stage, events=len(actual),
                    mean_delta=statistics.mean(float(r['delta']) for r in actual),
                    fire_mean_delta=statistics.mean(float(r['delta']) for r in fired) if fired else 0.,
                    improve_rate=statistics.mean(int(r['improve']) for r in fired) if fired else 0.,
                    mean_fires=statistics.mean(int(r['fires']) for r in actual),
                    retention_effect=statistics.mean(float(r['delta'])-float(fresh[r['step']]['delta']) for r in actual),
                    mean_interaction=statistics.mean(float(r['interaction']) for r in actual),
                    action_accuracy=sum(int(r['single_correct']) for r in actual)/n if n else 0.,
                    mean_regret=sum(float(r['regret_sum']) for r in actual)/n if n else 0.,
                    mean_damage=sum(float(r['single_damage']) for r in actual)/n if n else 0.,
                    mean_missed_gain=statistics.mean(float(r['missed_gain']) for r in actual)))
            actions = read(out/'actions.csv')
            for policy in ('actual', 'fresh'):
                for selected in (0, 1):
                    for gain in ('very_small', 'small', 'medium', 'large'):
                        rs = [r for r in actions if r['policy'] == policy and int(r['selected']) == selected and r['gain_bin'] == gain]
                        if rs:
                            bins.append(dict(condition=condition, seed=seed, policy=policy, selected=selected, gain_bin=gain,
                                count=len(rs), accuracy=statistics.mean(int(r['correct']) for r in rs),
                                mean_regret=statistics.mean(float(r['regret']) for r in rs),
                                mean_damage=statistics.mean(float(r['damage']) for r in rs)))
    base.write_csv(root/'per_seed.csv', per_seed)
    base.write_csv(root/'gain_bins.csv', bins)
    agg = []
    keys = ('mean_delta', 'fire_mean_delta', 'improve_rate', 'mean_fires', 'retention_effect',
            'mean_interaction', 'action_accuracy', 'mean_regret', 'mean_damage', 'mean_missed_gain')
    for condition in POLICIES:
        for stage in ('all', 'early', 'middle', 'late'):
            rs = [r for r in per_seed if r['condition'] == condition and r['stage'] == stage]
            a = dict(condition=condition, stage=stage)
            for key in keys:
                a.update({key+'_'+k: v for k, v in previous.ci([r[key] for r in rs]).items()})
            agg.append(a)
    base.write_csv(root/'aggregate.csv', agg)
    history = []
    for (condition, seed), (metrics, summary) in diagnostics.items():
        visits = sum(int(r['revisit_coordinates']) for r in metrics)
        reverse = sum(int(r['reverse_fires']) for r in metrics)
        history.append(dict(condition=condition, seed=seed, validation_loss=summary['validation']['loss'],
            validation_percent=100*summary['validation']['accuracy'], mean_fires=summary['total_fires']/3000,
            reuse_fraction=statistics.mean(float(r['reuse_fraction']) for r in metrics),
            saturation_rate=statistics.mean(float(r['saturation_rate']) for r in metrics),
            expired_coordinates=sum(int(r['expired_coordinates']) for r in metrics),
            age_mean=statistics.mean(float(r['age_mean']) for r in metrics), age_max=max(int(r['age_max']) for r in metrics),
            revisit_gap_mean=sum(int(r['revisit_gap_sum']) for r in metrics)/visits if visits else 0.,
            other_fires_mean=sum(int(r['other_fires_sum']) for r in metrics)/visits if visits else 0.,
            count_max=max(int(r['count_max']) for r in metrics),
            reverse_fires=reverse, reverse_rate=reverse/summary['total_fires'] if summary['total_fires'] else 0.,
            reverse_gap_mean=sum(int(r['reverse_gap_sum']) for r in metrics)/reverse if reverse else 0.,
            scale_birth_ratio_mean=statistics.mean(float(r['scale_birth_ratio_mean']) for r in metrics),
            training_forward_equivalents=summary['training_forward_equivalents'],
            oracle_padded_example_evaluations=summary['oracle_padded_example_evaluations'], elapsed_seconds=summary['elapsed_seconds']))
    base.write_csv(root/'retention_diagnostics.csv', history)
    pairs = []
    for condition in list(POLICIES)[1:]:
        values = []
        for seed in range(3):
            a = next(r for r in per_seed if r['condition'] == condition and r['seed'] == seed and r['stage'] == 'all')
            b = next(r for r in per_seed if r['condition'] == 'E22a' and r['seed'] == seed and r['stage'] == 'all')
            values.append(a['mean_delta']-b['mean_delta'])
        pairs.append(dict(condition=condition, reference='E22a', **previous.ci(values)))
    base.write_csv(root/'trajectory_paired.csv', pairs)
    return agg, history


def plot(root, agg, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in agg if r['stage'] == 'all']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    for ax, key, title in ((axes[0], 'mean_delta', 'Actual set loss change'),
                           (axes[1], 'retention_effect', 'Retained minus fresh: same state / votes')):
        ax.errorbar(range(5), [r[key+'_mean'] for r in rows],
            yerr=[r[key+'_ci95_high']-r[key+'_mean'] for r in rows], fmt='o', capsize=4)
        ax.set(xticks=range(5), xticklabels=list(POLICIES), title=title, ylabel='Oracle cross-entropy change')
        ax.axhline(0, color='grey', lw=1)
        ax.grid(alpha=.2)
    for condition in POLICIES:
        rs = [next(r for r in agg if r['condition'] == condition and r['stage'] == stage) for stage in ('early', 'middle', 'late')]
        axes[2].plot(range(3), [r['mean_delta_mean'] for r in rs], marker='o', label=condition)
    axes[2].set(xticks=range(3), xticklabels=['early', 'middle', 'late'], title='Actual set delta by stage')
    axes[2].axhline(0, color='grey', lw=1)
    axes[2].legend(); axes[2].grid(alpha=.2)
    fig.suptitle('E22 counter retention: fixed 4,096-example Oracle; 3 seeds; seed-level t 95% intervals')
    fig.savefig(root/'oracle_comparison.png', dpi=160)
    fig.savefig(root/'oracle_comparison.svg')
    plt.close(fig)


def main(root, data):
    base.initialize()
    _, _, vx, vy, ox, oy, ids = previous.datasets(data)
    ox, oy = ox.cuda(), oy.cuda()
    saved_ids = torch.load(root/'data_ids.pt', weights_only=False)
    assert all(torch.equal(v, saved_ids[k]) for k, v in ids.items())
    checks, diagnostics = [], {}
    for condition in POLICIES:
        for seed in range(3):
            rows, metrics, summary = audit_run(root, condition, seed, vx, vy, ox, oy)
            checks.extend(rows)
            diagnostics[(condition, seed)] = (metrics, summary)
            print(f'AUDIT {condition} seed{seed}: all 3000 intervals replayed', flush=True)
    manifest = json.loads((root/'manifest.json').read_text())
    for name, digest in manifest['sources'].items():
        assert base.sha(root/'sources'/name) == digest
    for name, digest in manifest['data'].items():
        assert base.sha(data/'MNIST/raw'/name) == digest
    for name, digest in manifest['controls'].items():
        assert base.sha(OLD/name) == digest
    agg, history = aggregate(root, diagnostics)
    plot(root, agg, history)
    names = dict(E22a='全リセット', E22b='未発火保持', E22c='256区間保持', E22d='1024区間保持', E22e='完全保持')
    lines = ['# E22 カウンタ保持のOracle再検証', '',
        'E17a / K128 / k32 / Θ8 / b128 / 3000区間 / 各3seed。独立4096例、60監査区間/run。', '',
        'Δは損失の更新後−更新前。保持効果は同じ状態・今回の票でのactual Δ−fresh Δ（負が保持に有利）。',
        '95% CIは3seedを単位とするt区間。全監査区間の平均であり、無発火をΔ0として含む。', '',
        '| 条件 | 方式 | 平均Δ | 95% CI | 保持効果 | 保持効果95% CI | 改善率（発火時） |',
        '|---|---|---:|---|---:|---|---:|']
    for r in agg:
        if r['stage'] == 'all':
            lines.append(f"| {r['condition']} | {names[r['condition']]} | {r['mean_delta_mean']:.7f} | [{r['mean_delta_ci95_low']:.7f}, {r['mean_delta_ci95_high']:.7f}] | {r['retention_effect_mean']:.7f} | [{r['retention_effect_ci95_low']:.7f}, {r['retention_effect_ci95_high']:.7f}] | {r['improve_rate_mean']:.2%} |")
    lines += ['', '全15run・45000学習区間・11520000候補forward相当。900Oracle監査区間・1800集合評価。',
        '全区間の生票から独立NumPy実装でC/counts/期限/選別/重み/Sを再構成し、保存状態と一致。',
        'E22aはE21aの全候補損失・座標・発火・最終重みに完全一致。',
        f"45状態×3候補の独立逐次GPU再評価: 最大損失誤差{max(r['loss_error'] for r in checks):.3g}、最大損失差誤差{max(r['delta_error'] for r in checks):.3g}。",
        '', '固定Oracle集合を再使用した3seedの探索的追試。母集団誤差・多重比較補正・Stage A正式合格・最適保持期限は保証しない。',
        '各条件の学習経路は異なるため、経路間平均Δの順位と同状態の保持効果を区別する。',
        'age/gapは保持開始・前回測定からの経過であり、飽和や相殺後の有効票の正確な年齢ではない。',
        'Sは区間ごとに変化し、過去票は再スケールしない。完全保持ではC8飽和と測定回数増大も含めた方式全体を評価する。',
        '', '[比較図](oracle_comparison.png) / oracle_comparison.svg。',
        '詳細: aggregate.csv、per_seed.csv、gain_bins.csv、retention_diagnostics.csv、trajectory_paired.csv、各runのsets/actions/singles.csvとevents/。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    base.dump(root/'trained_oracle_verification.json', dict(passed=True, sampled_events=45, candidates_evaluated=135,
        max_loss_error=max(r['loss_error'] for r in checks), max_delta_error=max(r['delta_error'] for r in checks), checks=checks))
    base.dump(root/'audit.json', dict(passed=True, runs=15, intervals=45000, events=900, raw_votes_replayed=True,
        counters_counts_expiry_weights_scale_equal=True, E21a_control_exact=True, source_data_control_hashes_equal=True,
        independent_oracle_verification_passed=True, test_evaluations=0))
    base.dump(root/'status.json', dict(complete=True, phase='complete', completed=15, expected=15,
        training_complete=True, audit_passed=True, report_complete=True))
    base.dump(root/'artifacts_sha256.json', {str(p.relative_to(root)): base.sha(p)
        for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifacts_sha256.json'})
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--data', type=Path, default=HERE/'data')
    a = p.parse_args()
    main(a.root.resolve(), a.data.resolve())
