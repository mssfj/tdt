"""Small integrity and selection tests; no GitHub authentication or network needed."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

import download
from archive_common import select_archives


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_tar(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return stream.getvalue()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.meta = self.repo / 'doc/experiment_archive_parts'
        self.meta.mkdir(parents=True)
        self.parts = self.repo / 'archive/doc/experiment_archive_parts'
        self.parts.mkdir(parents=True)
        self.payload = b'archive contents\x00\x01' * 20
        chunks = [self.payload[:123], self.payload[123:]]
        self.archive = {'file': 'TDT_E159_data.zip', 'bytes': len(self.payload), 'sha256': digest(self.payload),
                        'parts': [{'file': f'TDT_E159_data.zip.part{i:03d}', 'bytes': len(data), 'sha256': digest(data)}
                                  for i, data in enumerate(chunks)]}
        self.chunks = chunks
        (self.meta / 'manifest.json').write_text(json.dumps([self.archive]))
        self.tar_data = make_tar([(part['file'], data) for part, data in zip(self.archive['parts'], chunks)])
        self.bundle = {'name': 'archive-000-bundle-000.tar', 'bytes': len(self.tar_data), 'sha256': digest(self.tar_data),
                       'parts': [p['file'] for p in self.archive['parts']]}
        index = {'schema_version': 1, 'repository': 'mssfj/tdt', 'tag': 'test-archive',
                 'manifest_sha256': digest((self.meta / 'manifest.json').read_bytes()),
                 'archives': [{'file': self.archive['file'], 'bundles': [self.bundle]}]}
        (self.meta / 'release-assets.json').write_text(json.dumps(index))
        for name in ('restore.py', 'archive_common.py'):
            shutil.copyfile(Path(__file__).parent / name, self.meta / name)

    def restore(self, *args):
        return subprocess.run([sys.executable, str(self.meta / 'restore.py'), *args], capture_output=True, text=True)

    def populate_parts(self):
        for part, data in zip(self.archive['parts'], self.chunks):
            (self.parts / part['file']).write_bytes(data)

    def test_selection_and_ranges(self):
        archives = [self.archive, {'file': 'TDT_E153-E156_data.zip'}, {'file': 'TDT_E153-E156_failure.zip'}]
        self.assertEqual(select_archives(archives, ['E154']), archives[1:])
        with self.assertRaises(ValueError):
            select_archives(archives, ['E999'])

    def test_restore_and_repeat(self):
        self.populate_parts()
        first = self.restore('--only', 'E159')
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual((self.repo / 'doc' / self.archive['file']).read_bytes(), self.payload)
        self.assertIn('Already verified', self.restore('--only', 'E159').stdout)

    def test_only_avoids_unselected_missing_parts(self):
        self.populate_parts()
        missing = {'file': 'TDT_E133_data.zip', 'bytes': 1, 'sha256': digest(b'x'),
                   'parts': [{'file': 'missing.part000', 'bytes': 1, 'sha256': digest(b'x')}]}
        (self.meta / 'manifest.json').write_text(json.dumps([self.archive, missing]))
        result = self.restore('--only', 'E159')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.repo / 'doc' / missing['file']).exists())

    def test_alternate_archive_directory(self):
        self.populate_parts()
        alternate = self.repo / 'another-disk'
        self.parts.rename(alternate)
        result = self.restore('--only', 'E159', '--archive-dir', str(alternate))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_and_corrupt_parts(self):
        self.assertNotEqual(self.restore().returncode, 0)
        target = self.repo / 'doc' / self.archive['file']
        self.assertFalse(target.exists())
        self.populate_parts()
        (self.parts / self.archive['parts'][0]['file']).write_bytes(b'corrupt')
        self.assertNotEqual(self.restore().returncode, 0)
        self.assertFalse(target.exists())

    def test_existing_zip_is_preserved(self):
        target = self.repo / 'doc' / self.archive['file']
        target.write_bytes(b'existing user data')
        self.assertNotEqual(self.restore().returncode, 0)
        self.assertEqual(target.read_bytes(), b'existing user data')

    def run_download(self, binary):
        remote = {'id': 1, 'name': self.bundle['name'], 'url': 'https://api.github.com/assets/1',
                  'state': 'uploaded', 'size': len(self.tar_data), 'digest': 'sha256:' + digest(self.tar_data)}
        with patch.object(download, 'ROOT', self.meta), patch.object(download, 'github_token', return_value='test-token'), \
             patch.object(download, 'api_json', side_effect=[{'id': 42}, [remote]]), \
             patch.object(download, 'open_api', return_value=io.BytesIO(binary)), \
             patch.object(sys, 'argv', ['download.py', '--only', 'E159', '--archive-dir', str(self.parts)]):
            download.main()

    def test_download_unpack_restore(self):
        self.run_download(self.tar_data)
        self.assertEqual(self.restore('--only', 'E159').returncode, 0)
        self.assertFalse(list(self.parts.glob('*.downloading')))
        with patch.object(download, 'ROOT', self.meta), patch.object(download, 'github_token', side_effect=AssertionError('Unexpected authentication')), \
             patch.object(sys, 'argv', ['download.py', '--only', 'E159', '--archive-dir', str(self.parts)]):
            download.main()

    def test_corrupt_download_is_not_unpacked(self):
        with self.assertRaises(RuntimeError):
            self.run_download(b'wrong bundle')
        self.assertFalse(any(self.parts.glob('*.part*')))

    def test_unsafe_and_duplicate_tar_members(self):
        for members in [[('../escape', b'x')], [(p['file'], data) for p, data in zip(self.archive['parts'], self.chunks)] + [(self.archive['parts'][0]['file'], self.chunks[0])]]:
            path = self.repo / 'invalid.tar'
            path.write_bytes(make_tar(members))
            with self.assertRaises(RuntimeError):
                download.unpack_bundle(path, self.bundle, {p['file']: p for p in self.archive['parts']}, self.parts)
        self.assertFalse((self.repo / 'escape').exists())

    def test_authorization_does_not_follow_external_redirect(self):
        request = urllib.request.Request('https://api.github.com/assets/1', headers={'Authorization': 'Bearer secret'})
        redirected = download.SafeRedirect().redirect_request(request, None, 302, 'Found', {}, 'https://release-assets.githubusercontent.com/file')
        self.assertIsNone(redirected.get_header('Authorization'))
        with self.assertRaises(RuntimeError):
            download.SafeRedirect().redirect_request(request, None, 302, 'Found', {}, 'http://example.com/file')


if __name__ == '__main__':
    unittest.main()
