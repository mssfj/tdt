import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('repository_restore', Path(__file__).with_name('restore.py'))
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


class RestorationTests(unittest.TestCase):
    def fixture(self, directory, name='tdt_mnist/results/test/state.pt', payload=b'checkpoint'):
        archive = Path(directory) / 'fixture.tar.gz'
        with tarfile.open(archive, 'w:gz') as output:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            output.addfile(member, io.BytesIO(payload))
        entry = {'files': [{'path': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}]}
        return archive, entry

    def test_restores_original_path_and_reuses_identical_file(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, entry = self.fixture(directory)
            destination = Path(directory) / 'output'
            restore.restore_tar(archive, entry, destination)
            restore.restore_tar(archive, entry, destination)
            self.assertEqual((destination / entry['files'][0]['path']).read_bytes(), b'checkpoint')

    def test_different_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, entry = self.fixture(directory)
            destination = Path(directory) / 'output'
            target = destination / entry['files'][0]['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(b'keep this')
            with self.assertRaisesRegex(RuntimeError, 'Existing file differs'):
                restore.restore_tar(archive, entry, destination)
            self.assertEqual(target.read_bytes(), b'keep this')

    def test_checksum_mismatch_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, entry = self.fixture(directory)
            entry['files'][0]['sha256'] = '0' * 64
            destination = Path(directory) / 'output'
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                restore.restore_tar(archive, entry, destination)
            self.assertFalse(destination.exists())

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, entry = self.fixture(directory, name='../outside')
            with self.assertRaisesRegex(RuntimeError, 'Unsafe archive path'):
                restore.restore_tar(archive, entry, Path(directory) / 'output')

    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, entry = self.fixture(directory)
            destination = Path(directory) / 'output'
            destination.mkdir()
            (destination / 'tdt_mnist').symlink_to(Path(directory), target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, 'Symlink outside destination'):
                restore.restore_tar(archive, entry, destination)


if __name__ == '__main__':
    unittest.main()
