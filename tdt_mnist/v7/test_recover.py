"""Failure-path tests for accepting historical, reconstructed inputs."""
import tempfile
import unittest
from pathlib import Path
from .cli import sha, write
from .recover import validate_reference, recover


class RecoveryTests(unittest.TestCase):
    def test_tampered_input_and_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root/'parent.pt'
            evidence = root/'historical.json'
            artifact.write_bytes(b'original parent')
            evidence.write_bytes(b'historical evidence')
            write(root/'RECONSTRUCTION.json', dict(
                role='reconstructed_inputs_only_not_recovered_results',
                original_diagnostic_status={'status':'complete'},
                verified_files={'parent.pt':sha(artifact)},
                evidence_files={str(evidence):sha(evidence)}))
            validate_reference(root)
            artifact.write_bytes(b'changed parent')
            with self.assertRaisesRegex(ValueError, 'input changed'):
                validate_reference(root)
            artifact.write_bytes(b'original parent')
            evidence.write_bytes(b'changed evidence')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                validate_reference(root)

    def test_existing_budget_or_lock_is_never_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            budget = root/'gpu_budget.json'
            for path in [budget, budget.with_suffix('.lock')]:
                path.write_text('preserve')
                with self.assertRaises(FileExistsError):
                    recover(root/'absent-evidence', root/'new', budget)
                self.assertEqual(path.read_text(), 'preserve')
                path.unlink()
