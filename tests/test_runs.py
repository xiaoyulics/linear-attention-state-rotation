"""Check the reproduction commands and local report builder without GPUs or network."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import pretrain, convert_hybrid
from experiments.list_runs import commands
from experiments.summarize_runs import summarize


class TestRuns(unittest.TestCase):
    def test_recorded_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            (data / "fineweb_val.bin").touch()
            for suite, module, entrypoint, expected in (
                ("pretrain", pretrain, "run_pretraining", 41),
                ("hybrids", convert_hybrid, "run_hybrid", 23),
            ):
                jobs = list(commands(suite))
                self.assertEqual(len(set(map(tuple, jobs))), expected)
                with patch.object(module, "require_cuda"), patch.object(module, entrypoint) as run, \
                        patch.object(pretrain, "prepare_corpora"):
                    for command in jobs:
                        with patch("sys.argv", [*command[2:], "--run-dir", tmp]):
                            module.main()
                    self.assertEqual(run.call_count, expected)

    def test_cached_data_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            digests = {}
            for name in ("fineweb_train", "fineweb_val", "web_code_state_train", "python_code_val"):
                content = b"\x01\x00"
                (data / f"{name}.bin").write_bytes(content)
                digests[name] = hashlib.sha256(content).hexdigest()[:20]
            meta = {"ready": True, "fineweb_train_tokens": 1, "fineweb_val_tokens": 1, "sha256_prefix": digests}
            (data / "meta_v1.json").write_text(json.dumps(meta))
            self.assertEqual(json.loads(pretrain.prepare_corpora(data, 1, 1)), meta)
            (data / "fineweb_val.bin").write_bytes(b"\x02\x00")
            with self.assertRaisesRegex(ValueError, "manifest"):
                pretrain.prepare_corpora(data, 1, 1)

    def test_batch_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "pretraining"
            directory.mkdir()
            self.assertFalse(summarize(root)["pretraining"])
            for idx, digest in enumerate(["a", "a", "b"]):
                record = {
                    "status": "completed", "corpus_mode": "pure_web", "scale": "350M",
                    "steps": 2500, "seed": 2026, "arch": str(idx),
                    "minibatch_starts_sha256_16steps": digest,
                }
                (directory / f"{idx}.json").write_text(json.dumps(record))
                result = summarize(root)["batch_order"][0]["matched_first_batches"]
                self.assertIs(result, [None, True, False][idx])


if __name__ == "__main__":
    unittest.main()
