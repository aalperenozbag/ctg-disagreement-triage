import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import cnn, cnn_data, prepare_modeling_dataset as inputs, train


class ModelCompatibilityTests(unittest.TestCase):
    def test_cnn_uses_package_modules(self):
        self.assertIs(cnn.run_grouped_model, train.run_grouped_model)
        self.assertIs(cnn.CTGNormalizer, cnn_data.CTGNormalizer)
        self.assertIs(cnn.verify_input_hashes, inputs.verify_input_hashes)

    def test_checksum_accepts_only_text_line_ending_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            config = root / "config.json"
            workbook = root / "data.xlsx"
            table = root / "data.csv"
            original = b'{"high_quantile": 0.8}\n'
            hashes = dict.fromkeys(
                ["workbook", "folds", "targets", "features", "config"],
                hashlib.sha256(original).hexdigest(),
            )
            manifest.write_text(json.dumps({"hashes": hashes}))
            windows = original.replace(b"\n", b"\r\n")
            config.write_bytes(windows)
            table.write_bytes(windows)
            workbook.write_bytes(original)
            with patch.multiple(
                inputs, MANIFEST_PATH=manifest, CONFIG_PATH=config,
                DEFAULT_PATH=workbook, FOLDS_PATH=table,
                TARGETS_PATH=table, FEATURES_PATH=table,
            ):
                inputs.verify_input_hashes()
                config.write_bytes(windows.replace(b"0.8", b"0.9"))
                with self.assertRaisesRegex(ValueError, "config: checksum mismatch"):
                    inputs.verify_input_hashes()
                config.write_bytes(original)
                workbook.write_bytes(windows)
                with self.assertRaisesRegex(ValueError, "workbook: checksum mismatch"):
                    inputs.verify_input_hashes()
