"""Scenario B manifest and resume validation tests."""

import copy
import unittest
from pathlib import Path

from src.experiment_utils import (
    build_manifest,
    validate_resume_manifest,
)

ROOT = Path(__file__).resolve().parent.parent

READERS = ("doctor1", "doctor2", "doctor3")


class ScenarioBExperimentUtilsTests(unittest.TestCase):

    def make_manifest(
        self,
        scenario="B",
        reader="doctor1",
        target="D_B_doctor1",
    ):

        return build_manifest(
            root=ROOT,
            model="RF",
            settings={"threads": 4},
            input_paths={},
            scenario=scenario,
            reader=reader,
            target=target,
        )

    def test_all_three_reader_manifests(self):

        for reader in READERS:

            with self.subTest(reader=reader):

                manifest = self.make_manifest(
                    reader=reader,
                    target=f"D_B_{reader}",
                )

                self.assertEqual(
                    manifest["scenario"], "B"
                )

                self.assertEqual(
                    manifest["reader"], reader
                )

                self.assertEqual(
                    manifest["target"],
                    f"D_B_{reader}",
                )

    def test_scenario_a_defaults(self):

        manifest = build_manifest(
            root=ROOT,
            model="RF",
            settings={},
            input_paths={},
        )

        self.assertEqual(manifest["scenario"], "A")
        self.assertEqual(manifest["reader"], "")
        self.assertEqual(manifest["target"], "D_SD")

    def test_missing_reader_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(reader="")

    def test_invalid_reader_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(reader="doctor4")

    def test_wrong_target_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(
                reader="doctor1",
                target="D_B_doctor2",
            )

    def test_invalid_scenario_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(scenario="C")

    def test_scenario_a_reader_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(
                scenario="A",
                reader="doctor1",
                target="D_SD",
            )

    def test_scenario_a_wrong_target_rejected(self):

        with self.assertRaises(ValueError):

            self.make_manifest(
                scenario="A",
                reader="",
                target="D_B_doctor1",
            )

    def test_same_rotation_resume(self):

        for reader in READERS:

            with self.subTest(reader=reader):

                saved = self.make_manifest(
                    reader=reader,
                    target=f"D_B_{reader}",
                )

                current = copy.deepcopy(saved)

                validate_resume_manifest(
                    saved, current
                )

    def test_different_rotation_resume_rejected(self):

        saved = self.make_manifest()

        current = self.make_manifest(
            reader="doctor2",
            target="D_B_doctor2",
        )

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                saved, current
            )

    def test_missing_saved_reader_rejected(self):

        current = self.make_manifest()

        saved = copy.deepcopy(current)

        saved.pop("reader")

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                saved, current
            )

    def test_corrupted_reader_rejected(self):

        current = self.make_manifest()

        saved = copy.deepcopy(current)

        saved["reader"] = "doctor2"

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                saved, current
            )

    def test_cross_scenario_resume_rejected(self):

        saved = self.make_manifest()

        current = self.make_manifest(
            scenario="A",
            reader="",
            target="D_SD",
        )

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                saved, current
            )

    def test_legacy_scenario_a_resume(self):

        current = self.make_manifest(
            scenario="A",
            reader="",
            target="D_SD",
        )

        saved = copy.deepcopy(current)

        saved.pop("reader")

        validate_resume_manifest(
            saved, current
        )


if __name__ == "__main__":
    unittest.main()
