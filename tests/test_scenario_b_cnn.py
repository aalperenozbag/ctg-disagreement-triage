import io
import unittest

from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

import numpy as np
import torch

from src import cnn
from src.cnn_data import ReaderScoreNormalizer


class ReaderScoreNormalizationTests(unittest.TestCase):

    def test_train_only_normalization(self):

        normalizer = ReaderScoreNormalizer()

        train = np.array([40., 50., 60.])
        validation = np.array([70., 80.])
        test = np.array([90., 100.])

        normalized_train = normalizer.fit_transform(train)

        settings_before = normalizer.settings().copy()

        normalized_validation = normalizer.transform(validation)
        normalized_test = normalizer.transform(test)

        mean = train.mean()
        std = train.std(ddof=0)

        np.testing.assert_allclose(
            normalized_train,
            (train - mean) / std,
            atol=1e-6,
        )

        np.testing.assert_allclose(
            normalized_validation,
            (validation - mean) / std,
            atol=1e-6,
        )

        np.testing.assert_allclose(
            normalized_test,
            (test - mean) / std,
            atol=1e-6,
        )

        self.assertEqual(
            normalizer.settings(),
            settings_before,
        )

        self.assertEqual(
            normalized_train.dtype,
            np.float32,
        )

    def test_constant_reader_scores(self):

        normalizer = ReaderScoreNormalizer()

        values = normalizer.fit_transform(
            [60., 60., 60.]
        )

        np.testing.assert_array_equal(
            values,
            np.zeros(3),
        )

        self.assertEqual(
            normalizer.settings()["known_reader_score_std"],
            1.0,
        )

    def test_invalid_reader_scores_rejected(self):

        for values in (
            [],
            [1., np.nan],
            [1., np.inf],
            [[1., 2.]],
        ):

            with self.subTest(values=values):

                with self.assertRaises(ValueError):

                    ReaderScoreNormalizer().fit(values)

    def test_unfitted_normalizer_rejected(self):

        with self.assertRaises(RuntimeError):

            ReaderScoreNormalizer().transform([50.])


class ScenarioBCNNDatasetTests(unittest.TestCase):

    def setUp(self):

        self.X = np.ones(
            (4, 3, 1024),
            dtype=np.float32,
        )

        self.y = np.array(
            [1., 2., 3., 4.],
            dtype=np.float32,
        )

        self.scores = np.array(
            [-1., 0., 1., 2.],
            dtype=np.float32,
        )

    def test_scenario_a_dataset_compatibility(self):

        dataset = cnn.CTGDataset(
            self.X,
            self.y,
        )

        signal, target = dataset[0]

        self.assertEqual(
            tuple(signal.shape),
            (3, 1024),
        )

        self.assertEqual(target.item(), 1.)

    def test_scenario_b_dataset(self):

        dataset = cnn.CTGDataset(
            self.X,
            self.y,
            reader_scores=self.scores,
        )

        signal, score, target = dataset[2]

        self.assertEqual(
            tuple(signal.shape),
            (3, 1024),
        )

        self.assertEqual(score.item(), 1.)
        self.assertEqual(target.item(), 3.)
        self.assertEqual(score.dtype, torch.float32)

    def test_augmentation_preserves_reader_score(self):

        dataset = cnn.CTGDataset(
            self.X,
            self.y,
            augment=True,
            reader_scores=self.scores,
        )

        for _ in range(5):

            signal, score, target = dataset[2]

            self.assertEqual(
                tuple(signal.shape),
                (3, 900),
            )

            self.assertEqual(score.item(), 1.)
            self.assertEqual(target.item(), 3.)

            self.assertTrue(
                torch.all(signal[2] == 1.)
            )

    def test_invalid_dataset_scores_rejected(self):

        for scores in (
            [1., 2.],
            [1., 2., 3., np.nan],
            [1., 2., 3., np.inf],
        ):

            with self.subTest(scores=scores):

                with self.assertRaises(ValueError):

                    cnn.CTGDataset(
                        self.X,
                        self.y,
                        reader_scores=scores,
                    )


class ScenarioBCNNArchitectureTests(unittest.TestCase):

    def test_parameter_counts(self):

        for use_reader, expected in (
            (False, 188225),
            (True, 188226),
        ):

            model = cnn.CTGCNN(
                use_reader_score=use_reader
            )

            actual = sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )

            self.assertEqual(actual, expected)

    def test_forward_shapes(self):

        for use_reader in (False, True):

            model = cnn.CTGCNN(
                use_reader_score=use_reader
            ).eval()

            for length in (900, 1024):

                for batch_size in (1, 4):

                    with self.subTest(
                        reader=use_reader,
                        length=length,
                        batch=batch_size,
                    ):

                        signals = torch.zeros(
                            batch_size, 3, length
                        )

                        scores = torch.ones(batch_size)

                        with torch.no_grad():

                            if use_reader:
                                result = model(signals, scores)
                            else:
                                result = model(signals)

                        self.assertEqual(
                            tuple(result.shape),
                            (batch_size,),
                        )

                        self.assertTrue(
                            torch.isfinite(result).all()
                        )

    def test_reader_score_contributes_to_prediction(self):

        model = cnn.CTGCNN(
            use_reader_score=True
        ).eval()

        with torch.no_grad():

            head = model.regressor[-1]

            head.weight.zero_()
            head.bias.zero_()
            head.weight[0, -1] = 1.

            signals = torch.zeros(2, 3, 1024)

            scores = torch.tensor([-1., 2.])

            result = model(signals, scores)

            torch.testing.assert_close(
                result,
                scores,
            )

    def test_missing_reader_score_rejected(self):

        model = cnn.CTGCNN(
            use_reader_score=True
        ).eval()

        with self.assertRaises(ValueError):

            model(torch.zeros(2, 3, 1024))

    def test_unexpected_reader_score_rejected(self):

        model = cnn.CTGCNN().eval()

        with self.assertRaises(ValueError):

            model(
                torch.zeros(2, 3, 1024),
                torch.ones(2),
            )


class ScenarioBCNNCLITests(unittest.TestCase):

    def test_all_reader_check_dispatches(self):

        for reader in (
            "doctor1",
            "doctor2",
            "doctor3",
        ):

            with self.subTest(reader=reader):

                with patch.object(
                    cnn, "check_model"
                ) as check:

                    with patch("sys.argv", [
                        "cnn.py",
                        "--scenario", "B",
                        "--reader", reader,
                        "--check-only",
                    ]):

                        cnn.main()

                    check.assert_called_once_with(
                        scenario="B",
                        reader=reader,
                        target=f"D_B_{reader}",
                    )

    def test_scenario_b_pilot_dispatch(self):

        with patch.object(
            cnn, "run_pilot"
        ) as pilot:

            with patch("sys.argv", [
                "cnn.py",
                "--scenario", "B",
                "--reader", "doctor1",
                "--pilot",
            ]):

                cnn.main()

            pilot.assert_called_once_with(
                5, 4, "cpu",
                scenario="B",
                reader="doctor1",
                target="D_B_doctor1",
            )

    def test_scenario_b_full_resume_dispatch(self):

        with patch.object(
            cnn, "run_nested_cv"
        ) as full:

            with patch("sys.argv", [
                "cnn.py",
                "--scenario", "B",
                "--reader", "doctor2",
                "--full",
                "--epochs", "100",
                "--device", "mps",
                "--resume",
            ]):

                cnn.main()

            full.assert_called_once_with(
                100, 4, "mps",
                scenario="B",
                reader="doctor2",
                target="D_B_doctor2",
                resume=True,
            )

    def test_invalid_cli_identities(self):

        cases = [
            ["--scenario", "B"],
            ["--scenario", "A", "--reader", "doctor1"],
            ["--scenario", "B", "--reader", "doctor4"],
            ["--scenario", "C"],
        ]

        for args in cases:

            with self.subTest(args=args):

                with patch.object(
                    cnn, "check_model"
                ) as check:

                    with patch(
                        "sys.argv",
                        ["cnn.py", "--check-only", *args],
                    ), redirect_stderr(io.StringIO()):

                        with self.assertRaises(SystemExit) as exc:

                            cnn.main()

                        self.assertEqual(
                            exc.exception.code, 2
                        )

                    check.assert_not_called()


if __name__ == "__main__":

    unittest.main()
