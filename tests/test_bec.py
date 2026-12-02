import csv
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bec_experiment import run_bec_experiment
from ldpc_common.alist import Alist
from ldpc_py.bec_decoder import ERASURE, BecDecoder


class BecDecoderTest(unittest.TestCase):
    def test_recovers_over_two_synchronous_rounds(self):
        decoder = BecDecoder([[1, 1, 0], [0, 1, 1]])
        received = [1, ERASURE, ERASURE]
        np.testing.assert_array_equal(decoder.decode(received, 0), received)
        np.testing.assert_array_equal(decoder.decode(received, 1), [1, 1, ERASURE])
        np.testing.assert_array_equal(decoder.decode(received, 2), [1, 1, 1])

    def test_stopping_set_and_analytic_residual_erasure_rate(self):
        decoder = BecDecoder([[1, 1]])
        np.testing.assert_array_equal(decoder.decode([ERASURE, ERASURE]), [ERASURE, ERASURE])

        for epsilon in (0.0, 0.25, 0.5, 0.75, 1.0):
            residual_rate = 0.0
            for mask in itertools.product((False, True), repeat=2):
                probability = epsilon ** sum(mask) * (1.0 - epsilon) ** (2 - sum(mask))
                decoded = decoder.decode([ERASURE if erased else 0 for erased in mask], 1)
                residual_rate += probability * np.mean(decoded == ERASURE)
            self.assertAlmostEqual(residual_rate, epsilon ** 2)


class BecExperimentTest(unittest.TestCase):
    def test_results_counts_and_seed_reproducibility(self):
        with TemporaryDirectory() as tmp:
            pcm = Path(tmp) / "code.alist"
            output = Path(tmp) / "results" / "bec.txt"
            Alist.write(np.array([[1, 1]]), pcm)
            config = {
                "experiment": {"pcm": pcm, "n_iterations": 1},
                "simulation": {
                    "epsilon": [0, 0.5, 1], "frames": 16, "seed": 13, "output": output,
                },
            }
            self.assertEqual(run_bec_experiment(config), output)
            first_run = output.read_bytes()
            run_bec_experiment(config)
            self.assertEqual(output.read_bytes(), first_run)

            with output.open(encoding="utf-8", newline="") as stream:
                clean, noisy, erased = csv.DictReader(stream, delimiter="\t")
            for row, expected in ((clean, 0), (erased, 1)):
                self.assertEqual(float(row["epsilon"]), expected)
                self.assertEqual(int(row["frames"]), 16)
                self.assertEqual(int(row["bits_per_frame"]), 2)
                self.assertEqual(int(row["channel_erasures"]), 32 * expected)
                self.assertEqual(int(row["residual_erasures"]), 32 * expected)
                self.assertEqual(int(row["frames_with_residual_erasures"]), 16 * expected)
                self.assertEqual(float(row["residual_erasure_rate"]), expected)
                self.assertEqual(float(row["frame_erasure_rate"]), expected)
            self.assertLess(int(noisy["residual_erasures"]), int(noisy["channel_erasures"]))
