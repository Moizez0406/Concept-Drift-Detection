"""Contract tests for the existing unsupervised stream generator."""

from __future__ import annotations

import unittest

import numpy as np

from unsupervised.stream import load_unsupervised_generator


class StreamContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.make_stream_unsup = staticmethod(load_unsupervised_generator())

    def test_all_modes_return_four_arrays_and_two_observed_features(self) -> None:
        for mode in ("abrupt", "gradual", "incremental"):
            with self.subTest(mode=mode):
                X, t, mu, p = self.make_stream_unsup(mode, n=200, seed=12)
                self.assertEqual(X.shape, (200, 2))
                for values in (t, mu, p):
                    self.assertEqual(values.shape, (200,))
                self.assertTrue(np.isfinite(X).all())

    def test_abrupt_center_switch_occurs_at_requested_index(self) -> None:
        _, _, mu, _ = self.make_stream_unsup("abrupt", n=100, drift_at=40, seed=1)
        self.assertTrue(np.all(mu[:40] == 3.0))
        self.assertTrue(np.all(mu[40:] == 7.0))

    def test_unknown_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.make_stream_unsup("unknown", n=10)


if __name__ == "__main__":
    unittest.main()
