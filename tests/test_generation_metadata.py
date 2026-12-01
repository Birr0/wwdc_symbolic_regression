"""Saved-spectrum replotting must describe the arrays actually displayed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from wwdc_repro.norm.generate_norm_sequence import PLOTTING_DESCRIPTION, plot_sequence


class GenerationMetadataTests(unittest.TestCase):
    def test_replot_corrects_stale_prose_preserving_generation_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "source", Path(tmp) / "plots"
            source.mkdir()
            wave = np.array([4000., 5500., 7000.])
            decoded = np.full((1, 2, 3), 3.)
            np.savez(source / "generated_spectra.npz", wave_rest=wave,
                     decoded_raw=decoded, factors=[1., 2.], reference_norm=[10.])
            np.savez(source / "observed_spectra.npz", wave_rest=wave[None],
                     normalised_flux=np.ones((1, 3)), flux=np.ones((1, 3)) * 10)
            original = dict(method="100-step midpoint", checkpoint_sha256="fixture",
                            plotting="divide by post-decoder median")
            (source / "metadata.json").write_text(json.dumps(original))
            captured = []
            def capture(figure, *args, **kwargs):
                captured.append(figure)
            with patch("matplotlib.figure.Figure.savefig", capture):
                plot_sequence(source, out)
            left, right = captured[0].axes[:2]
            for index, factor in enumerate((1., 2.), start=1):
                np.testing.assert_array_equal(left.lines[index].get_ydata(), [3.]*3)
                np.testing.assert_array_equal(right.lines[index].get_ydata(),
                                              [3.*10.*factor]*3)
            metadata = json.loads((out / "metadata.json").read_text())
            self.assertFalse(metadata["post_decoder_median_division"])
            self.assertEqual(metadata["plotting"], PLOTTING_DESCRIPTION)
            self.assertEqual(metadata["method"], original["method"])
            self.assertEqual(metadata["checkpoint_sha256"], "fixture")
            self.assertEqual(json.loads((source / "metadata.json").read_text()), original)
