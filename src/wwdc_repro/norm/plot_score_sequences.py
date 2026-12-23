"""Plot the spectra obtained from s and S' sequences and their residuals for Figures 10 and 11."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from wwdc_repro.shared.figstyle import STYLE
from wwdc_repro.workflows.paper_stages import load_config


def plot_sequence(data, observations, score, outdir):
    """Plot counterfactual spectra and residuals for five galaxies
    across a grid of target values for either s or S'.

    Parameters
    ----------
    data : numpy.lib.npyio.NpzFile
        Saved spectra, absolute score grid and reference reconstructions.
    observations : numpy.lib.npyio.NpzFile
        Observed spectra from the Figure 5 archive in the same galaxy order.
    score : str
        Use 's' for fixed redshift or 'sp' for fixed normalisation.
    outdir : pathlib.Path
        Destination for the PDF and PNG versions of the figure.
    """
    names = {"s": ("s_sequence", "s"), "sp": ("s_prime_sequence", r"S^\prime")}
    filename, symbol = names[score]
    np.testing.assert_array_equal(
        observations["specObjID"].astype("int64"), data["ids"]
    )
    observed_wave = observations["wave_rest"]
    observed = observations["normalised_flux"]
    wave, grid = data["wave"], data["grid"]
    mask = (wave >= 3700) & (wave <= 7500)
    flux = data[score + "_flux"] # counterfactual s/s' spectra
    base = data[score + "_reconstruction"]
    refs = data[score + "_ref"]
    score_colour_scale = mpl.colors.Normalize(grid.min(), grid.max())
    colours = mpl.colormaps["viridis"](score_colour_scale(grid))
    with plt.style.context(STYLE):
        plt.rcParams.update(
            {
                "font.size": 18,
                "axes.labelsize": 20,
                "xtick.labelsize": 18,
                "ytick.labelsize": 18,
            }
        )
        fig, axes = plt.subplots(
            len(observed),
            2,
            figsize=(14, 3.4 * len(observed)),
            sharex=True,
            layout="constrained",
            squeeze=False,
        )
        for i, (left, right) in enumerate(axes):
            left.set_xticks(np.arange(4000, 7501, 500))
            left.plot(
                observed_wave[i],
                observed[i],
                color=".5",
                lw=0.65,
                alpha=0.8,
                label="Observed spectrum",
            )
            for curve, colour in zip(flux[i], colours, strict=True):
                left.plot(wave[mask], curve[mask], color=colour, lw=0.9)
                right.plot(wave[mask], (curve - base[i])[mask], color=colour, lw=0.9)
            left.plot(
                wave[mask],
                base[i, mask],
                color="black",
                ls="--",
                lw=0.9,
                label="Reconstruction",
            )
            left.set(xlim=(3700, 7500), ylim=(0, 1.7), ylabel="Decoded normalised flux")
            left.legend(fontsize=14, loc="lower right", frameon=True)
            right.axhline(
                0.0,
                color="black",
                ls="--",
                lw=0.9,
                label=f"Reconstruction (${symbol}={refs[i]:+.2f}$)",
            )
            right.legend(fontsize=14, loc="best", frameon=True)
            right.set(
                xlim=(3700, 7500), ylim=(-1.15, 0.8), ylabel="Normalised flux residual"
            )
        for ax in axes[-1]:
            ax.set_xlabel(r"Rest wavelength [$\mathrm{\AA}$]")
        fig.colorbar(
            mpl.cm.ScalarMappable(norm=score_colour_scale, cmap="viridis"),
            ax=axes,
            location="right",
            pad=0.02,
            fraction=0.025,
            shrink=0.6,
            ticks=np.arange(-2, 2.1, 0.5),
            label="Latent score $" + symbol + "$",
        )
        for fmt in ("pdf", "png"):
            fig.savefig(outdir / f"{filename}.{fmt}", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("reproduction.json"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs/score_sequences"))
    args = parser.parse_args()
    source = load_config(args.config.resolve())["norm_generation"]
    with (
        np.load(args.outdir / "spectra.npz") as data,
        np.load(source / "observed_spectra.npz") as observations,
    ):
        for score in ("s", "sp"):
            plot_sequence(data, observations, score, args.outdir)


if __name__ == "__main__":
    main()
