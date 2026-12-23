"""Full-training-split comparison of original and unconditional stellar-mass MLPs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import r2_score

from wwdc_repro.redshift import stellar_mass_mlp as bench
from wwdc_repro.shared.data import latent_array
from wwdc_repro.shared.search_runs import input_hashes, search_run
from wwdc_repro.shared.utils import sha256
from wwdc_repro.workflows.paper_stages import load_config

ARMS = ("orig", "uncond")
SEEDS = (42, 43, 44)
N_TRAIN = 352_896


def products():
    """List the expected output files for one MLP run.

    Returns
    -------
    list of str
        Paths relative to the seed's output directory, including shared
        sample files, fitted models, training histories, predictions and
        metrics for both representations.
    """
    files = ["results.json"]
    for split in bench.SPLITS:
        files.append(f"{split}_rows.csv")
    for arm in ARMS:
        for name in ("model.joblib", "trials.csv", "trial_metrics.csv"):
            files.append(f"{arm}/{name}")
        for split in bench.SPLITS:
            files.append(f"{arm}/{split}_predictions.csv")
        for h1, h2 in bench.WIDTHS:
            for rate in bench.RATES:
                trial = f"{arm}/{h1}-{h2}-lr{rate:g}"
                files.append(trial + ".joblib")
                files.append(trial + "_history.csv")
    return files


def fit(paths, seed, outdir):
    """Fit stellar-mass MLPs to original Spender latents and unconditional seeds.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Resolved input paths for ``embeddings``, ``galspec`` and ``specgals_home``.
    seed : int
        Random seed for MLP initialisation and training order in both fits.
    outdir : pathlib.Path
        Parent directory for ``seed{seed}/``, which stores the sample IDs,
        targets, models, training histories, predictions and scores.

    Raises
    ------
    ValueError
        If the cleaned training size differs from ``N_TRAIN`` or a completed
        run fails the configuration or file integrity checks.
    """
    settings = {
        "seed": seed,
        "n_train": N_TRAIN,
        "arms": list(ARMS),
        "threads": 4,
        "inputs": input_hashes(bench.sample_sources(paths)),
        "wrapper_sha256": sha256(Path(__file__)),
        "benchmark_sha256": sha256(Path(bench.__file__)),
        "fit_sha256": sha256(Path(bench.shared_mlp.__file__)),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "widths": bench.WIDTHS,
        "rates": bench.RATES,
        "max_epochs": 300,
        "patience": 25,
        "selection": "minimum validation MSE",
    }
    out = outdir / f"seed{seed}"
    with search_run(out, settings, products()) as required:
        if not required:
            return
        # load full sample
        frames = bench.benchmark_frames(paths, seed, full_train=True)
        if len(frames["train"]) != N_TRAIN:
            raise ValueError("Unexpected size of the cleaned training split")
        targets = {}
        for split, frame in frames.items():
            targets[split] = frame.lgm_tot_p50.to_numpy(dtype=np.float32)
            frame[["specObjID", "lgm_tot_p50"]].to_csv(
                out / f"{split}_rows.csv", index=False
            )

        results = []
        for arm in ARMS:
            arrays = {s: latent_array(frames[s], arm, s) for s in bench.SPLITS}
            results.append(
                bench.fit_arm(
                    arrays,
                    targets,
                    frames,
                    out / arm,
                    arm=arm,
                    seed=seed,
                    threads=settings["threads"],
                    max_epochs=settings["max_epochs"],
                    patience=settings["patience"],
                    widths=bench.WIDTHS,
                    rates=bench.RATES,
                )
            )
        (out / "results.json").write_text(
            json.dumps({"configuration": settings, "results": results}, indent=2)
        )


def compare(runs, outdir):
    """Verify paired MLP runs and summarise test R² across seeds.

    Parameters
    ----------
    runs : pathlib.Path
        Parent directory of the completed seed42, seed43 and seed44 runs.
    outdir : pathlib.Path
        Directory for ``selected.csv`` (selected models and test metrics),
        ``paired_scores.csv`` (scores and gaps by seed) and ``summary.csv``
        (mean, sample standard deviation, minimum and maximum across seeds).

    Raises
    ------
    ValueError
        If output verification fails, settings or samples differ across
        seeds, or model selection disagrees with the validation results.
    AssertionError
        If prediction rows, targets or recomputed R² values disagree with
        the saved records.

    Notes
    -----
    Each gap is the original test R² minus the unconditional test R² for
    the same seed. All seeds share the same test sample.
    """
    scores = []
    reference = None
    for seed in SEEDS:
        run = runs / f"seed{seed}"
        report = bench.verified_results(run)
        marker = json.loads((run / "search_complete.json").read_text())
        config = dict(report["configuration"])
        if marker["configuration"] != config or set(marker["outputs"]) != set(
            products()
        ):
            raise ValueError(f"Incomplete or inconsistent manifest for {run}")
        if config.pop("seed") != seed or config["n_train"] != N_TRAIN:
            raise ValueError(f"Unexpected seed or training size for {run}")
        rows = {s: marker["outputs"][f"{s}_rows.csv"] for s in bench.SPLITS}
        if reference is not None and reference != (config, rows):
            raise ValueError(f"Settings or ordered samples differ for {run}")
        reference = config, rows
        results = report["results"]
        if [r["arm"] for r in results] != list(ARMS):
            raise ValueError(f"Expected original and unconditional fits for {run}")
        for result in results:
            arm = result["arm"]
            folder = run / arm
            trials = pd.read_csv(folder / "trials.csv") # load selection details
            if len(trials) != len(bench.WIDTHS) * len(bench.RATES):
                raise ValueError(f"Incomplete trial grid for {folder}")
            best = trials.loc[trials.validation_mse_dex.idxmin(), "trial"] # find lowest MSE model
            if result["seed"] != seed or best != result["selected"]["trial"]:
                raise ValueError(
                    f"Inconsistent seed or validation selection for {folder}"
                )
            for split in bench.SPLITS:
                ids = pd.read_csv(run / f"{split}_rows.csv")
                pred = pd.read_csv(folder / f"{split}_predictions.csv") # load predictions
                np.testing.assert_array_equal(ids.specObjID, pred.specObjID) # check ids
                np.testing.assert_allclose(
                    ids.lgm_tot_p50, pred.truth, rtol=0, atol=1e-6
                ) # check observed lgm values are close
                np.testing.assert_allclose(
                    r2_score(pred.truth, pred.prediction),
                    result["metrics"][split]["r2"],
                    rtol=0,
                    atol=2e-6,
                )
            scores.append(
                {
                    "seed": seed,
                    "arm": arm,
                    **result["selected"],
                    **result["metrics"]["test"],
                }
            ) # append scores for best model

    selected = pd.DataFrame(scores)
    paired = selected.pivot(index="seed", columns="arm", values="r2").add_prefix(
        "full_"
    )
    paired["full_gap"] = paired.full_orig - paired.full_uncond # calculate gap
    summary = paired.agg(["mean", "std", "min", "max"]).T.rename(
        columns={"std": "sample_sd"}
    ) # summarise results via stats. T - transpose for readability

    # Save results
    outdir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(outdir / "selected.csv", index=False)
    paired.to_csv(outdir / "paired_scores.csv")
    summary.to_csv(outdir / "summary.csv")
    print(summary.to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--seed", type=int, choices=SEEDS, required=True)
    training.add_argument("--config", type=Path, default=Path("reproduction.json"))
    training.add_argument("--outdir", type=Path, required=True)
    summary = commands.add_parser("compare")
    summary.add_argument("--runs", type=Path, required=True)
    summary.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(load_config(args.config.resolve()), args.seed, args.outdir)
    else:
        compare(args.runs, args.outdir)


if __name__ == "__main__":
    main()
