"""Compare original and unconditional stellar-mass equations at matched validation R²."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from wwdc_repro.redshift import frontier
from wwdc_repro.redshift.stellar_mass_mlp import sample_sources
from wwdc_repro.shared import fitting
from wwdc_repro.shared.data import TARGET, clean_target, load_sample
from wwdc_repro.shared.search_runs import input_hashes
from wwdc_repro.shared.utils import sha256
from wwdc_repro.workflows import run_total_mass
from wwdc_repro.workflows.paper_stages import load_config

SEED = 42
MAX_LENGTH = 150
# Operon can add four nodes for the outer scale and offset.
TREE_LIMIT = MAX_LENGTH - 4
THRESHOLD = 0.800


def fit(paths, outdir):
    """Run the released unconditional search with a larger tree limit.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Catalogue and embedding paths from the reproduction configuration.
    outdir : pathlib.Path
        Parent directory for the seed-42 search and completion record.
    """
    args = [
        "--max-length",
        str(TREE_LIMIT),
        "--embed-type",
        "uncond",
        "--seed",
        str(SEED),
        "--embeddings",
        str(paths["embeddings"]),
        "--galspec",
        str(paths["galspec"]),
        "--specgals-home",
        str(paths["specgals_home"]),
        "--out",
        str(outdir),
    ]
    run_total_mass.main(argv=args)


def verify_search(paths, runs):
    """Verify the extended unconditional search before scoring its equations.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Paths to the catalogues and embedding files used to compute input hashes.
    runs : pathlib.Path
        Parent directory of the seed-42 unconditional search containing
        the Pareto front and its completion record.

    Raises
    ------
    FileNotFoundError
        If the completion record, Pareto front or a required input is missing.
    ValueError
        If the recorded settings or input hashes differ from those expected
        for the extended search, or the Pareto front fails its checksum.
    """
    front = frontier.front_path(runs, "uncond", SEED)
    record = json.loads((front.parent / "search_complete.json").read_text())
    expected = {
        "target": TARGET,
        "arm": "uncond",
        "seed": SEED,
        "append_norm": False,
        "conditioning": "redshift",
        "parameters": fitting.search_parameters(SEED, {"max_length": TREE_LIMIT}),
        "input_hashes": input_hashes(sample_sources(paths)),
    }
    if record["configuration"] != expected:
        raise ValueError(
            "Extended search settings or inputs differ from the experiment"
        )
    if sha256(front) != record["outputs"][front.name]:
        raise ValueError(f"Changed Pareto front: {front}")


def first_match(frames, fronts, arm, limit):
    """Find the first validation-selected equation reaching the target R².

    Parameters
    ----------
    frames : dict[str, pandas.DataFrame]
        Cleaned galaxy samples by split.
    fronts : pathlib.Path
        Parent directory of the saved search.
    arm : str
        Representation to score, either orig or uncond.
    limit : int
        Largest permitted equation length including outer scaling.

    Returns
    -------
    dict
        Matched equation, validation score and latent coordinate counts.
        Empty measurements indicate that the search missed the threshold.
    """
    scores = frontier.score_fronts(
        frames, fronts, selection="validation", arms=(arm,), seeds=(SEED,)
    )
    if scores.length.max() > limit:
        raise ValueError(f"{arm} equation exceeds length {limit}")
    selected = frontier.select_by_budget(
        scores, selection="validation", arms=(arm,), seeds=(SEED,)
    )

    row = {"arm": arm, "seed": SEED, "target": THRESHOLD}
    if selected.empty:
        return row
    reached = selected[selected.validation_r2 >= THRESHOLD]
    # check first terms that exceed threshold
    if reached.empty:
        return row
    best = reached.loc[reached.budget.idxmin()]
    names = re.findall(r"\bX\d+\b", best.equation)  # Extract all terms
    return {
        **row,
        "chosen_length": int(best.chosen_length),
        "distinct": len(set(names)),
        "occurrences": len(names),
        "validation_r2": best.validation_r2,
        "equation": best.equation,
    }


def compare(paths, runs, outdir):
    """Compare the published original search with the extended unconditional run.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Catalogue and embedding paths from the reproduction configuration.
    runs : pathlib.Path
        Parent directory of the completed extended search.
    outdir : pathlib.Path
        Destination for the two rows of matched_thresholds.csv.
    """
    verify_search(paths, runs)
    frames = clean_target(
        load_sample(paths["embeddings"], paths["galspec"], paths["specgals_home"])
    )
    rows = [
        first_match(frames, Path("artifacts/fronts"), "orig", 29),
        first_match(frames, runs, "uncond", MAX_LENGTH),
    ]
    table = pd.DataFrame(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    table.to_csv(outdir / "matched_thresholds.csv", index=False)
    print(table.drop(columns="equation", errors="ignore").to_string(index=False))
    for row in rows:
        if "equation" not in row:
            print(f"{row['arm']} did not reach validation R² >= {THRESHOLD:.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "compare"))
    parser.add_argument("--config", type=Path, default=Path("reproduction.json"))
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--runs", type=Path, help="Extended search directory for compare"
    )
    args = parser.parse_args(argv)
    paths = load_config(args.config.resolve())
    if args.command == "fit":
        if args.runs:
            parser.error("--runs applies only to compare")
        fit(paths, args.outdir)
    else:
        compare(paths, args.runs or args.outdir, args.outdir)


if __name__ == "__main__":
    main()
