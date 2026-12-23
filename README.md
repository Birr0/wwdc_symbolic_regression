# WWDC symbolic regression

This code is designed to produce equations from galaxy spectra embeddings. We condition the embeddings in order to control them and
fit symbolic regression models to discover underlying forms.

The code follows these steps:
1. Get data.
2. Configure paths to data
3. Run equations.
4. Generate plots and tables.

The flow training and embedding generation are documented separately in
[wwdc_spectra](https://github.com/Birr0/wwdc_spectra).

## 1. Install
Firstly, clone the repo:
```bash
git clone https://github.com/Birr0/wwdc_symbolic_regression.git
cd wwdc_symbolic_regression
```

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) to install the package and
its dependencies. If `uv` is not already installed, install it with:

```bash
python -m pip install uv
```

From the repository root (the directory containing `pyproject.toml` and
`uv.lock`), run:

```bash
uv sync --frozen --python 3.12 --extra catalogues
source .venv/bin/activate
cp reproduction.example.json reproduction.json
```

## 2. Get the data

The data is available on Hugging Face:
[Birr001/wwdc-symbolic-regression](https://huggingface.co/datasets/Birr001/wwdc-symbolic-regression).
Download the release using:

```bash
uv run --frozen --extra catalogues python download_data.py --profile full
```

The full data is approximately 36 GB.

## 3. Configure paths

The full downloader generates a configuration with the correct local paths.
Copy it to the repository root:

```bash
cp data/paper/reproduction.json reproduction.json
```

For existing local data, edit the example configuration instead. Paths may be
absolute or relative to the configuration file.

| Setting | Input |
|---|---|
| `data_root` | Contains `galSpecExtra-dr8.fits`, `sdss/` and `sdss_II/`. |
| `embeddings` | Redshift-conditioned embeddings, with `train/`, `val/`, `test/`. |
| `norm_embeddings` | NORM-conditioned embeddings with the same splits. |
| `joint_embeddings` | Joint redshift/NORM-conditioned embeddings. |
| `cmd_cache` | Saved `vagc_join.parquet` catalogue for CMD plots. |
| `norm_generation` | Contains `generated_spectra.npz` and `observed_spectra.npz`. |
| `stellar_mlp_spectra` | Optional matched spectral cache for the total-mass MLP; see below. |
| `stellar_mlp_data_root` | Optional root containing `sdss/sdss_II_catalog`; enables automatic spectral-cache preparation. |

For the downloaded data, use `data/paper/data` as `data_root`,
`data/paper/conditioning/plot_cmd_latent_results/vagc_join.parquet` as `cmd_cache`,
and `data/paper/generation` as `norm_generation`. Keep the NORM checkpoint YAML
in its bundled `ckpts/` directory.

## 4. Run

```bash
# Check inputs and print the plan without launching searches.
python reproduce.py equations --selection validation --check

# Fit the symbolic equations and MLP comparisons required by the tables.
python reproduce.py equations --selection validation --threads 8

# Generate figures and tables from the completed run; no model fitting.
python reproduce.py plots --selection validation
python reproduce.py tables --selection validation
```

The equation stage prepares inputs, runs the symbolic searches, selects equations
using validation scores with these commands, evaluates them on the test data, and fits the MLP
comparisons.

The manuscript selects equations by validation performance and reports their test
scores. Use `--selection validation` consistently for all stages. Training-based
selection remains available with `--selection train` (the CLI default).

### MLP comparison of original and unconditional latent representations

Run this optional comparison directly from the repository root after
configuring the input data in `reproduction.json`.

```bash
out=outputs/ablation_full_train_mlp
for seed in 42 43 44; do
    python -m wwdc_repro.redshift.uncond_v_orig_mlp fit --seed "$seed" \
        --outdir "$out"
done
python -m wwdc_repro.redshift.uncond_v_orig_mlp compare --runs "$out" --outdir "$out"
```

The [extended symbolic regression comparison](src/wwdc_repro/redshift/uncond_v_orig_extended_sr.py)
raises the unconditional search length limit to 150 for seed 42. It compares
the shortest original and unconditional equations found at validation R² ≥ 0.800
and counts distinct latent variables and their total occurrences.

### Counterfactual spectra for Figures 10 and 11

For each of the five galaxies in Figure 5, we vary one latent score at a time
over 31 values from −2 to +2. Each figure shows the resulting spectra on the
left and their differences from the original reconstruction on the right.

**1. Prepare the flow models**

Complete steps 1–3 above using the full data release. Run the following
commands from the repository root. The release includes the trained weights.
To load them, we also need the model definitions from the version of
`wwdc_spectra` used in the paper.

Create a separate copy beside this repository so any existing checkout stays
unchanged. You only need to do this once.

```bash
git clone https://github.com/Birr0/wwdc_spectra.git ../wwdc_spectra-paper
git -C ../wwdc_spectra-paper checkout --detach 0895b4ed9dbe6815cbe641fd1f936c6d53197aa5
```

**2. Generate the counterfactual spectra**

`PYTHONPATH` lets Python import the model definitions. `TORCH_HOME` points
to the pretrained Spender weights in the full release. If you downloaded
the release elsewhere, replace `data/paper` with your release directory.

```bash
PYTHONPATH="$PWD/../wwdc_spectra-paper/src" TORCH_HOME="$PWD/data/paper/pretrained/torch" \
    uv run --frozen --extra inference python -m wwdc_repro.norm.generate_score_sequences
```

This saves both sequences and the original reconstructions in
`outputs/score_sequences/spectra.npz`.

**3. Plot the spectra and residuals**

```bash
uv run --frozen python -m wwdc_repro.norm.plot_score_sequences
```

The script saves PDF and PNG versions in `outputs/score_sequences/`.
To redraw the figures from the saved spectra, repeat only this step.

| Figure | Score varied | Held fixed | PDF |
|---|---|---|---|
| 10 | $s$ | Observed redshift | `s_sequence.pdf` |
| 11 | $S'$ | Observed normalisation | `s_prime_sequence.pdf` |

## 5. Check the results

The results are saved in the following places for inspection: 

| Output | Location |
|---|---|
| Figures | `outputs/paper/figures/` |
| CSV and LaTeX tables | `outputs/paper/tables/` |
| Equations, scores and intermediate data | `outputs/paper/work/` |
| Logs | `outputs/paper/logs/` |
| Stage completion records | `outputs/paper/equations.json`, `plots.json`, `tables.json` |


Code is licensed under [MIT](LICENSE).

## Manuscript-specific verification

The [MLP runs](https://huggingface.co/datasets/Birr001/wwdc-symbolic-regression/tree/fc5e9f4d70a33cc5a5875e5e7196f422f0372a99/benchmarks/manuscript-19) are published on Hugging Face
(approximately 14.9 GB). It contains the 15 Table 1/7 MLP runs, all 16 Table 8
configurations, fitted checkpoints and preprocessing, histories, validation
selection records, saved predictions, sample rows, and the raw and
normalised spectral caches. The asinh runs use the normalised cache with their
saved preprocessing.
You can download this manuscript-specific data separately from the original data release:

```bash
uv run --frozen --extra catalogues hf download Birr001/wwdc-symbolic-regression \
  --repo-type dataset \
  --revision fc5e9f4d70a33cc5a5875e5e7196f422f0372a99 \
  --include "benchmarks/manuscript-19/*" \
  --local-dir data/manuscript-19
```
