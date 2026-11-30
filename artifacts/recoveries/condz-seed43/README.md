# Seed 43, conditional+redshift, length 5: coefficient recovery

The historical CSV exported the native expression using six decimal places
(`Equation`) and twelve decimal places (`Equation_p12`). It contained a product
of `691408658867591053312` and approximately `1.2197915505436653e-20`.
Both text formats rounded the small factor to zero, deleting the redshift term.
The stored scores were evaluated from the native model before text export.
This is a serialization loss, not floating-point underflow or a failed fit.

The verified native rerun gives the simplified equation

```
9.70062732696533203125 + 8.4337444005941506 * z
```

The unsimplified 60-decimal expressions are preserved in `rerun_front.csv` and
the `Equation_p60` column of the corrected seed-43 archive CSV. Its four-digit
rendering is `9.701 + 8.434 z`, matching the existing manuscript equation.
No coefficient was inferred from a printed equation or from a test score.

## Recovery and checks

The run used the historical code, pinned script environment, seed 43 and
original sample. All 23 ordered lengths and exported expressions match the
archive at both six and twelve decimal places. Native training and test R²
scores agree with all archived scores to absolute tolerance 1e-7. This does not
claim that unavailable original native trees can be compared bit-for-bit.

Independent evaluation of the precise L=5 export gives:

| Split | Rows | Exported-expression R² | Native-rerun R² |
|---|---:|---:|---:|
| Training subset | 10,000 | 0.5441100477 | 0.5441100417 |
| Validation | 44,246 | 0.5356912935 | 0.5356912910 |
| Test | 44,141 | 0.5422043468 | 0.5422043478 |

The broken six-decimal expression instead gives test R² = -2.4586238177.

`manifest.json` pins the original CSV, historical source, script, lockfile,
input files, training IDs, versions and parameters. Its data paths are relative
to `$DATA_ROOT`. `checks.json` records the exact archived-string comparisons;
`precision_verification.json` records independent scores.

Recreate the recovery in a new output directory:

```bash
uv run --script --locked experiments/rerun_sr.py \
  --arm cond+z --seed 43 --data-root "$DATA_ROOT" \
  --outdir outputs/seed43-coefficient-recovery
```

## Archive correction

The active archive at
`artifacts/fronts/job_results_lgm_tot_p50_cond+z_seed43/pareto_fronts.csv`
now contains `Equation_p60` for all 23 verified native rerun expressions.
Every original column, including historical scores and six-/twelve-decimal
strings, is preserved. `original_front.csv` retains the original file byte for
byte; `archive_update.json` records both file hashes. The active archive's
checksum and size are updated in `artifacts/fronts_manifest.json`.

The existing appendix and scoring code already prefers `Equation_p60`, so no
special-case recovery override or table footnote is needed. Restoring the L=5
expression also makes it eligible for selection again; the saved-workflow
reference counts are updated only after comparing the original and repaired
runs. The manuscript's rounded expression itself was already correct.

Existing generated files under a user's `$DATA` or output directory are not
rewritten by a Git pull. Regenerate the saved workflow using the updated checkout
and a new output directory. A new symbolic search is not required.

Before/after workflow verification is recorded in `workflow_verification.json`.
Only seed 43, L=5 changes eligibility: selectable candidates increase from
365 to 366 and selected budget rows from 447 to 448. Every previously selected
length is unchanged; the largest existing test-score difference is 5.25e-7,
within the existing 1e-6 tolerance. All 70 appendix historical scores are
unchanged. Besides restoring L=5, full precision corrects the final displayed
digit of the seed-43 L=25 X9 coefficient (0.01726 to 0.01727) and the L=29
constant (0.01918 to 0.01917).
