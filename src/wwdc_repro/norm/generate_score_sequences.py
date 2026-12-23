"""Decode the seed-42 scores s and S' for the five Figure 5 galaxies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import spender
import sympy as sp
import torch
import yaml
from flow_matching.solver import ODESolver
from sklearn.preprocessing import StandardScaler
from spender.data.sdss import SDSS
from wwdc_spectra.models.model import LightningFlowMatching, WrappedModel

from wwdc_repro.redshift.frontier import front_path
from wwdc_repro.redshift.weights import raw_coefficients
from wwdc_repro.shared.data import (
    LATENT_DIMENSIONS,
    clean_target,
    latent_array,
    load_sample,
)
from wwdc_repro.shared.embedding import CHECKPOINT_SHA256, CONFIG_SHA256
from wwdc_repro.shared.equations import to_sympy
from wwdc_repro.shared.utils import sha256
from wwdc_repro.workflows.paper_stages import load_config

GRID = np.linspace(-2.0, 2.0, 31) # s and S' grid
NORM_CONFIG_SHA256 = "b854d40430da0ab5e807bc0a860f457581809a65cb8512b880962fecabfbb716"
NORM_SELECTION = Path(
    "artifacts/conditioning/reference/norm_analysis/"
    "validation_selected_final.csv"
)


def extract_latent_score_directions():
    """Extract the unit vectors from the two published seed-42 equations.

    Returns
    -------
    tuple of numpy.ndarray
        Signed directions for s (fixed redshift) and S' (fixed normalisation).
    """
    front = pd.read_csv(front_path(Path("artifacts/fronts"), "cond+z", 42))
    equation = front.loc[front.Length == 24, "Equation"].item()

    w = -raw_coefficients(equation) # use the negative of s for interpretability. Increasing s increases predicted mass.
    selected = pd.read_csv(NORM_SELECTION).query(
        "arm == 'norm_cond+z' and seed == 42 and budget == 15 and Length == 15"
    )
    expr = to_sympy(selected.equation.item(), 12) # 12 input vars (X1-10, norm, z)
    a = np.array([float(sp.diff(expr, x)) for x in sp.symbols("X1:11")]) # find coefficients via differentiation
    for vector in (w, a):
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length == 0:
            raise ValueError("Expected a finite, nonzero latent direction")
    return w / np.linalg.norm(w), a / np.linalg.norm(a) # return normalised coefficients


def sample(paths, embeddings, ids):
    """Fit the conditional latent scaler and select the Figure 5 galaxies.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Resolved catalogue paths keyed by ``galspec`` and ``specgals_home``.
    embeddings : pathlib.Path
        Directory containing the embedding splits for the selected flow.
    ids : array-like
        Spectrum IDs in the order shown in Figure 5.

    Returns
    -------
    scaler : StandardScaler
        Scaler fitted to the ten conditional coordinates of the cleaned
        training sample only.
    galaxies : pandas.DataFrame
        Cleaned test rows indexed by ``specObjID`` in the requested order.

    Raises
    ------
    KeyError
        If any requested spectrum ID is absent from the cleaned test split.
    """
    frames = clean_target(
        load_sample(embeddings, paths["galspec"], paths["specgals_home"])
    ) # get clean data splits
    train = latent_array(frames["train"], "cond", "train") # get train split for X1-10
    return StandardScaler().fit(train), frames["test"].set_index("specObjID").loc[ids] # get latent standard scaling fitter
    # and selected galaxies from Fig 5


def shift_conditional_latents(conditional_latents, scaler, direction):
    """Generate counterfactual conditional latents by varying the latent score.

    For each galaxy, standardise the conditional latent and calculate its
    original latent score (s or S'). Shift the standardised latent along
    the corresponding unit coefficient vector to achieve each target
    score, preserving all components orthogonal to this direction.
    Finally, reverse the standardisation to obtain the counterfactual
    latents for the forward flow.

    Parameters
    ----------
    conditional_latents : numpy.ndarray
        Unstandardised conditional latents, one per galaxy.
    scaler : StandardScaler
        Training scaler for this flow.
    direction : numpy.ndarray
        Unit vector derived from the latent coefficients of the equation
        discovered by symbolic regression. Projecting a standardised
        conditional latent onto this vector gives the latent score s or S'.

    Returns
    -------
    reference : numpy.ndarray
        Original latent score (s or S') prior to
        the counterfactual intervention.
    shifted_latents : numpy.ndarray
        Unstandardised latents with shape (N, GRID_SIZE + 1, LATENT_SIZE) for the Figure 5 sample.
        The axes index galaxies, latents per galaxy and latent coordinates.
        For each galaxy, index 0 on the second axis holds the original latent,
        followed by 31 counterfactual latents in ascending order of s or S'.
    """
    x = scaler.transform(conditional_latents.astype(float))
    reference = x @ direction # Get weighted linear sum of standardised latents (s or S')
    delta = GRID[None, :] - reference[:, None]  # change required to move each galaxy from original to target score
    shifted = x[:, None, :] + delta[:, :, None] * direction # counterfactual conditional latents
    np.testing.assert_allclose(
        shifted @ direction, np.broadcast_to(GRID, delta.shape), atol=1e-12, rtol=0
    ) # check s/s' match the target values
    # Check that varying s or S' leaves all orthogonal components unchanged.
    projection = np.eye(len(direction)) - np.outer(direction, direction)
    np.testing.assert_allclose((shifted - x[:, None, :]) @ projection, 0, atol=1e-12)
    raw = shifted * scaler.scale_ + scaler.mean_ # Undo standardisation before passing the counterfactual latents through the forward flow.
    return reference, np.concatenate([conditional_latents[:, None, :], raw], axis=1)


def load_flow(embeddings, checkpoint_hash, config_hash, spender_weights):
    """Load the conditional flow and Spender model for CPU inference.

    Verify the checkpoint and its YAML configuration before restoring the
    trained weights. The solver maps between conditional latents and Spender
    latents at fixed redshift or normalisation, depending on the checkpoint loaded.

    Parameters
    ----------
    embeddings : pathlib.Path
        Path to ``embeddings/<run>``. The checkpoint and configuration are
        read from ``ckpts/<run>.ckpt`` and ``ckpts/<run>.yaml``.
    checkpoint_hash : str
        Expected SHA-256 digest of the flow checkpoint.
    config_hash : str
        Expected SHA-256 digest of the YAML configuration.
    spender_weights : pathlib.Path
        Local Spender I weights from the full data release.

    Returns
    -------
    solver : ODESolver
        ODE solver using the trained conditional velocity field.
    spender_model : torch.nn.Module
        Spender I model in evaluation mode. Its decoder maps Spender
        latents to rest-frame spectra.

    Raises
    ------
    FileNotFoundError
        If the checkpoint or YAML configuration is missing.
    ValueError
        If either file fails its checksum verification.
    RuntimeError
        If the checkpoint weights do not match the model architecture.
    """
    checkpoint = embeddings.parents[1] / "ckpts" / f"{embeddings.name}.ckpt"
    config = checkpoint.with_suffix(".yaml")
    if sha256(checkpoint) != checkpoint_hash or sha256(config) != config_hash:
        raise ValueError(
            f"Checkpoint or configuration differs from release: {checkpoint}"
        )
    # Load explicitly on CPU and preserve the checkpoint's keys.
    spender_model = spender.load_model(str(spender_weights), SDSS(), map_location="cpu")
    flow = LightningFlowMatching(
        base_model=torch.nn.ModuleDict({"model": spender_model}),
        lr=0.0001,
        batch_size=512,
        code_dim=LATENT_DIMENSIONS,
        hidden_dim=1024,
        catalog=yaml.safe_load(config.read_text())["data"]["y_catalog"],
        n_steps=20,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    flow.load_state_dict(state["state_dict"], strict=True)
    flow.eval()
    return ODESolver(velocity_model=WrappedModel(flow.vf)), spender_model


def solve(solver, x, condition, reverse=False):
    """Integrate the conditional flow with 100 midpoint steps per spectrum."""
    return solver.sample(
        x_init=torch.as_tensor(x, dtype=torch.float32),
        y=torch.tensor(condition, dtype=torch.float32)[:, None],
        cfg_scale=1.0,
        time_grid=torch.tensor([1.0, 0.0] if reverse else [0.0, 1.0]),
        step_size=0.01,
        method="midpoint",
    )


def decode(solver, model, shifted_latents, condition, baseline):
    """Decode the original and counterfactual latents into rest-frame spectra.

    Apply the forward flow at each galaxy's observed redshift or normalisation,
    holding that condition fixed across the counterfactual
    scores. Use the Spender decoder
    to convert the resulting counterfactual latent vectors into spectra.

    Parameters
    ----------
    solver : ODESolver
        Solver for the trained conditional flow.
    model : torch.nn.Module
        Spender I model in evaluation mode.
    shifted_latents : numpy.ndarray of shape (N, GRID_SIZE + 1, LATENT_SIZE)
        Unstandardised latents for N galaxies. The first latent for each galaxy
        is the original, followed by one latent per target score.
    condition : numpy.ndarray of shape (N,)
        Observed redshift or standardised log normalisation for each galaxy.
    baseline : numpy.ndarray of shape (N, N_WAVE)
        Reference spectra used to check the original reconstructions.

    Returns
    -------
    reconstruction : numpy.ndarray of shape (N, N_WAVE)
        Spectra decoded from the original latents.
    counterfactuals : numpy.ndarray of shape (N, GRID_SIZE, N_WAVE)
        Spectra in target score order, with wavelength along the last axis.

    Raises
    ------
    ValueError
        If any decoded flux is non-finite.
    AssertionError
        If a reconstruction differs from its baseline by more than 0.001
        in absolute normalised flux at any wavelength.
    """
    n, count, dim = shifted_latents.shape
    latent = solve(
        solver, shifted_latents.reshape(-1, dim), np.repeat(condition, count)
    )
    normalised_spectra = model.decoder(latent).numpy().reshape(n, count, -1)
    if not np.isfinite(normalised_spectra).all():
        raise ValueError("Non-finite values in decoded spectra")
    np.testing.assert_allclose(normalised_spectra[:, 0], baseline, atol=1e-3, rtol=0)
    # check consistency with Figure 5
    return normalised_spectra[:, 0], normalised_spectra[:, 1:]


@torch.inference_mode()
def generate(paths, outdir):
    """Generate counterfactual spectra for the galaxies in Figure 5.

    Independently vary the latent scores s and S' over 31 equally spaced
    target values between -2 and 2, holding the observed redshift and
    normalisation fixed in their respective conditional flows.

    Save the original reconstructions and counterfactual spectra for
    both latent scores.

    Parameters
    ----------
    paths : dict[str, pathlib.Path]
        Resolved release paths, including the Figure 5 generation archive.
    outdir : pathlib.Path
        Destination for the spectral arrays in spectra.npz.
    """
    spender_weights = (
        paths["data_root"].parent
        / "pretrained/torch/hub/checkpoints/spender.sdss.paperI-08798cbc.pt"
    )
    source = paths["norm_generation"]
    metadata = json.loads((source / "metadata.json").read_text())
    ids = np.array([row["specObjID"] for row in metadata["rows"]])
    w, a = extract_latent_score_directions()

    # Redshift flow: invert each original Spender latent at its observed redshift.
    scaler, chosen = sample(paths, paths["embeddings"], ids)
    z = chosen.z_x.to_numpy(copy=True)
    np.testing.assert_allclose(z, [r["z"] for r in metadata["rows"]], atol=1e-7)
    solver, model = load_flow(
        paths["embeddings"], CHECKPOINT_SHA256, CONFIG_SHA256, spender_weights
    )
    orig = latent_array(chosen, "orig", "test")
    conditional_latents = solve(solver, orig, z, reverse=True).numpy()
    s_ref, shifted_latents = shift_conditional_latents(conditional_latents, scaler, w)
    baseline = model.decoder(torch.tensor(orig, dtype=torch.float32)).numpy()
    s_reconstruction, s_flux = decode(solver, model, shifted_latents, z, baseline)
    wave = model.wave_rest.numpy()

    # Normalisation flow: reuse the Figure 5 inversion at the observed flux.
    scaler, chosen = sample(paths, paths["norm_embeddings"], ids)
    np.testing.assert_allclose(chosen.z_x, z, atol=1e-7)
    with np.load(source / "generated_spectra.npz") as archive: # load previous Figure 5 Norm conditioned embeddings
        np.testing.assert_array_equal(archive["wave_rest"], wave)
        norm = archive["reference_norm"]
        np.testing.assert_allclose(
            norm, [r["reference_norm"] for r in metadata["rows"]]
        )
        conditional_latents = archive["conditional_seed"]
        sp_ref, shifted_latents = shift_conditional_latents(conditional_latents, scaler, a)
        baseline = archive["decoded_raw"][:, archive["factors"] == 1][:, 0]
    context = (np.log10(norm.astype(float)) - metadata["condition_mean"]) / metadata[
        "condition_std"
    ] # norm conditioning (standardised prior to use in flow model)
    solver, model = load_flow(
        paths["norm_embeddings"],
        metadata["checkpoint_sha256"],
        NORM_CONFIG_SHA256,
        spender_weights,
    )
    np.testing.assert_array_equal(model.wave_rest.numpy(), wave)
    sp_reconstruction, sp_flux = decode(
        solver, model, shifted_latents, context, baseline
    )
    np.testing.assert_allclose(sp_reconstruction, s_reconstruction, atol=1e-3, rtol=0)

    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / "spectra.npz",
        ids=ids,
        wave=wave,
        z=z,
        norm=norm,
        grid=GRID,
        direction=w,
        s_ref=s_ref,
        s_flux=s_flux,
        s_reconstruction=s_reconstruction,
        sp_direction=a,
        sp_ref=sp_ref,
        sp_flux=sp_flux,
        sp_reconstruction=sp_reconstruction,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("reproduction.json"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs/score_sequences"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    generate(load_config(args.config.resolve()), args.outdir)


if __name__ == "__main__":
    main()
