#!/usr/bin/env python3
"""Generate the revised ERMC paper figures.

This is a standalone Python script converted from the notebook-style plotting code.
Run it from the project root so that the ``Results`` and ``ERMC_Lib`` directories
are available.

Generated files
---------------
1. Figures/Energy-Xi-Sample.pdf
   Energy (hbar omega_0) versus xi distribution (left) and sample count (right).
2. Figures/Epoch-Speedup-Time-Sample.pdf
   Speedup and epoch count (left column) combined with the three-line timing panel
   (right column).
3. Figures/Energy-Layer-Time.pdf
   Energy (hbar omega_0) and training time versus layer count in a 3 x 2 layout.
4. Figures/ChangeOfVariables.pdf
   Energy (hbar omega_0) and computation time versus alpha for VMC and ERMC-VMC in a 1 x 2 layout.
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import product
from pathlib import Path
from typing import Any, Iterable

# Keep the plotting/data-loading process on CPU, as in the original notebook.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

try:
    import dill
except ImportError as exc:
    raise SystemExit("This script requires dill. Install it with: pip install dill") from exc
import matplotlib.pyplot as plt
import numpy as np

try:
    import scienceplots  # noqa: F401  # registers the ``science`` style

    plt.style.use(["science", "no-latex"])
except ImportError:
    print(
        "Warning: scienceplots is not installed; using Matplotlib's default style.",
        file=sys.stderr,
    )

# These imports may be needed by dill while reconstructing saved objects.
sys.path.append(str(Path.cwd()))
sys.path.append(str(Path.cwd() / "ERMC_Lib"))
try:
    from ERMC_Lib.ERMC import ERMC  # noqa: F401
    from ERMC_Lib.VMC import VMC  # noqa: F401
except ImportError as exc:
    print(
        "Warning: ERMC_Lib could not be imported. Loading dill files may fail "
        f"unless the project is run from its root directory: {exc}",
        file=sys.stderr,
    )


RESULTS_DIR = Path("Results")
FIGURES_DIR = Path("Figures")


ExperimentArgs = tuple[str, str, str, str, str, str, str, str, str]


def _experiment_product(
    *,
    experiment: str,
    xi_distributions: Iterable[str],
    psis: Iterable[str],
    n_samples: Iterable[str],
    n_parts: str,
    n_dims: str,
    repetitions: Iterable[str],
    hamiltonian: str,
) -> list[ExperimentArgs]:
    return list(
        product(
            xi_distributions,
            psis,
            ["Standard"],
            repetitions,
            [hamiltonian],
            n_samples,
            [n_parts],
            [n_dims],
            [experiment],
        )
    )


def generate_load_map() -> dict[str, list[ExperimentArgs]]:
    """Build the result-file lookup map used by the requested figures."""
    load_map: dict[str, list[ExperimentArgs]] = {}

    load_map["HarmonicOscillator-Sample"] = _experiment_product(
        experiment="Sample",
        xi_distributions=["Binomial"],
        psis=["Gaussian"],
        n_samples=["10", "100", "1000", "10000", "100000", "1000000", "10000000"],
        n_parts="1",
        n_dims="1",
        repetitions=["5"],
        hamiltonian="HarmonicOscillator",
    )

    load_map["HarmonicOscillator-Xi"] = _experiment_product(
        experiment="Xi",
        xi_distributions=["Binomial", "Gaussian", "Exponential", "LogNormal", "Gamma", "Uniform"],
        psis=["Gaussian"],
        n_samples=["1000000"],
        n_parts="1",
        n_dims="1",
        repetitions=["5"],
        hamiltonian="HarmonicOscillator",
    )

    layer_specs = {
        "HarmonicOscillator": ("HarmonicOscillator", "2", "3"),
        "Anharmonic": ("DeformedGaussian", "1", "1"),
        "Gezerlis": ("Gezerlis", "4", "3"),
    }
    for display_name, (file_hamiltonian, n_parts, n_dims) in layer_specs.items():
        load_map[f"{display_name}-Layer"] = _experiment_product(
            experiment="Layer",
            xi_distributions=["Binomial"],
            psis=["Gaussian"],
            n_samples=["1000000"],
            n_parts=n_parts,
            n_dims=n_dims,
            repetitions=["1", "2", "3", "5", "10"],
            hamiltonian=file_hamiltonian,
        )

    return load_map


CARTESIAN_PRODUCTS = generate_load_map()


def _result_stem(args: ExperimentArgs) -> str:
    xi, psi, block, repetition, hamiltonian, n_sample, n_part, n_dim, experiment = args
    return (
        f"{block}-{repetition}-{hamiltonian}-{psi}-{xi}-"
        f"{n_sample}-{n_part}-{n_dim}-{experiment}"
    )


def _result_key(args: ExperimentArgs, experiment: str) -> str:
    xi, psi, block, repetition, _, n_sample, _, _, _ = args
    if experiment == "Ansatz":
        return psi
    if experiment == "Sample":
        return n_sample
    if experiment == "Xi":
        return xi
    if experiment == "Layer":
        return f"{block}-{repetition}"
    raise ValueError(f"Unsupported experiment type: {experiment}")


def load_results(
    hamiltonian: str,
    experiment: str,
    *,
    suffix: str = "ERMC",
    required: bool = True,
) -> dict[str, Any]:
    """Load all available results for one experiment.

    Parameters
    ----------
    hamiltonian:
        Display/lookup name used in ``CARTESIAN_PRODUCTS``.
    experiment:
        One of ``Sample``, ``Xi``, or ``Layer`` for the revised figures.
    suffix:
        Result-file suffix, e.g. ``ERMC`` or ``ERMCNoBatch``.
    required:
        Raise when no files were found. Missing individual files are reported and
        skipped so partially completed sweeps can still be plotted.
    """
    map_key = f"{hamiltonian}-{experiment}"
    if map_key not in CARTESIAN_PRODUCTS:
        raise KeyError(f"No load map is defined for {map_key!r}.")

    loaded: dict[str, Any] = {}
    for args in CARTESIAN_PRODUCTS[map_key]:
        key = _result_key(args, experiment)
        path = RESULTS_DIR / f"{_result_stem(args)}-{suffix}"
        try:
            with path.open("rb") as file:
                loaded[key] = dill.load(file)
        except FileNotFoundError:
            print(f"Missing result, skipped: {path}", file=sys.stderr)
        except Exception as exc:  # corrupted/incompatible pickle, missing class, etc.
            print(f"Could not load {path}: {exc}", file=sys.stderr)

    if required and not loaded:
        raise FileNotFoundError(
            f"No result files were loaded for {map_key} with suffix {suffix!r}."
        )
    return loaded


def _sorted_items(results: dict[str, Any], key_kind: str) -> list[tuple[str, Any]]:
    if key_kind == "numeric":
        return sorted(results.items(), key=lambda item: int(item[0]))
    if key_kind == "layer":
        return sorted(results.items(), key=lambda item: int(item[0].split("-")[-1]))
    return list(results.items())


def preprocess_energy(
    results: dict[str, Any], *, key_kind: str = "categorical"
) -> tuple[list[str], np.ndarray, np.ndarray]:
    labels: list[str] = []
    means: list[float] = []
    standard_errors: list[float] = []

    for label, result in _sorted_items(results, key_kind):
        energy = np.asarray(result.ermc_result.energy)
        if energy.size == 0:
            raise ValueError(f"Energy array for {label!r} is empty.")
        labels.append(label)
        means.append(float(np.mean(energy)))
        standard_errors.append(float(np.sqrt(np.var(energy) / energy.size)))

    return labels, np.asarray(means), np.asarray(standard_errors)


def preprocess_time(
    results: dict[str, Any], *, key_kind: str = "numeric"
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels: list[str] = []
    batch: list[float] = []
    full: list[float] = []
    sampling: list[float] = []

    for label, result in _sorted_items(results, key_kind):
        labels.append(label)
        batch.append(float(np.sum(result.ermc_result.history_batch.history["epoch_time"])))
        full.append(float(np.sum(result.ermc_result.history_full.history["epoch_time"])))
        sampling.append(float(result.sample.time_))

    batch_array = np.asarray(batch)
    full_array = np.asarray(full)
    sampling_array = np.asarray(sampling)
    total = batch_array + full_array + sampling_array
    return labels, batch_array, full_array, sampling_array, total


def _panel_label(ax: plt.Axes, label: str, xytext: tuple[float, float] = (-35, -10)) -> None:
    """Place panel labels just outside the upper-left corner of an axes."""
    ax.annotate(
        label,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=xytext,
        textcoords="offset points",
        fontweight="bold",
        ha="right",
        va="bottom",
        clip_on=False,
    )



def plot_energy_xi_sample(
    xi_results: dict[str, Any],
    sample_results: dict[str, Any],
    output: Path,
) -> None:
    """Combine Energy-Xi and Energy-Sample horizontally."""
    xi_labels, xi_energy, xi_error = preprocess_energy(xi_results)
    sample_labels, sample_energy, sample_error = preprocess_energy(
        sample_results, key_kind="numeric"
    )

    xi_abbreviations = {
        "Binomial": "Bin.",
        "Gaussian": "Gauss.",
        "Exponential": "Exp.",
        "LogNormal": "LogN.",
        "Gamma": "Gam.",
        "Uniform": "Uni.",
    }
    xi_labels = [xi_abbreviations.get(label, label) for label in xi_labels]
    sample_counts = np.asarray([int(label) for label in sample_labels])

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45), constrained_layout=True)
    ax_xi, ax_sample = axes

    ax_xi.errorbar(
        xi_labels,
        xi_energy,
        yerr=xi_error,
        fmt="o",
        linestyle="--",
        solid_capstyle="projecting",
        capsize=2,
    )
    ax_xi.set_xlabel(r"$\chi$")
    ax_xi.set_ylabel(r"$E_\mathrm{ER}$ ($\hbar \omega_0$)")
    ax_xi.minorticks_off()
    _panel_label(ax_xi, "(a)")

    ax_sample.errorbar(
        sample_counts,
        sample_energy,
        yerr=sample_error,
        fmt="o",
        linestyle="--",
        solid_capstyle="projecting",
        capsize=2,
    )
    ax_sample.set_xscale("log")
    ax_sample.set_xlim(6, 3.0e7)
    ax_sample.set_xlabel(r"$N_s$")
    ax_sample.set_ylabel("")
    _panel_label(ax_sample, "(b)", (-10, -10))

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_speedup_data(
    sample_results: dict[str, Any],
    no_batch_results: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate sample counts, ERMC speedup, and full-training epoch counts."""
    vmc_path = RESULTS_DIR / "HarmonicOscillator-Gaussian-1000000-1-1-VMC"
    with vmc_path.open("rb") as file:
        vmc = dill.load(file)

    vmc_compute = np.asarray(vmc.time_compute_history, dtype=float)
    vmc_sampling = np.asarray(vmc.time_sampling_history, dtype=float)
    vmc_time_per_reference_run = float(np.mean(vmc_compute) + np.mean(vmc_sampling))

    common_keys = sorted(
        set(sample_results).intersection(no_batch_results), key=int
    )
    if not common_keys:
        raise ValueError(
            "No common sample sizes were found between ERMC and ERMCNoBatch results."
        )

    samples: list[int] = []
    ermc_total_times: list[float] = []
    epoch_counts: list[int] = []

    for key in common_keys:
        ermc = sample_results[key]
        no_batch = no_batch_results[key]

        batch_time = float(np.sum(ermc.ermc_result.history_batch.history["epoch_time"]))
        full_time = float(np.sum(ermc.ermc_result.history_full.history["epoch_time"]))
        sampling_time = float(ermc.sample.time_)

        samples.append(int(key))
        ermc_total_times.append(batch_time + full_time + sampling_time)
        epoch_counts.append(
            len(no_batch.ermc_result.history_full.history["epoch_time"])
        )

    sample_array = np.asarray(samples, dtype=float)
    epoch_array = np.asarray(epoch_counts, dtype=float)
    ermc_time_array = np.asarray(ermc_total_times, dtype=float)

    # Scale the measured 10^6-sample VMC iteration time to each actual N_s value.
    vmc_extrapolated = (
        vmc_time_per_reference_run * (sample_array / 1_000_000.0) * epoch_array
    )
    speedup = vmc_extrapolated / ermc_time_array
    return sample_array, speedup, epoch_array


def plot_epoch_speedup_time_sample(
    sample_results: dict[str, Any],
    no_batch_results: dict[str, Any],
    output: Path,
) -> None:
    """Combine Epoch-Speedup and the revised three-line Time-Sample plot."""
    speed_samples, speedup, epoch_counts = load_speedup_data(
        sample_results, no_batch_results
    )
    labels, batch, full, sampling, total = preprocess_time(
        sample_results, key_kind="numeric"
    )
    time_samples = np.asarray([int(label) for label in labels])
    training = batch + full

    fig = plt.figure(figsize=(7.2, 4.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.35))
    ax_speedup = fig.add_subplot(grid[0, 0])
    ax_epochs = fig.add_subplot(grid[1, 0], sharex=ax_speedup)
    ax_time = fig.add_subplot(grid[:, 1])

    ax_speedup.plot(speed_samples, speedup, linestyle="--", marker="o")
    ax_speedup.set_xscale("log")
    ax_speedup.set_yscale("log")
    ax_speedup.set_ylabel("Speedup")
    ax_speedup.tick_params(labelbottom=False)
    _panel_label(ax_speedup, "(a)", (-30, -10))

    ax_epochs.plot(speed_samples, epoch_counts, linestyle="--", marker="o")
    ax_epochs.set_xscale("log")
    ax_epochs.set_xlabel(r"$N_s$")
    ax_epochs.set_ylabel("Epoch count")
    _panel_label(ax_epochs, "(b)", (-30, -10))

    # One subplot with the requested three timing curves.
    ax_time.plot(time_samples, sampling, linestyle="--", marker="o", label="Sampling")
    ax_time.plot(time_samples, training, linestyle="--", marker="s", label="Training")
    ax_time.plot(time_samples, total, linestyle="--", marker="^", label="Total")
    ax_time.set_xscale("log")
    ax_time.set_yscale("log")
    ax_time.set_xlabel(r"$N_s$")
    ax_time.set_ylabel("Time (s)")
    ax_time.legend()
    _panel_label(ax_time, "(c)", (-25, -10))

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _layer_count(labels: Iterable[str]) -> np.ndarray:
    return np.asarray([int(label.split("-")[-1]) for label in labels])


def plot_energy_layer_time(
    harmonic_results: dict[str, Any],
    anharmonic_results: dict[str, Any],
    gezerlis_results: dict[str, Any],
    output: Path,
) -> None:
    """Combine Energy-Layer and Layer-Time as a 3 x 2 figure."""
    datasets = [
        ("Harm. Osc.", harmonic_results),
        ("Anharmonic", anharmonic_results),
        ("Gezerlis", gezerlis_results),
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(7.0, 7.2),
        sharex="col",
        constrained_layout=True,
    )

    left_column_labels = ["(a)", "(b)", "(c)"]
    right_column_labels = ["(d)", "(e)", "(f)"]

    for row, (title, results) in enumerate(datasets):
        energy_labels, energy, energy_error = preprocess_energy(
            results, key_kind="layer"
        )
        time_labels, batch, full, _, _ = preprocess_time(
            results, key_kind="layer"
        )

        energy_layers = _layer_count(energy_labels)
        time_layers = _layer_count(time_labels)
        training_time = batch + full

        ax_energy = axes[row, 0]
        ax_time = axes[row, 1]

        ax_energy.errorbar(
            energy_layers,
            energy,
            yerr=energy_error,
            fmt="o",
            linestyle="--",
            solid_capstyle="projecting",
            capsize=2,
        )
        ax_energy.set_ylabel(r"$E_\mathrm{ER}$ ($\hbar \omega_0$)")
        ax_energy.set_title(title)
        _panel_label(ax_energy, left_column_labels[row])

        ax_time.plot(time_layers, training_time, linestyle="--", marker="o")
        ax_time.set_ylabel("Time (s)")
        ax_time.set_title(title)
        _panel_label(ax_time, right_column_labels[row])

    axes[-1, 0].set_xlabel("Layer count")
    axes[-1, 1].set_xlabel("Layer count")
    axes[0, 0].set_title(r"$E_\mathrm{ER}$ ($\hbar \omega_0$): Harm. Osc.")
    axes[0, 1].set_title("Training time: Harm. Osc.")
    axes[1, 0].set_title(r"$E_\mathrm{ER}$ ($\hbar \omega_0$): Anharmonic")
    axes[1, 1].set_title("Training time: Anharmonic")
    axes[2, 0].set_title(r"$E_\mathrm{ER}$ ($\hbar \omega_0$): Gezerlis")
    axes[2, 1].set_title("Training time: Gezerlis")

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_change_of_variables(output: Path) -> None:
    """Recreate ChangeOfVariables.pdf with energy and per-alpha total time.

    The timing panel is an end-to-end, per-point comparison:

    * VMC samples separately for every alpha, so point ``i`` is
      ``time_sampling_history[i] + time_compute_history[i]``.
    * ERMC-VMC samples once before the alpha loop and reuses that sample.  For a
      standalone per-alpha comparison, the same recorded sampling cost is added
      to every alpha-specific computation time.  Consequently, summing the
      plotted ERMC-VMC points would overcount the one-time sampling cost and
      must not be interpreted as the wall time of the complete alpha sweep.
    """
    vmc_path = RESULTS_DIR / "HarmonicOscillator-Gaussian-1000000-1-1-VMC"
    ermcvmc_path = (
        RESULTS_DIR / "HarmonicOscillator-Gaussian-Binomial-1000000-1-1-ERMCVMC"
    )

    with vmc_path.open("rb") as file:
        vmc = dill.load(file)
    with ermcvmc_path.open("rb") as file:
        ermcvmc = dill.load(file)

    vmc_alpha = np.asarray(
        [psi.psi_args["alpha"] for psi in vmc.psi_history], dtype=float
    )
    vmc_energy_history = np.asarray(vmc.energy_history, dtype=float)
    vmc_energy_mean = np.mean(vmc_energy_history, axis=1)
    vmc_energy_se = np.sqrt(
        np.var(vmc_energy_history, axis=1) / vmc_energy_history.shape[1]
    )
    vmc_sampling_time = np.asarray(vmc.time_sampling_history, dtype=float)
    vmc_compute_time = np.asarray(vmc.time_compute_history, dtype=float)

    if not (
        vmc_alpha.ndim == vmc_sampling_time.ndim == vmc_compute_time.ndim == 1
        and len(vmc_alpha) == len(vmc_sampling_time) == len(vmc_compute_time)
    ):
        raise ValueError(
            "VMC alpha, sampling-time, and computation-time histories must be "
            "one-dimensional arrays of equal length."
        )
    if not (
        np.all(np.isfinite(vmc_sampling_time))
        and np.all(np.isfinite(vmc_compute_time))
        and np.all(vmc_sampling_time >= 0.0)
        and np.all(vmc_compute_time >= 0.0)
    ):
        raise ValueError("VMC timing histories contain invalid values.")

    # Run-VMC.py -> VMC.Run_ParameterGrid -> VMC.RunIteration performs a new
    # Monte Carlo sample and then a timed energy computation at every alpha.
    vmc_total_time = np.add(vmc_sampling_time, vmc_compute_time)

    ermc_energy_history = np.asarray(ermcvmc["energy"], dtype=float)
    ermc_energy_mean = np.mean(ermc_energy_history, axis=1)
    ermc_energy_se = np.sqrt(
        np.var(ermc_energy_history, axis=1) / ermc_energy_history.shape[1]
    )
    ermc_gamma = np.asarray(ermcvmc["gamma"], dtype=float)
    ermc_alpha = 0.5 * np.exp(2.0 * ermc_gamma)
    ermc_compute_time = np.asarray(ermcvmc["time_compute_history"], dtype=float)

    if not (
        ermc_alpha.ndim == ermc_compute_time.ndim == 1
        and len(ermc_alpha) == len(ermc_compute_time)
    ):
        raise ValueError(
            "ERMC-VMC alpha and computation-time histories must be "
            "one-dimensional arrays of equal length."
        )
    if not (
        np.all(np.isfinite(ermc_compute_time))
        and np.all(ermc_compute_time >= 0.0)
    ):
        raise ValueError("ERMC-VMC computation-time history contains invalid values.")

    ermc_sample = ermcvmc.get("sample")
    if ermc_sample is None or not hasattr(ermc_sample, "time_"):
        raise ValueError(
            "ERMCVMC results do not include sample timing information under ['sample'].time_."
        )
    ermc_sampling_duration = float(ermc_sample.time_)
    if not np.isfinite(ermc_sampling_duration) or ermc_sampling_duration < 0.0:
        raise ValueError("ERMC-VMC sampling time is invalid.")

    # Run-ERMCVMC-Final.py performs this sampling once before its alpha loop.
    # Broadcasting it here gives the standalone end-to-end cost for each alpha:
    # one sampling run plus that alpha's timed model/Hamiltonian computation.
    ermc_sampling_time = np.full(
        ermc_compute_time.shape, ermc_sampling_duration, dtype=float
    )
    ermc_total_time = np.add(ermc_sampling_time, ermc_compute_time)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), constrained_layout=True)
    ax_energy, ax_time = axes

    ax_energy.errorbar(
        vmc_alpha,
        vmc_energy_mean,
        yerr=vmc_energy_se * 100.0,
        fmt="D",
        linestyle="--",
        solid_capstyle="projecting",
        capsize=2,
        label=r"$E_\mathrm{V}$",
    )
    ax_energy.errorbar(
        ermc_alpha,
        ermc_energy_mean,
        yerr=ermc_energy_se * 100.0,
        fmt="o",
        linestyle="--",
        solid_capstyle="projecting",
        capsize=2,
        label=r"$E_\mathrm{ER}$",
    )
    ax_energy.set_xlabel(r"$\alpha$")
    ax_energy.set_ylabel(r"Energy ($\hbar \omega_0$)")
    ax_energy.legend()
    _panel_label(ax_energy, "(a)", (-25, -10))

    ax_time.plot(
        vmc_alpha,
        vmc_total_time,
        linestyle="--",
        marker="D",
        label="VMC",
    )
    ax_time.plot(
        ermc_alpha,
        ermc_total_time,
        linestyle="--",
        marker="o",
        label="ERMC",
    )
    ax_time.set_xlabel(r"$\alpha$")
    ax_time.set_ylabel("Computation Time (s)")
    # ax_time.set_title("Sampling + computation")
    ax_time.legend()
    _panel_label(ax_time, "(b)", (-20, -10))

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sample_results = load_results("HarmonicOscillator", "Sample")
    xi_results = load_results("HarmonicOscillator", "Xi")
    no_batch_results = load_results(
        "HarmonicOscillator", "Sample", suffix="ERMCNoBatch"
    )

    harmonic_layer = load_results("HarmonicOscillator", "Layer")
    anharmonic_layer = load_results("Anharmonic", "Layer")
    gezerlis_layer = load_results("Gezerlis", "Layer")

    plot_energy_xi_sample(
        xi_results,
        sample_results,
        FIGURES_DIR / "Energy-Xi-Sample.pdf",
    )
    plot_epoch_speedup_time_sample(
        sample_results,
        no_batch_results,
        FIGURES_DIR / "Epoch-Speedup-Time-Sample.pdf",
    )
    plot_energy_layer_time(
        harmonic_layer,
        anharmonic_layer,
        gezerlis_layer,
        FIGURES_DIR / "Energy-Layer-Time.pdf",
    )
    plot_change_of_variables(
        FIGURES_DIR / "ChangeOfVariables.pdf",
    )

    print("Generated:")
    print(f"  {FIGURES_DIR / 'Energy-Xi-Sample.pdf'}")
    print(f"  {FIGURES_DIR / 'Epoch-Speedup-Time-Sample.pdf'}")
    print(f"  {FIGURES_DIR / 'Energy-Layer-Time.pdf'}")
    print(f"  {FIGURES_DIR / 'ChangeOfVariables.pdf'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing the dill result files (default: Results).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Output directory for PDFs (default: Figures).",
    )
    return parser.parse_args()


def main() -> None:
    global RESULTS_DIR, FIGURES_DIR
    args = parse_args()
    RESULTS_DIR = args.results_dir
    FIGURES_DIR = args.figures_dir
    generate_all_figures()


if __name__ == "__main__":
    main()
