"""Generate all ERMC/VMC figures after the simulation scripts finish.

This is a headless, script-friendly conversion of the original plotting
notebook. Results are read from ``Results/`` and PDFs are written to
``Figures/`` relative to this file.
"""

from __future__ import annotations

import os

# These must be set before importing libraries that may initialize JAX/XLA.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import dill
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import scienceplots  # noqa: F401  # registers the styles

    # ``no-latex`` avoids requiring a system LaTeX installation.
    plt.style.use(["science", "no-latex"])
except (ImportError, OSError):
    print(
        "Warning: scienceplots is unavailable; using Matplotlib defaults.",
        file=sys.stderr,
    )


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = PROJECT_DIR / "Results"
DEFAULT_FIGURES_DIR = PROJECT_DIR / "Figures"


@dataclass(frozen=True)
class ExperimentConfig:
    display_hamiltonian: str
    stored_hamiltonian: str
    experiment: str
    xi_distributions: tuple[str, ...]
    psis: tuple[str, ...]
    n_samples: tuple[str, ...]
    n_parts: tuple[str, ...]
    n_dims: tuple[str, ...]
    ermc_blocks: tuple[str, ...] = ("Standard",)
    ermc_block_repetitions: tuple[str, ...] = ("5",)

    def combinations(self) -> Iterable[tuple[str, ...]]:
        return product(
            self.xi_distributions,
            self.psis,
            self.ermc_blocks,
            self.ermc_block_repetitions,
            (self.stored_hamiltonian,),
            self.n_samples,
            self.n_parts,
            self.n_dims,
            (self.experiment,),
        )


CONFIGS: dict[tuple[str, str], ExperimentConfig] = {
    ("HarmonicOscillator", "Ansatz"): ExperimentConfig(
        "HarmonicOscillator",
        "HarmonicOscillator",
        "Ansatz",
        ("Binomial",),
        ("Gaussian", "SlaterType", "Jastrow"),
        ("1000000",),
        ("2",),
        ("3",),
    ),
    ("Gezerlis", "Ansatz"): ExperimentConfig(
        "Gezerlis",
        "Gezerlis",
        "Ansatz",
        ("Binomial",),
        ("Gaussian", "SlaterType", "Jastrow"),
        ("1000000",),
        ("4",),
        ("3",),
    ),
    ("Anharmonic", "Ansatz"): ExperimentConfig(
        "Anharmonic",
        "DeformedGaussian",
        "Ansatz",
        ("Binomial",),
        ("Gaussian", "SlaterType", "Jastrow"),
        ("1000000",),
        ("1",),
        ("1",),
    ),
    ("HarmonicOscillator", "Sample"): ExperimentConfig(
        "HarmonicOscillator",
        "HarmonicOscillator",
        "Sample",
        ("Binomial",),
        ("Gaussian",),
        ("10", "100", "1000", "10000", "100000", "1000000", "10000000"),
        ("1",),
        ("1",),
    ),
    ("HarmonicOscillator", "Xi"): ExperimentConfig(
        "HarmonicOscillator",
        "HarmonicOscillator",
        "Xi",
        ("Binomial", "Gaussian", "Exponential", "LogNormal", "Gamma", "Uniform"),
        ("Gaussian",),
        ("1000000",),
        ("1",),
        ("1",),
    ),
    ("HarmonicOscillator", "Layer"): ExperimentConfig(
        "HarmonicOscillator",
        "HarmonicOscillator",
        "Layer",
        ("Binomial",),
        ("Gaussian",),
        ("1000000",),
        ("2",),
        ("3",),
        ermc_block_repetitions=("1", "2", "3", "5", "10"),
    ),
    ("Gezerlis", "Layer"): ExperimentConfig(
        "Gezerlis",
        "Gezerlis",
        "Layer",
        ("Binomial",),
        ("Gaussian",),
        ("1000000",),
        ("4",),
        ("3",),
        ermc_block_repetitions=("1", "2", "3", "5", "10"),
    ),
    ("Anharmonic", "Layer"): ExperimentConfig(
        "Anharmonic",
        "DeformedGaussian",
        "Layer",
        ("Binomial",),
        ("Gaussian",),
        ("1000000",),
        ("1",),
        ("1",),
        ermc_block_repetitions=("1", "2", "3", "5", "10"),
    ),
}


def result_key(experiment: str, psi: str, n_sample: str, xi: str, block: str, repetition: str) -> str:
    if experiment == "Ansatz":
        return psi
    if experiment == "Sample":
        return n_sample
    if experiment == "Xi":
        return xi
    if experiment == "Layer":
        return f"{block}-{repetition}"
    raise ValueError(f"Unknown experiment: {experiment}")


def result_filename(args: tuple[str, ...], suffix: str) -> str:
    xi, psi, block, repetition, hamiltonian, n_sample, n_part, n_dim, experiment = args
    return (
        f"{block}-{repetition}-{hamiltonian}-{psi}-{xi}-{n_sample}-"
        f"{n_part}-{n_dim}-{experiment}-{suffix}"
    )


def load_results(
    hamiltonian: str,
    experiment: str,
    results_dir: Path,
    suffix: str = "ERMC",
) -> dict[str, Any]:
    config = CONFIGS[(hamiltonian, experiment)]
    loaded: dict[str, Any] = {}

    for args in config.combinations():
        xi, psi, block, repetition, _, n_sample, _, _, _ = args
        path = results_dir / result_filename(args, suffix)
        key = result_key(experiment, psi, n_sample, xi, block, repetition)

        try:
            with path.open("rb") as file:
                loaded[key] = dill.load(file)
            print(f"Loaded: {path.name}")
        except FileNotFoundError:
            print(f"Missing: {path.name}")
        except Exception as exc:  # unpickling/import failures should remain visible
            print(f"Could not load {path.name}: {exc}", file=sys.stderr)

    return loaded


def load_pickle(path: Path) -> Any | None:
    try:
        with path.open("rb") as file:
            return dill.load(file)
    except FileNotFoundError:
        print(f"Missing: {path.name}")
    except Exception as exc:
        print(f"Could not load {path.name}: {exc}", file=sys.stderr)
    return None


def save_figure(fig: plt.Figure, figures_dir: Path, filename: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    output = figures_dir / filename
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output.relative_to(PROJECT_DIR) if output.is_relative_to(PROJECT_DIR) else output}")


def standard_error(values: Any) -> float:
    array = np.asarray(values).reshape(-1)
    if array.size == 0:
        return float("nan")
    return float(np.sqrt(np.var(array) / array.size))


def preprocess_energy(results: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    labels: list[str] = []
    means: list[float] = []
    errors: list[float] = []

    for label, item in results.items():
        energy = np.asarray(item.ermc_result.energy).reshape(-1)
        labels.append(label)
        means.append(float(np.average(energy)))
        errors.append(standard_error(energy))

    return labels, np.asarray(means), np.asarray(errors)


def preprocess_time(
    results: dict[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels: list[str] = []
    batch: list[float] = []
    full: list[float] = []
    sampling: list[float] = []

    for label, ermc in results.items():
        labels.append(label)
        batch.append(float(np.sum(ermc.ermc_result.history_batch.history["epoch_time"])))
        full.append(float(np.sum(ermc.ermc_result.history_full.history["epoch_time"])))
        sampling.append(float(ermc.sample.time_))

    batch_array = np.asarray(batch)
    full_array = np.asarray(full)
    sampling_array = np.asarray(sampling)
    total = batch_array + full_array + sampling_array
    return labels, batch_array, full_array, sampling_array, total


def plot_energy(results: dict[str, Any], hamiltonian: str, experiment: str, figures_dir: Path) -> None:
    if not results:
        return

    labels, means, errors = preprocess_energy(results)
    positions = np.arange(len(labels))

    fig, ax = plt.subplots()
    ax.set_title(f"ERMC Energy {experiment}-{hamiltonian}")
    ax.set_xlabel(experiment)
    ax.set_ylabel(r"$E_{\mathrm{ERMC}}$")
    ax.errorbar(positions, means, errors, fmt="o", capsize=2)
    ax.set_xticks(positions, labels)
    save_figure(fig, figures_dir, f"Energy-{experiment}-{hamiltonian}.pdf")


def plot_pdf(
    results: dict[str, Any],
    hamiltonian: str,
    experiment: str,
    variable: str,
    figures_dir: Path,
) -> None:
    if not results:
        return

    fig, ax = plt.subplots()
    prime_name = f"{variable}_prime"

    for key, value in results.items():
        original = np.asarray(getattr(value.sample, variable)).reshape(-1)
        transformed = np.asarray(getattr(value.ermc_result, prime_name)).reshape(-1)

        for values, label in (
            (original, rf"${variable}$ PDF with {key} {experiment}"),
            (transformed, rf"${variable}'$ PDF with {key} {experiment}"),
        ):
            density, bin_edges = np.histogram(values, bins=50, density=True)
            centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            ax.plot(centers, density, label=label)

    ax.set_title(rf"ERMC Distribution of ${variable}$ and ${variable}'$ on {hamiltonian}")
    ax.set_xlabel(rf"${variable}$")
    ax.set_ylabel("PDF")
    ax.legend(loc="best", bbox_to_anchor=(1.02, 1.0))
    save_figure(fig, figures_dir, f"PDF-{variable.upper()}-{experiment}-{hamiltonian}.pdf")


def plot_time(results: dict[str, Any], hamiltonian: str, experiment: str, figures_dir: Path) -> None:
    if not results:
        return

    labels, batch, full, sampling, total = preprocess_time(results)
    series = (
        ("BatchTime", batch),
        ("FullTime", full),
        ("TrainingTime", batch + full),
        ("SamplingTime", sampling),
        ("TotalTime", total),
    )

    for name, values in series:
        fig, ax = plt.subplots()
        ax.set_title(f"ERMC {name} on {hamiltonian}")
        ax.set_xlabel(experiment)
        ax.set_ylabel("Time (s)")
        if np.all(values > 0):
            ax.set_yscale("log")
        ax.plot(labels, values, "-o")
        save_figure(fig, figures_dir, f"{name}-{experiment}-{hamiltonian}.pdf")


def plot_epoch_counts(results: dict[str, Any], figures_dir: Path) -> None:
    if not results:
        return

    labels = list(results)
    batch = [len(item.ermc_result.history_batch.history["epoch_time"]) for item in results.values()]
    full = [len(item.ermc_result.history_full.history["epoch_time"]) for item in results.values()]

    for name, values in (("Batch", batch), ("Full", full)):
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        ax.plot([int(label) for label in labels], values, "-o")
        ax.set_xlabel(r"$\iota_s$")
        ax.set_ylabel("Epoch Count")
        save_figure(fig, figures_dir, f"EpochCount-{name}-Sample-HarmonicOscillator.pdf")


def plot_change_of_variables(results_dir: Path, figures_dir: Path) -> Any | None:
    vmc_path = results_dir / "HarmonicOscillator-Gaussian-1000000-1-1-VMC"
    ermcvmc_path = results_dir / "HarmonicOscillator-Gaussian-Binomial-1000000-1-1-ERMCVMC"
    vmc = load_pickle(vmc_path)
    ermcvmc = load_pickle(ermcvmc_path)
    if vmc is None or ermcvmc is None:
        return vmc

    alpha = np.asarray([state.psi_args["alpha"] for state in vmc.psi_history])
    vmc_energy_history = np.asarray(vmc.energy_history)
    vmc_mean = np.average(vmc_energy_history, axis=1)
    vmc_error = np.sqrt(np.var(vmc_energy_history, axis=1) / vmc_energy_history.shape[1])

    ermc_energy_history = np.asarray(ermcvmc["energy"])
    ermc_mean = np.average(ermc_energy_history, axis=1)
    ermc_error = np.sqrt(np.var(ermc_energy_history, axis=1) / ermc_energy_history.shape[1])
    gamma = np.asarray(ermcvmc["gamma"])
    ermc_alpha = 0.5 * np.exp(gamma * 2.0)

    fig, ax = plt.subplots()
    # The factor of 100 is retained from the original notebook.
    ax.errorbar(alpha, vmc_mean, vmc_error * 100, fmt="-D", label=r"$E_\mathrm{V}$", capsize=2)
    ax.errorbar(
        ermc_alpha,
        ermc_mean,
        ermc_error * 100,
        fmt="-o",
        label=r"$E_\mathrm{ER}$",
        capsize=2,
    )
    ax.legend()
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("Energy")
    save_figure(fig, figures_dir, "ChangeOfVariables.pdf")
    return vmc


def total_ermc_time(ermc: Any) -> float:
    return float(
        np.sum(ermc.ermc_result.history_batch.history["epoch_time"])
        + np.sum(ermc.ermc_result.history_full.history["epoch_time"])
        + ermc.sample.time_
    )


def plot_epoch_speedup(vmc: Any, results_dir: Path, figures_dir: Path) -> None:
    if vmc is None:
        return

    batch_results = load_results("HarmonicOscillator", "Sample", results_dir, "ERMC")
    no_batch_results = load_results("HarmonicOscillator", "Sample", results_dir, "ERMCNoBatch")
    common = sorted(set(batch_results) & set(no_batch_results), key=int)
    if not common:
        print("Skipping Epoch-Speedup.pdf: no matching ERMC and ERMCNoBatch results.")
        return

    sample_counts = np.asarray([int(key) for key in common], dtype=float)
    ermc_times = np.asarray([total_ermc_time(batch_results[key]) for key in common])
    epoch_counts = np.asarray(
        [
            len(no_batch_results[key].ermc_result.history_full.history["epoch_time"])
            for key in common
        ],
        dtype=float,
    )

    vmc_compute = np.asarray(vmc.time_compute_history, dtype=float)
    vmc_sampling = np.asarray(vmc.time_sampling_history, dtype=float)
    vmc_time_per_million_per_epoch = float(np.average(vmc_compute) + np.average(vmc_sampling))
    vmc_extrapolated = (
        vmc_time_per_million_per_epoch * (sample_counts / 1_000_000.0) * epoch_counts
    )

    fig = plt.figure(figsize=(3, 3.5))
    top = fig.add_axes([0.00, 0.52, 1.00, 0.45])
    bottom = fig.add_axes([0.00, 0.00, 1.00, 0.45])
    fig.text(-0.20, 0.98, "(a)", fontweight="bold")
    fig.text(-0.20, 0.48, "(b)", fontweight="bold")

    top.set_ylabel("Speedup")
    top.set_yscale("log")
    top.set_xscale("log")
    top.plot(sample_counts, vmc_extrapolated / ermc_times, "-o")
    top.set_xticks([])

    bottom.set_xscale("log")
    bottom.plot(sample_counts, epoch_counts, "-o")
    bottom.set_ylabel("Epoch Count")
    bottom.set_xlabel(r"$\iota_s$")

    for axis in (top, bottom):
        axis.yaxis.set_label_coords(-0.15, 0.5)

    save_figure(fig, figures_dir, "Epoch-Speedup.pdf")


def plot_sample_time_summary(results: dict[str, Any], figures_dir: Path) -> None:
    if not results:
        return

    labels, batch, full, sampling, total = preprocess_time(results)
    samples = np.asarray([int(label) for label in labels])

    fig = plt.figure(figsize=(3, 5.25))
    axes = [
        fig.add_axes([0.00, 0.67, 1.00, 0.32]),
        fig.add_axes([0.00, 0.34, 1.00, 0.32]),
        fig.add_axes([0.00, 0.01, 1.00, 0.32]),
    ]
    for y, letter in ((0.98, "a"), (0.65, "b"), (0.32, "c")):
        fig.text(-0.19, y, f"({letter})", fontweight="bold")

    titles = ("Sampling Time", "Training Time", "Total Time")
    values = (sampling, batch + full, total)
    title_y = (0.94, 0.61, 0.28)

    for index, (axis, title, data, y) in enumerate(zip(axes, titles, values, title_y)):
        fig.text(0.20, y, title, fontweight="bold")
        axis.set_ylabel("Time (s)")
        axis.set_yscale("log")
        axis.set_xscale("log")
        axis.plot(samples, data, "-o")
        axis.yaxis.set_label_coords(-0.14, 0.5)
        if index < 2:
            axis.set_xticks([])

    axes[-1].set_xlabel(r"$\iota_s$")
    save_figure(fig, figures_dir, "Time-Sample.pdf")


def layer_values(results: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels, means, errors = preprocess_energy(results)
    layers = np.asarray([int(label.split("-")[1]) for label in labels])
    return layers, means, errors


def layer_training_values(results: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    labels, batch, full, _, _ = preprocess_time(results)
    layers = np.asarray([int(label.split("-")[1]) for label in labels])
    return layers, batch + full


def plot_layer_summaries(layer_results: dict[str, dict[str, Any]], figures_dir: Path) -> None:
    if not all(layer_results.values()):
        print("Skipping combined layer plots because at least one result group is empty.")
        return

    names = ("HarmonicOscillator", "Anharmonic", "Gezerlis")
    display_names = ("Harm. Osc.", "Anharmonic", "Gezerlis")

    fig = plt.figure(figsize=(3, 5.25))
    axes = [
        fig.add_axes([0.00, 0.67, 1.00, 0.32]),
        fig.add_axes([0.00, 0.34, 1.00, 0.32]),
        fig.add_axes([0.00, 0.01, 1.00, 0.32]),
    ]
    for y, letter in ((0.98, "a"), (0.65, "b"), (0.32, "c")):
        fig.text(-0.22, y, f"({letter})", fontweight="bold")

    for index, (axis, name, display) in enumerate(zip(axes, names, display_names)):
        layers, means, errors = layer_values(layer_results[name])
        axis.errorbar(layers, means, errors, fmt="-o", capsize=2)
        axis.set_ylabel(r"$E_\mathrm{ER}$")
        axis.yaxis.set_label_coords(-0.18, 0.5)
        fig.text(0.60, (0.94, 0.59, 0.24)[index], display, fontweight="bold")
        if index < 2:
            axis.set_xticks([])
    axes[-1].set_xlabel("Layer Count")
    save_figure(fig, figures_dir, "Energy-Layer.pdf")

    fig = plt.figure(figsize=(3, 5.25))
    axes = [
        fig.add_axes([0.00, 0.67, 1.00, 0.32]),
        fig.add_axes([0.00, 0.34, 1.00, 0.32]),
        fig.add_axes([0.00, 0.01, 1.00, 0.32]),
    ]
    for y, letter in ((0.98, "a"), (0.65, "b"), (0.32, "c")):
        fig.text(-0.17, y, f"({letter})", fontweight="bold")

    for index, (axis, name, display) in enumerate(zip(axes, names, display_names)):
        layers, training = layer_training_values(layer_results[name])
        axis.plot(layers, training, "-o")
        axis.set_ylabel("Time (s)")
        axis.yaxis.set_label_coords(-0.12, 0.5)
        fig.text(0.60, (0.79, 0.44, 0.09)[index], display, fontweight="bold")
    axes[-1].set_xlabel("Layer Count")
    save_figure(fig, figures_dir, "Layer-Time.pdf")


def plot_ansatz_summary(ansatz_results: dict[str, dict[str, Any]], figures_dir: Path) -> None:
    if not all(ansatz_results.values()):
        print("Skipping Energy-Ansatz.pdf because at least one result group is empty.")
        return

    names = ("HarmonicOscillator", "Anharmonic", "Gezerlis")
    display_names = ("Harm. Osc.", "Anharmonic", "Gezerlis")
    fig = plt.figure(figsize=(3, 5.25))
    axes = [
        fig.add_axes([0.00, 0.67, 1.00, 0.32]),
        fig.add_axes([0.00, 0.34, 1.00, 0.32]),
        fig.add_axes([0.00, 0.01, 1.00, 0.32]),
    ]

    for y, letter in ((0.98, "a"), (0.65, "b"), (0.32, "c")):
        fig.text(-0.19, y, f"({letter})", fontweight="bold")

    for index, (axis, name, display) in enumerate(zip(axes, names, display_names)):
        labels, means, errors = preprocess_energy(ansatz_results[name])
        positions = np.arange(len(labels))
        axis.errorbar(positions, means, errors, fmt="o", capsize=2)
        axis.set_ylabel(r"$E_\mathrm{ER}$")
        axis.yaxis.set_label_coords(-0.14, 0.5)
        axis.minorticks_off()
        fig.text(0.60, (0.94, 0.59, 0.24)[index], display, fontweight="bold")
        if index < 2:
            axis.set_xticks([])
        else:
            axis.set_xticks(positions, labels)

    axes[-1].set_xlabel("Ansatz")
    save_figure(fig, figures_dir, "Energy-Ansatz.pdf")


def plot_sample_energy_summary(results: dict[str, Any], figures_dir: Path) -> None:
    if not results:
        return
    labels, means, errors = preprocess_energy(results)
    samples = np.asarray([int(label) for label in labels])

    fig, ax = plt.subplots(figsize=(2.4, 1.5))
    ax.set_xlim((6, 30_000_000))
    ax.set_ylabel(r"$E_\mathrm{ER}$")
    ax.set_xlabel(r"$\iota_s$")
    ax.set_xscale("log")
    ax.errorbar(samples, means, errors, fmt="-o", capsize=2)
    save_figure(fig, figures_dir, "Energy-Sample.pdf")


def plot_xi_energy_summary(results: dict[str, Any], figures_dir: Path) -> None:
    if not results:
        return
    labels, means, errors = preprocess_energy(results)
    abbreviations = {
        "Binomial": "Bin.",
        "Gaussian": "Gauss.",
        "Exponential": "Exp.",
        "LogNormal": "LogN.",
        "Gamma": "Gam.",
        "Uniform": "Uni.",
    }
    labels = [abbreviations.get(label, label) for label in labels]
    positions = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(2.4, 1.5))
    ax.set_ylabel(r"$E_\mathrm{ER}$")
    ax.set_xlabel(r"$\chi$")
    ax.errorbar(positions, means, errors, fmt="o", capsize=2)
    ax.set_xticks(positions, labels)
    ax.minorticks_off()
    save_figure(fig, figures_dir, "Energy-Xi.pdf")


def run_all_plots(results_dir: Path, figures_dir: Path) -> None:
    results_dir = results_dir.resolve()
    figures_dir = figures_dir.resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    order = (
        ("HarmonicOscillator", "Ansatz"),
        ("Gezerlis", "Ansatz"),
        ("Anharmonic", "Ansatz"),
        ("HarmonicOscillator", "Sample"),
        ("HarmonicOscillator", "Xi"),
        ("HarmonicOscillator", "Layer"),
        ("Gezerlis", "Layer"),
        ("Anharmonic", "Layer"),
    )

    for hamiltonian, experiment in order:
        result_group = load_results(hamiltonian, experiment, results_dir)
        loaded[(hamiltonian, experiment)] = result_group
        plot_energy(result_group, hamiltonian, experiment, figures_dir)
        plot_pdf(result_group, hamiltonian, experiment, "q", figures_dir)
        plot_pdf(result_group, hamiltonian, experiment, "p", figures_dir)
        if experiment in {"Sample", "Xi", "Layer"}:
            plot_time(result_group, hamiltonian, experiment, figures_dir)

    sample_results = loaded[("HarmonicOscillator", "Sample")]
    plot_epoch_counts(sample_results, figures_dir)

    vmc = plot_change_of_variables(results_dir, figures_dir)
    plot_epoch_speedup(vmc, results_dir, figures_dir)
    plot_sample_time_summary(sample_results, figures_dir)

    layer_results = {
        name: loaded[(name, "Layer")]
        for name in ("HarmonicOscillator", "Anharmonic", "Gezerlis")
    }
    plot_layer_summaries(layer_results, figures_dir)

    ansatz_results = {
        name: loaded[(name, "Ansatz")]
        for name in ("HarmonicOscillator", "Anharmonic", "Gezerlis")
    }
    plot_ansatz_summary(ansatz_results, figures_dir)
    plot_sample_energy_summary(sample_results, figures_dir)
    plot_xi_energy_summary(loaded[("HarmonicOscillator", "Xi")], figures_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing dill result files (default: Results next to this script).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for PDF figures (default: Figures next to this script).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {args.results_dir.resolve()}")
    run_all_plots(args.results_dir, args.figures_dir)
    print("\nPlot generation completed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPlot generation cancelled.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nPlot generation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
