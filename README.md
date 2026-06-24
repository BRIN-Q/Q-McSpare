# Q-McSpare

Source code for the paper currently titled **“Efficient simulation of continuous-variable quantum circuits in classical computers with epistemically-restricted phase-space formulation.”**

Q-McSpare implements an epistemically restricted Monte Carlo (ERMC) workflow for continuous-variable quantum systems. The repository contains scripts to generate phase-space samples, run ERMC experiments, compare ERMC with variational Monte Carlo (VMC), and reproduce the figures used in the paper.

> **Research status:** The paper title and repository interface may change while the manuscript is in preparation.

> **Reproduction warning:** The full `RunAll.py` workflow has not yet been tested end to end. CPU execution may be relatively stable, but it has not been fully verified. GPU execution is currently untested and may fail or require additional fixes. For now, it is best to use the CPU execution. The end to end testing is currently underway and the repository will be updated as soon as possible.

## Reproducing the paper results

The complete workflow is controlled by `ERMC/RunAll.py`. It runs the following stages in order:

1. Generate the samples required by the experiments.
2. Run the ERMC experiment presets.
3. Run the ERMC–VMC change-of-variables comparison.
4. Run the VMC parameter sweep.
5. Generate the paper figures.

The generated data are written to `ERMC/Results/`, and the figures are written as PDF files to `ERMC/Figures/`.

## Requirements

The automated build script currently targets:

- Linux
- Bash
- **Python 3.11.2**
- `venv` support for Python 3.11
- Sufficient disk space and memory for experiments containing up to `10,000,000` samples
- An NVIDIA/CUDA-compatible system for the optional GPU dependency environment

Although the project targets Python 3.11, `BUILD_LINUX.sh` currently checks for the exact version `3.11.2` and exits when another patch release is detected.

## Installation

Clone the repository and enter its root directory:

```bash
git clone <repository-url>
cd ERMC-Py
```

Make the build script executable and run it:

```bash
chmod +x BUILD_LINUX.sh
./BUILD_LINUX.sh
```

The script creates two virtual environments in the repository root:

- `ermc-py-venv-cpu/` from `requirements-cpu.txt`
- `ermc-py-venv-gpu/` from `requirements-gpu.txt`

It also creates the output directories `ERMC/Results/` and `ERMC/Figures/`.

## Quick start

`RunAll.py` must be launched from the `ERMC/` directory because the runner scripts use paths relative to that directory.

### CPU execution

From the repository root:

```bash
source ermc-py-venv-cpu/bin/activate
cd ERMC
python RunAll.py 4 false
```

This example restricts the workflow to four CPU cores and uses the CPU environment.

### GPU environment

```bash
source ermc-py-venv-gpu/bin/activate
cd ERMC
python RunAll.py 4 true
```

The arguments accepted by `RunAll.py` are:

```text
python RunAll.py [cores] [use_gpu]
```

| Argument | Default | Description |
|---|---:|---|
| `cores` | `2` | Positive integer specifying the number of CPU cores made available to the workflow. |
| `use_gpu` | `false` | Either `true` or `false`. Selects the GPU or CPU virtual environment for child scripts. |

Additional examples:

```bash
# Defaults: 2 cores, CPU environment
python RunAll.py

# 8 cores, CPU environment
python RunAll.py 8 false

# 8 cores, GPU environment
python RunAll.py 8 true
```

The requested number of cores cannot exceed the CPU set available to the current process.

> **Current GPU limitation:** `DataSampling-Final.py`, `RunERMC-Final.py`, `RunERMCVMC-Final.py`, and `RunVMC-Final.py` currently set `CUDA_VISIBLE_DEVICES=-1` before importing the numerical libraries. Consequently, `use_gpu=true` selects the GPU dependency environment, but the computation still hides available GPUs. To enable GPU discovery, remove or change those assignments before running the workflow, then verify GPU visibility in the installed TensorFlow environment.

## Running selected experiments

The scripts whose names contain `Outer` create combinations of predefined arguments and invoke their corresponding worker scripts repeatedly. Run these commands from `ERMC/`.

### Generate selected sample sets

```bash
../ermc-py-venv-cpu/bin/python DataSamplingOuter-Final.py \
    <cores> <comma-separated-configs> <use_gpu>
```

Example:

```bash
../ermc-py-venv-cpu/bin/python DataSamplingOuter-Final.py 4 1,2 false
```

Available data-sampling presets are:

| Config | Purpose | Generated combinations |
|---:|---|---|
| `1` | Sample-count study | Binomial ξ, Gaussian ansatz, `10` through `10,000,000` samples, 1 particle, 1 dimension |
| `2` | ξ-distribution study | Gaussian, Exponential, LogNormal, Gamma, and Uniform ξ; Gaussian ansatz; `1,000,000` samples; 1 particle; 1 dimension |
| `3` | Harmonic-oscillator ansatz inputs | Gaussian, SlaterType, and Jastrow ansätze; Binomial ξ; `1,000,000` samples; 2 particles; 3 dimensions |
| `4` | Anharmonic ansatz inputs | SlaterType and Jastrow ansätze; Binomial ξ; `1,000,000` samples; 1 particle; 1 dimension |
| `5` | Gezerlis ansatz inputs | Gaussian, Gezerlis, SlaterType, and Jastrow ansätze; Binomial ξ; `1,000,000` samples; 4 particles; 3 dimensions |

Some inputs are shared between presets. For example, the Gaussian/Binomial input needed by later configurations is already produced by config `1`.

### Run selected ERMC presets

```bash
../ermc-py-venv-cpu/bin/python RunERMCOuter-Final.py \
    <cores> <comma-separated-configs> <use_gpu>
```

Example:

```bash
../ermc-py-venv-cpu/bin/python RunERMCOuter-Final.py 4 3,6 false
```

The matching data-sampling presets must be completed first because every ERMC worker loads its `Psi` and `Sample` objects from `Results/`.

| Config | Experiment |
|---:|---|
| `1` | Harmonic oscillator: sample-count study (`10` to `10,000,000`) |
| `2` | Harmonic oscillator: ξ-distribution study |
| `3` | Harmonic oscillator: ansatz study |
| `4` | Gezerlis Hamiltonian: ansatz study |
| `5` | Deformed-Gaussian/anharmonic Hamiltonian: ansatz study |
| `6` | Harmonic oscillator: ERMC layer repetitions `1, 2, 3, 5, 10` |
| `7` | Gezerlis Hamiltonian: ERMC layer repetitions `1, 2, 3, 5, 10` |
| `8` | Deformed-Gaussian/anharmonic Hamiltonian: ERMC layer repetitions `1, 2, 3, 5, 10` |
| `9` | Harmonic oscillator: non-batched ERMC run with 3 layer repetitions |

`RunAll.py` requests configs `1–5` for sampling and configs `1–9` for ERMC. Sampling workers may run concurrently up to the requested core count. ERMC workers are deliberately run one at a time by the master script.

## Running individual worker scripts

Direct worker execution is useful for custom experiments, debugging, or extending the paper presets. These scripts use positional arguments and do not currently provide `--help` output.

### `DataSampling-Final.py`

```text
python DataSampling-Final.py \
    <xi_distribution> <psi> <n_sample> <n_part> <n_dim>
```

Example:

```bash
../ermc-py-venv-cpu/bin/python DataSampling-Final.py \
    Binomial Gaussian 1000000 1 1
```

Implemented ξ distributions:

```text
Binomial, Gaussian, LogNormal, Exponential, Gamma, Uniform
```

Implemented wave-function/ansatz names:

```text
Gaussian, SlaterType, Jastrow, Gezerlis,
BosonicHalf, Bosonic1stExcited, Lorentzian
```

The predefined outer-script configurations are the recommended combinations because some ansätze assume particular particle counts or dimensions.

### `RunERMC-Final.py`

```text
python RunERMC-Final.py \
    <xi_distribution> <psi> <ermc_block> <block_repetitions> \
    <hamiltonian> <n_sample> <n_part> <n_dim> <experiment> <is_batch>
```

Example:

```bash
../ermc-py-venv-cpu/bin/python RunERMC-Final.py \
    Binomial Gaussian Standard 5 HarmonicOscillator \
    1000000 1 1 Sample true
```

Accepted named options include:

| Parameter | Values used by the code |
|---|---|
| `ermc_block` | `Standard`, `PowerSeries` |
| `hamiltonian` | `HarmonicOscillator`, `Gezerlis`, `DeformedGaussian` |
| `experiment` | The plotting workflow uses `Sample`, `Xi`, `Ansatz`, and `Layer` |
| `is_batch` | `true` or `false` |

The requested sample and wave-function files must already exist in `Results/` with the same ξ distribution, ansatz, sample count, particle count, and dimension.

### Fixed comparison scripts

The following scripts currently use parameters defined directly in their source files rather than command-line arguments:

```bash
../ermc-py-venv-cpu/bin/python RunERMCVMC-Final.py
../ermc-py-venv-cpu/bin/python RunVMC-Final.py
```

Both use a one-particle, one-dimensional Gaussian harmonic-oscillator setup with `1,000,000` samples and sweep 26 parameter values between `0.5` and `3.0`.

## Generating figures

After the required result files have been generated, run:

```bash
../ermc-py-venv-cpu/bin/python Plot.py
```

By default, `Plot.py` reads from `ERMC/Results/` and writes PDF figures to `ERMC/Figures/`. Custom directories can be supplied:

```bash
../ermc-py-venv-cpu/bin/python Plot.py \
    --results-dir /path/to/results \
    --figures-dir /path/to/figures
```

The plotting script uses a headless Matplotlib backend and does not require a graphical display. Missing result files are reported while available result groups continue to be loaded, although summary plots may still require complete groups.

## Output files

The result files are Python objects serialized with `dill` and intentionally have no filename extension.

Typical filenames include:

```text
Results/Gaussian-Binomial-1000000-1-1-Psi
Results/Gaussian-Binomial-1000000-1-1-Sample
Results/Standard-5-HarmonicOscillator-Gaussian-Binomial-1000000-1-1-Sample-ERMC
Results/HarmonicOscillator-Gaussian-Binomial-1000000-1-1-ERMCVMC
Results/HarmonicOscillator-Gaussian-1000000-1-1-VMC
```

Because `dill` stores Python objects whose classes are defined in this repository, load the files with a compatible checkout and software environment.

## Repository structure

```text
ERMC-Py/
├── BUILD_LINUX.sh              # Creates CPU/GPU environments and output folders
├── requirements-cpu.txt        # Pinned CPU environment
├── requirements-gpu.txt        # Pinned GPU/CUDA environment
├── ERMC/
│   ├── RunAll.py               # Complete paper-reproduction pipeline
│   ├── DataSamplingOuter-Final.py
│   ├── DataSampling-Final.py   # Generates Psi and phase-space Sample objects
│   ├── RunERMCOuter-Final.py
│   ├── RunERMC-Final.py        # Runs one ERMC configuration
│   ├── RunERMCVMC-Final.py     # ERMC change-of-variables comparison
│   ├── RunVMC-Final.py         # VMC parameter sweep
│   ├── Plot.py                 # Produces the PDF figures
│   ├── ERMC.py                 # ERMC training and result classes
│   ├── ERMCLayers.py           # ERMC model/layer construction
│   ├── MonteCarlo.py           # Sampling and ξ distributions
│   ├── QuantumSystem.py        # Wave functions and Hamiltonians
│   ├── VMC.py                  # VMC implementation
│   ├── RunnerUtils.py          # Concurrent subprocess runner
│   ├── Utils.py                # Numerical helper functions
│   ├── Results/                # Generated serialized data; ignored by Git
│   └── Figures/                # Generated PDF figures; ignored by Git
└── LICENSE                     # MIT License
```

## Troubleshooting

### `Error: Python 3.11.2 is required`

`BUILD_LINUX.sh` checks the full version string. Install Python 3.11.2 or adjust `REQUIRED_PYTHON_VERSION` in the script if a different Python 3.11 patch release is known to work for your environment.

### `Script not found` or `Results/...` not found

Run the pipeline scripts from the `ERMC/` directory. The current runners and result writers use relative paths.

### Virtual-environment Python was not found

Run `BUILD_LINUX.sh` from the repository root and do not rename the generated `ermc-py-venv-cpu/` or `ermc-py-venv-gpu/` directories unless the paths in the runner scripts are updated as well.

### Requested cores are unavailable

Choose a smaller `cores` value. The master process restricts its CPU affinity and rejects requests larger than the CPU set available to it.

### A custom ERMC run cannot find its input files

Run `DataSampling-Final.py` first with exactly the same values of `xi_distribution`, `psi`, `n_sample`, `n_part`, and `n_dim`.

### Interrupted or failed runs

Existing output files are overwritten when an identical configuration is run again. The workflow does not currently implement checkpoint/resume logic at the pipeline level, so rerun the failed stage or its corresponding outer-script configuration.

## Citation

Citation information will be added when the associated paper is publicly available. Until then, please refer to this repository and the provisional paper title given above.

## License

This project is released under the [MIT License](LICENSE).
