import asyncio
import os
from itertools import product
import sys
from RunnerUtils import runner_main

import psutil
p = psutil.Process()


cores_ = int(sys.argv[1])
configs_ = [int(x) for x in sys.argv[2].split(",")]
use_gpu = sys.argv[3].strip().lower() == "true"
THREAD_LIMIT = cores_
p.cpu_affinity(list(range(cores_)))

if use_gpu is True:
    venv_path = '../ermc-py-venv-gpu'
else:
    venv_path = '../ermc-py-venv-cpu'
    

cartesian_product__ = []

for config_ in configs_:

    xi_distributions = []
    psis = []
    ermc_blocks = []
    ermc_block_repetitions = []
    hamiltonians = []
    n_samples = []
    n_parts = []
    n_dims = []
    experiments = []
    is_batches = []

    if config_ == 1:
        # Method, ERMC vs VMC, Sample
        experiments += ["Sample"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        hamiltonians += ["HarmonicOscillator"]

        ermc_blocks += ["Standard"]
        ermc_block_repetitions += ["5"]

        n_samples += ["10"]
        n_samples += ["100"]
        n_samples += ["1000"]
        n_samples += ["10000"]
        n_samples += ["100000"]
        n_samples += ["1000000"]
        n_samples += ["10000000"]

        n_parts += ["1"]
        n_dims += ["1"]

        is_batches += ["true"]

    elif config_ == 2:
        # Method, Xi Distribution
        experiments += ["Xi"]
        
        xi_distributions += ["Binomial"]
        xi_distributions += ["Gaussian"]
        xi_distributions += ["Exponential"]
        xi_distributions += ["LogNormal"]
        xi_distributions += ["Gamma"]
        xi_distributions += ["Uniform"]
        
        psis += ["Gaussian"]

        hamiltonians += ["HarmonicOscillator"]

        ermc_blocks += ["Standard"]
        ermc_block_repetitions += ["5"]

        n_samples += ["1000000"]
        n_parts += ["1"]
        n_dims += ["1"]

        is_batches += ["true"]

    elif config_ == 3:
        # Results, Ansatz, HarmonicOscillator
        experiments += ["Ansatz"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]

        hamiltonians += ["HarmonicOscillator"]

        ermc_blocks += ["Standard"]
        ermc_block_repetitions += ["5"]

        n_samples += ["1000000"]
        n_parts += ["2"]
        n_dims += ["3"]

        is_batches += ["true"]

    elif config_ == 4:
        # Results, Ansatz, Gezerlis
        experiments += ["Ansatz"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]
        psis += ["Gezerlis"]

        hamiltonians += ["Gezerlis"]

        ermc_blocks += ["Standard"]
        ermc_block_repetitions += ["5"]

        n_samples += ["1000000"]
        n_parts += ["4"]
        n_dims += ["3"]

        is_batches += ["true"]

    elif config_ == 5:
        # Results, Ansatz, Anharmonic
        experiments += ["Ansatz"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]

        hamiltonians += ["DeformedGaussian"]

        ermc_blocks += ["Standard"]
        ermc_block_repetitions += ["5"]

        n_samples += ["1000000"]
        n_parts += ["1"]
        n_dims += ["1"]

        is_batches += ["true"]

    elif config_ == 6:
        # Results, Layer, HarmonicOscillator
        experiments += ["Layer"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        hamiltonians += ["HarmonicOscillator"]

        ermc_blocks += ["Standard"]
        # ermc_blocks += ["PowerSeries"]
        
        ermc_block_repetitions += ["1"]
        ermc_block_repetitions += ["2"]
        ermc_block_repetitions += ["3"]
        ermc_block_repetitions += ["5"]
        ermc_block_repetitions += ["10"]

        n_samples += ["1000000"]
        n_parts += ["2"]
        n_dims += ["3"]

        is_batches += ["true"]

    elif config_ == 7:
        # Results, Layer, Gezerlis
        experiments += ["Layer"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        hamiltonians += ["Gezerlis"]

        ermc_blocks += ["Standard"]
        # ermc_blocks += ["PowerSeries"]
        
        ermc_block_repetitions += ["1"]
        ermc_block_repetitions += ["2"]
        ermc_block_repetitions += ["3"]
        ermc_block_repetitions += ["5"]
        ermc_block_repetitions += ["10"]

        n_samples += ["1000000"]
        n_parts += ["4"]
        n_dims += ["3"]

        is_batches += ["true"]

    elif config_ == 8:
        # Results, Layer, Anharmonic
        experiments += ["Layer"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        hamiltonians += ["DeformedGaussian"]

        ermc_blocks += ["Standard"]
        # ermc_blocks += ["PowerSeries"]
        
        ermc_block_repetitions += ["1"]
        ermc_block_repetitions += ["2"]
        ermc_block_repetitions += ["3"]
        ermc_block_repetitions += ["5"]
        ermc_block_repetitions += ["10"]

        n_samples += ["1000000"]
        n_parts += ["1"]
        n_dims += ["1"]

        is_batches += ["true"]

    elif config_ == 9:
        # NoBatch
        experiments += ["Sample"]

        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        hamiltonians += ["HarmonicOscillator"]

        ermc_blocks += ["Standard"]
        # ermc_blocks += ["PowerSeries"]
        
        ermc_block_repetitions += ["5"]

        n_samples += ["10"]
        n_samples += ["100"]
        n_samples += ["1000"]
        n_samples += ["10000"]
        n_samples += ["100000"]
        n_samples += ["1000000"]
        n_samples += ["10000000"]
        
        n_parts += ["1"]
        n_dims += ["1"]

        is_batches += ["false"]

    cartesian_product = list(product(xi_distributions, psis, ermc_blocks, ermc_block_repetitions, hamiltonians, n_samples, n_parts, n_dims, experiments, is_batches))

    cartesian_product__ += cartesian_product


asyncio.run(runner_main('RunERMC-Final.py', cartesian_product__, venv_path, cores_))
