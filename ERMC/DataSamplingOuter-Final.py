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
    n_samples = []
    n_parts = []
    n_dims = []

    if config_ == 1:
        # Method, ERMC vs VMC, Sample
        xi_distributions += ["Binomial"]
        
        psis += ["Gaussian"]

        n_samples += ["10"]
        n_samples += ["100"]
        n_samples += ["1000"]
        n_samples += ["10000"]
        n_samples += ["100000"]
        n_samples += ["1000000"]
        n_samples += ["10000000"]

        n_parts += ["1"]
        n_dims += ["1"]

    elif config_ == 2:
        # Method, Xi Distribution
        # xi_distributions += ["Binomial"]
        xi_distributions += ["Gaussian"]
        xi_distributions += ["Exponential"]
        xi_distributions += ["LogNormal"]
        xi_distributions += ["Gamma"]
        xi_distributions += ["Uniform"]
        
        psis += ["Gaussian"]

        n_samples += ["1000000"]
        n_parts += ["1"]
        n_dims += ["1"]

    elif config_ == 3:
        # Results, Psi, HarmonicOscillator
        xi_distributions += ["Binomial"]

        psis += ["Gaussian"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]
        
        n_samples += ["1000000"]
        n_parts += ["2"]
        n_dims += ["3"]

    elif config_ == 4:
        # Results, Psi, Anharmonic
        xi_distributions += ["Binomial"]

        # psis += ["Gaussian"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]
        
        n_samples += ["1000000"]
        n_parts += ["1"]
        n_dims += ["1"]

    elif config_ == 5:
        # Results, Psi, Gezerlis
        xi_distributions += ["Binomial"]

        psis += ["Gaussian"]
        psis += ["Gezerlis"]
        psis += ["SlaterType"]
        psis += ["Jastrow"]
        
        n_samples += ["1000000"]
        n_parts += ["4"]
        n_dims += ["3"]


    cartesian_product = list(product(xi_distributions, psis, n_samples, n_parts, n_dims))

    cartesian_product__ += cartesian_product


asyncio.run(runner_main('DataSampling-Final.py', cartesian_product__, venv_path, cores_))

