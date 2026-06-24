import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]=".XX"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'



import numpy as np

import sys
import dill

from QuantumSystem import Hamiltonian, HamiltonianExamples
from ERMC import ERMC
from ERMCLayers import *




xi_distribution_ = sys.argv[1]
psi_ = sys.argv[2]
ermc_block_ = sys.argv[3]
ermc_block_repetition_ = int(sys.argv[4]) 
hamiltonian_ = sys.argv[5] 
n_sample = int(sys.argv[6])
n_part = int(sys.argv[7])
n_dim = int(sys.argv[8])
experiment = sys.argv[9]
is_batch = sys.argv[10].strip().lower() == "true"

hamiltonian_map = {
    "HarmonicOscillator" : HamiltonianExamples.bosonic_hamiltonian,
    "Gezerlis" : HamiltonianExamples.bosonic_hamiltonian,
    "DeformedGaussian" : HamiltonianExamples.deformed_gaussian_hamiltonian,
}

hamiltonian_args_map = {
    "HarmonicOscillator" : dict(m = 1.0, oms = np.array([1.] * n_dim), strength = 0.0),
    "Gezerlis" : dict(m = 1.0, oms = np.arange(1, n_dim + 1, dtype=float), strength = 3.0),
    "DeformedGaussian" : dict(A = 1.0, B = 1.5, C = 0.2, D = 1.17),
}

ermc_block_map = {
    "Standard" : standard_block,
    "PowerSeries" : power_series_block,
}

with open(f"Results/{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-Psi", "rb") as f:
    psi = dill.load(f)

with open(f"Results/{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-Sample", "rb") as f:
    sample = dill.load(f)

hamiltonian_args = hamiltonian_args_map[hamiltonian_]

hamiltonian_fn_ = hamiltonian_map[hamiltonian_]

hamiltonian = Hamiltonian(f"{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}", hamiltonian_fn_, hamiltonian_args, "ERMC")

ermc_block_func = ermc_block_map[ermc_block_]

model = create_model(n_sample, n_part, n_dim, ermc_block_func, ermc_block_repetition_)

ermc = ERMC(sample, psi, hamiltonian, model, f"{ermc_block_}-{ermc_block_repetition_}-{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-{experiment}")

ermc.Run(use_batch=is_batch)

with open(f"Results/{ermc_block_}-{ermc_block_repetition_}-{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-{experiment}-ERMC{'' if is_batch else 'NoBatch'}", "wb") as f:
    dill.dump(ermc, f)