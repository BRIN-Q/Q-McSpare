import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]=".XX"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'



import numpy as np

import sys
import dill
from itertools import product

from QuantumSystem import HamiltonianVMC, HamiltonianExamplesVMC, Psi, PsiExamples
from VMC import VMC

# psi_ = sys.argv[1]
# hamiltonian_ = sys.argv[2] 
# n_sample = int(sys.argv[3])
# n_part = int(sys.argv[4])
# n_dim = int(sys.argv[5])

psi_ = "Gaussian"
hamiltonian_ = "HarmonicOscillator" 
n_sample = 1000000
n_part = 1
n_dim = 1

psi = Psi(f"{psi_}-{n_sample}-{n_part}-{n_dim}", PsiExamples.Gaussian, dict(alpha = 0.3, oms = np.array([1.] * n_dim)), None)

hamiltonian = HamiltonianVMC(f"{hamiltonian_}-{psi_}-{n_sample}-{n_part}-{n_dim}", HamiltonianExamplesVMC.bosonic_hamiltonian, dict(m = 1.0, oms = np.array([1.] * n_dim), strength = 0.0))

alphas = np.linspace(0.5, 3.0, 26).tolist()
oms = [np.array([1.] * n_dim)]
cartesian_product = list(product(alphas, oms))

parameter_grid = []
for args in cartesian_product:
    alpha = args[0]
    oms = args[1]

    parameter_grid += [dict(alpha = alpha, oms = oms)]

vmc = VMC(hamiltonian, psi, n_sample, n_part, n_dim, f"{hamiltonian_}-{psi_}-{n_sample}-{n_part}-{n_dim}-VMC")

vmc.Run_ParameterGrid(parameter_grid)

with open(f"Results/{hamiltonian_}-{psi_}-{n_sample}-{n_part}-{n_dim}-VMC", "wb") as f:
    dill.dump(vmc, f)