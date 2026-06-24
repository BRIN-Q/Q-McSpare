import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]=".XX"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'



import numpy as np

import sys
import dill
import time

from MonteCarlo import MonteCarlo, XiDistribution
from QuantumSystem import Hamiltonian, HamiltonianExamples, Psi, PsiExamples
from ERMC import ERMC
from ERMCLayers import *



xi_distribution_ = "Binomial"
psi_ = "Gaussian"
hamiltonian_ = "HarmonicOscillator"
n_sample = 1000000
n_part = 1
n_dim = 1

psi = Psi(f"{psi_}-{n_sample}-{n_part}-{n_dim}", PsiExamples.Gaussian, dict(alpha = 0.5, oms = np.array([1.] * n_dim)), XiDistribution.Binomial)

hamiltonian_args = dict(m = 1.0, oms = np.array([1.] * n_dim), strength = 0.0)

hamiltonian_fn_ = HamiltonianExamples.bosonic_hamiltonian

hamiltonian = Hamiltonian(f"{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}", hamiltonian_fn_, hamiltonian_args, "ERMC")

results = {
    "gamma": [],
    "energy": [],
    "time_compute_history": [],
    "sample": None
}

alphas = np.linspace(0.5, 3.0, 26)

print("Sampling")
sample = MonteCarlo().sampling(psi, n_sample, n_part, n_dim)
print("Sampling Done!")

results["sample"] = sample

q = sample.q
p = sample.p
s = sample.s

data = np.array(np.stack((q, p), axis=-1))
y = np.array([0.0] * q.shape[0])

gammas = np.log(2.0 * alphas) / 2.0

iterator = 1
for gamma in gammas:
    print(f"Iteration : {iterator} out of {gammas.shape[0]}")
    
    time_ = time.time()
    model = create_model_ermc_vmc(n_sample, n_part, n_dim, gamma)
    pred = model.predict(data, batch_size=data.shape[0])
    E_l = hamiltonian.hamiltonian_function(y, tf.cast(pred, tf.float64))
    time_compute = time.time() - time_
    
    results["gamma"] += [gamma]
    results["energy"] += [E_l]
    results["time_compute_history"] += [time_compute]

    iterator += 1
    
with open(f"Results/{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-ERMCVMC", "wb") as f:
    dill.dump(results, f)