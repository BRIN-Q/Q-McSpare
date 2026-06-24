import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]=".XX"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"]="platform"

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'


import numpy as np
import math

import sys
import dill

from MonteCarlo import MonteCarlo, XiDistribution
from QuantumSystem import Psi, PsiExamples


xi_distribution_ = sys.argv[1]
psi_ = sys.argv[2]
n_sample = int(sys.argv[3])
n_part = int(sys.argv[4])
n_dim = int(sys.argv[5])

xi_distribution_map = {
    "Binomial" : XiDistribution.Binomial,
    "Gaussian" : XiDistribution.Gaussian,
    "LogNormal" : XiDistribution.LogNormal,
    "Exponential" : XiDistribution.Exponential,
    "Gamma" : XiDistribution.Gamma,
    "Uniform" : XiDistribution.Uniform,
}

psi_map = {
    "Jastrow" : PsiExamples.Jastrow,
    "Gaussian" : PsiExamples.Gaussian,
    "BosonicHalf" : PsiExamples.Bosonic,
    "Bosonic1stExcited" : PsiExamples.Bosonic,
    "Gezerlis" : PsiExamples.Bosonic,
    "Lorentzian" : PsiExamples.Lorentzian,
    "SlaterType" : PsiExamples.SlaterType,
}

psi_args_map = {
    "Jastrow" : dict(F = 3.0, alpha = 0.3),
    "Gaussian" : dict(alpha = 0.3, oms = np.array([1.] * n_dim)),
    "BosonicHalf" : dict(alpha = 0.3, oms = np.array([1.] * n_dim), deltaq = 0.5, aa = 1.0 / math.sqrt(2.0)),
    "Bosonic1stExcited" : dict(alpha = 0.3, oms = np.array([1.] * n_dim), deltaq = 0.5, aa = 0.0),
    "Gezerlis" : dict(alpha = 0.6, oms = np.array([1., 2., 3.]), deltaq = 0.0, aa = 1.0),
    "Lorentzian" : dict(gamma = 2.0, r = [0.0] * n_dim),
    "SlaterType" : dict(N_ = 2.0, n = 1.0, xi = 3.0, r = [0.0]),
}

xi_distribution = xi_distribution_map[xi_distribution_]

psi = Psi(f"{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}", psi_map[psi_], psi_args_map[psi_], xi_distribution)
sample = MonteCarlo().sampling(psi, n_sample, n_part, n_dim)

with open(f"Results/{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-Psi", "wb") as f:
    dill.dump(psi, f)
with open(f"Results/{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-Sample", "wb") as f:
    dill.dump(sample, f)