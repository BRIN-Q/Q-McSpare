import numpy as np
import tensorflow as tf

from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()

from copy import deepcopy
import time
import uuid

from MonteCarlo import MonteCarloVMC
from QuantumSystem import Psi, HamiltonianVMC, HamiltonianExamplesVMC



class VMCResult:
    def __init__(self, 
                 vmc_uuid: bytes,
                 q_history: np.ndarray,
                 energy_history: np.ndarray,
                 time_sampling_history: np.ndarray,
                 time_compute_history: np.ndarray,
                 psi_history: list[Psi]
                 ):
        
        self.vmc_uuid = vmc_uuid
        self.q_history = q_history
        self.energy_history = energy_history
        self.time_sampling_history = time_sampling_history
        self.time_compute_history = time_compute_history
        self.psi_history = psi_history
        

class VMC:
    """
    The wrapper class for the VMC algorithm.
    """

    def __init__(self, 
                 hamiltonian: HamiltonianVMC,
                 psi: Psi,
                 n_sample: int,
                 n_part: int,
                 n_dim: int,
                 description: str = "",
                 uuid_ = None
                 ):
        
        """
        Initializes the VMC instance.
        
        Args:
            hamiltonian (HamiltonianVMC): A Hamiltonian (or observable) of interest, which we are trying to find the ground state energy of.
            psi (Psi): A wavefunction used as the initial ansatz for ERMC. Must be the same wavefunction used to perform sampling.
            n_sample (int): NSample, the number of samples.
            n_part (int): NPart, the number of particless.
            n_dim (int): NDim, the number of dimensions.
            description (str): A string description of the algorithm. One such example: '{hamiltonian_}-{psi_}-{n_sample}-{n_part}-{n_dim}-VMC'
        """

        self.hamiltonian = hamiltonian
        self.psi = psi
        self.n_sample = n_sample
        self.n_part = n_part
        self.n_dim = n_dim
        self.description = description

        self.q_history = []
        self.energy_history = []
        self.time_sampling_history = []
        self.time_compute_history = []
        self.psi_history = []

        self.uuid = uuid.uuid4().bytes

    def RunIteration(self, psi):
        """
        A single iteration of the VMC algorithm. Saves the result as attributes.

        Args:
            psi (Psi): A wavefunction with a set argument.
        """

        q, time_sampling = MonteCarloVMC().sampling(psi, self.n_sample, self.n_part, self.n_dim)

        time_ = time.time()
        E_l = np.real(HamiltonianExamplesVMC.kinetic_energy(q, psi.psi_function) + self.hamiltonian.hamiltonian_function(q))
        time_compute = time.time() - time_

        self.q_history += [q]
        self.energy_history += [E_l]
        self.time_sampling_history += [time_sampling]
        self.time_compute_history += [time_compute]
        self.psi_history += [psi]
    
    def Run_ParameterGrid(self, parameter_grid):
        """
        Executes the VMC algorithm for all the wavefunction parameter combinations in parameter_grid. Saves the result as attributes.

        Args:
            parameter_grid (list[dict]): A list of dictionaries, where each dictionary is the **kwargs argument of the wavefunction.
        """
        iterator = 1
        for parameters in parameter_grid:
            print(f"VMC Iteration : {iterator} out of {len(parameter_grid)}")
            print(f"Parameters : {parameters}")
            iterator += 1
            
            psi_args = parameters

            psi = Psi(self.psi.name, self.psi.psi_function_input, psi_args, None)

            self.RunIteration(psi)
