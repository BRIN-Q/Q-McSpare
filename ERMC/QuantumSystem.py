import tensorflow as tf
import numpy as np
import math

import uuid


def generate_psi_function(func, args):
    return lambda q : func(q, **args)

def generate_hamiltonian_function(func, args):
    def generate_hamiltonian_function_inner(y_true, y_pred):
        q = y_pred[..., 0]  # Positions
        p = y_pred[..., 1]  # Momenta
        return func(q, p, **args)
    return generate_hamiltonian_function_inner


def generate_hamiltonian_function_vmc(func, args):
    return lambda q : func(q, **args)


class Psi:
    """
    The wrapper class for the wavefunction.
    """
    def __init__(self, name: str, psi_function: callable, psi_args: dict, xi_distribution: callable):
        """
        Initializes the Psi instance.
        
        Args:
            name (str): The name of the wavefunction.
            psi_function (callable): The wavefunction. Arguments must be (q, **kwargs). q must be of shape (NPart, NDim).
            psi_args (dict): A dictionary containing all the **kwargs arguments of the wavefunction.
            xi_distribution (callable): A probability density function of Xi. Must fulfill mean = 0 and variance = hbar^2.
        """
        self.name = name
        self.psi_function = generate_psi_function(psi_function, psi_args)
        self.psi_function_input = psi_function
        self.psi_args = psi_args
        self.xi_distribution = xi_distribution
        self.uuid = uuid.uuid4().bytes

class Hamiltonian:
    """
    The wrapper class for the Hamiltonian or observable.
    """
    def __init__(self, name: str, hamiltonian_function: callable, hamiltonian_args: dict, mode: str = "ERMC"):
        """
        Initializes the Hamiltonian instance.
        
        Args:
            name (str): The name of the Hamiltonian.
            hamiltonian_function (callable): The Hamiltonian function. Arguments must be (q_ensemble, p_ensemble, **kwargs). q_ensemble and p_ensemble must be of shape (NSample, NPart, NDim).
            hamiltonian_args (dict): A dictionary containing all the **kwargs arguments of the Hamiltonian.
            mode (str): A mode indicating whether this Hamiltonian instance is going to be used for ERMC or VMC. Defaults to 'ERMC'.
        """
        self.name = name
        self.hamiltonian_function_input = hamiltonian_function
        self.hamiltonian_args = hamiltonian_args
        self.mode =  mode

        if self.mode == "ERMC":
            self.hamiltonian_function = generate_hamiltonian_function(hamiltonian_function, hamiltonian_args)
        elif self.mode == "VMC":
            self.hamiltonian_function = generate_hamiltonian_function_vmc(hamiltonian_function, hamiltonian_args)
        else:
            raise Exception(f"Hamiltonian mode is: '{self.mode}'")
        
        self.uuid = uuid.uuid4().bytes

class HamiltonianVMC:
    def __init__(self, name: str, hamiltonian_function: callable, hamiltonian_args: dict):
        self.name = name
        self.hamiltonian_function = generate_hamiltonian_function_vmc(hamiltonian_function, hamiltonian_args)
        self.hamiltonian_function_input = hamiltonian_function
        self.hamiltonian_args = hamiltonian_args
        self.uuid = uuid.uuid4().bytes


#input is a single sample, shape (npart, ndim)
class PsiExamples():
    """
    A class consisting of template wavefunctions. Fulfills the condition that arguments are (q, **kwargs). q must be of shape (NPart, NDim).
    """

    def Jastrow(rs, F, alpha):
        r = np.sum(np.pow(rs,2.0))
        u = F / (2 * (1 + r / F))
        return (np.exp(-u) * np.exp(-alpha * r)).astype(complex)
    
    def Gaussian(rs, alpha, oms):
        rexp = np.sum(oms*np.pow(rs,2.0))
        return (np.exp(-0.5 * alpha * rexp)).astype(complex)
    
    def Bosonic(rs, alpha, oms, deltaq, aa):
        bb= np.sqrt(1.0-np.pow(np.abs(aa), 2.0))
        rt = rs-deltaq
        rexp = np.sum(oms*np.pow(rt,2.0))
        return (aa*(1/(math.pi)**0.25)*np.exp(-0.5*alpha*rexp)+
                bb*(np.prod(np.sqrt(2.0)*rt/(math.pi)**0.25)*np.exp(-0.5*alpha*rexp))).astype(complex)

    def SlaterType(q, N_, n, xi, r):
        rdist = np.sum((q - r) ** 2.0)
        return (N_ * (rdist ** (n - 1.0)) * (math.e ** (-xi * rdist))).astype(complex)
    
    def Lorentzian(q, r, gamma):
        rdist = np.sum((q - r) ** 2.0)
        return (gamma / (0.5 * math.pi * (rdist + (0.5 * gamma) ** 2.0))).astype(complex)
    

class HamiltonianExamples():
    """
    A class consisting of template Hamiltonians. Fulfills the condition that arguments are (q_ensemble, p_ensemble, **kwargs). q_ensemble and p_ensemble must be of shape (NSample, NPart, NDim).
    """

    def bosonic_hamiltonian(q, p, m, oms, strength):    
        # Compute kinetic energy
        energy = 0.5 * tf.reduce_sum(tf.pow(p, 2.0), axis=[1, 2]) / m + 0.5 * m * tf.reduce_sum((oms**2) * (q**2), axis=[1, 2])
        
        # Compute pairwise two-body interaction using broadcasting
        q_diff = tf.expand_dims(q, axis=2) - tf.expand_dims(q, axis=1)  # Pairwise differences
        distances = tf.reduce_sum(q_diff**2, axis=-1)  # Squared distances
        interaction_matrix = tf.exp(-distances)  # Pairwise interactions
        upper_triangle = tf.linalg.band_part(interaction_matrix, 0, -1) - tf.linalg.band_part(interaction_matrix, 0, 0)
        two_body_interaction = strength * (upper_triangle)

        # Combine energy terms
        total_energy = energy + tf.reduce_sum(two_body_interaction, axis=[1, 2])
        return tf.math.real(total_energy)
    
    def deformed_gaussian_hamiltonian(q, p, A, B, C, D):    

        energy = 0.5 * (p ** 2.0) + A * (q ** 4) - B * ((q + C) ** 2) + D
        
        return tf.math.real(tf.reduce_sum(energy, axis=[1, 2]))
    


class HamiltonianExamplesVMC():
    # q_in shape is (n_sample, n_part, n_dim)
    def kinetic_energy(q_in, psi_func):
        h = 0.0001
        hom = 1.0 # hbar/omega
        n_sample, n_part, n_dim = q_in.shape

        energy_kinetic = np.zeros((n_sample,))

        for i in range(n_sample):
            q = q_in[i]
            kin = 0.0
            psi_old = psi_func(q)

            for j in range(n_part):
                numer = 0.0
                for k in range(n_dim):
                    r = q[j, k]
                    q[j, k] = r + h
                    psi_p = psi_func(q)
                    q[j, k] = r - h
                    psi_m = psi_func(q)
                    q[j, k] = r
                    numer += psi_p + psi_m - 2.0 * psi_old
                lapl = numer / (h ** 2.0)
                kin += -0.5 * hom * lapl / psi_old
            energy_kinetic[i] = kin

        return energy_kinetic
            
    def bosonic_hamiltonian(q, m, oms, strength):    
        # Compute kinetic energy
        energy = 0.5 * m * np.sum((oms**2) * (q**2), axis=(1, 2))
        
        # Compute pairwise two-body interaction using broadcasting
        q_diff = np.expand_dims(q, axis=2) - np.expand_dims(q, axis=1)  # Pairwise differences
        distances = np.sum(q_diff**2, axis=-1)  # Squared distances
        interaction_matrix = np.exp(-distances)  # Pairwise interactions
        upper_triangle = np.triu(interaction_matrix, k=1)
        two_body_interaction = strength * (upper_triangle)

        # Combine energy terms
        total_energy = energy + np.sum(two_body_interaction, axis=(1, 2))
        return np.real(total_energy)
    
    def deformed_gaussian_hamiltonian(q, A, B, C, D):    

        energy = A * (q ** 4) - B * ((q + C) ** 2) + D
        
        return np.real(np.sum(energy, axis=(1, 2)))