import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import uuid

import time

from Utils import ERmom
from QuantumSystem import Psi

class Sample:
    """
    A class containing the sampled positions, momenta, and xi of ERMC. Automatically constructed and returned by MonteCarlo.sampling().
    """

    def __init__(self, n_sample, n_part, n_dim, q, p, s, time_, psi_uuid, uuid_ = None):
        """
        Args:
            n_sample (int): NSample, the number of samples.
            n_part (int): NPart, the number of particless.
            n_dim (int): NDim, the number of dimensions.
            q (np.ndarray): Ensemble of sampled positions of shape (NSample, NPart, NDim).
            p (np.ndarray): Ensemble of sampled momenta of shape (NSample, NPart, NDim).
            s (np.ndarray): Ensemble of sampled Xi of shape (NSample,).
            time_ (float): The total time it took for the Monte Carlo sampling.
            psi_uuid (np.ndarray): The UUID of the Psi (wavefunction) used to perform the sampling.
        """
        self.n_sample = n_sample
        self.n_part = n_part
        self.n_dim = n_dim
        self.q = q
        self.p = p
        self.s = s
        self.time_ = time_

        if q.shape != (n_sample, n_part, n_dim) or p.shape != (n_sample, n_part, n_dim) or s.shape != (n_sample,):
            raise Exception(f"Data shape is not equal to quantum_system shape!")
        
        self.uuid = uuid.uuid4().bytes

    @property
    def shape(self):
        return (self.n_sample, self.n_part, self.n_dim)


class XiDistribution():
    """
    A class consisting of template distributions for Xi. Fulfills the condition that mean = 0 and variance = hbar^2.
    """

    def Binomial(n_sample):
        s = tf.keras.random.binomial((n_sample,), 1, 0.5)
        s = tf.where(s == 0, -1, s)
        return s
    
    def Gaussian(n_sample):
        return tf.keras.random.normal((n_sample,), 0.0, 1.0)
    
    def LogNormal(n_sample):
        return tfp.distributions.LogNormal(- tf.math.log(2.0) / 2.0, tf.sqrt(tf.math.log(2.0))).sample((n_sample,)) - 1.0
    
    def Exponential(n_sample):
        return tfp.distributions.Exponential(1.0).sample((n_sample,)) - 1.0
    
    def Gamma(n_sample):
        alpha = 2.0
        lambda_ = tf.sqrt(alpha)
        return tfp.distributions.Gamma(alpha, lambda_).sample((n_sample,)) - lambda_

    def Uniform(n_sample):
        return tfp.distributions.Uniform(-tf.sqrt(3.0), tf.sqrt(3.0)).sample((n_sample,))
    

class MonteCarlo():
    """
    The wrapper class for the Metropolis-Hastings (Monte Carlo) algorithm.
    """
   
    def __init__(self, h=0.01, inseed=None):
        """
        Initializes the MonteCarlo instance.
        
        Args:
            h (float): The difference value used to calculate the finite difference of the wavefunction.
            inseed (int): A seed for the pseudorandom number generator.
        """
        self.h = h
        self.inseed = inseed

    def sampling(self, psi: Psi, Ncal: int, npart: int, ndim: int, filepath: str = None):
        """
        Executes the Metropolis-Hastings sampling. Returns the sampled result as a Sample object.

        Args:
            psi (Psi): A wavefunction used to perform the sampling.
            Ncal (int): NSample, the number of samples.
            npart (int): NPart, the number of particless.
            ndim (int): NDim, the number of dimensions.

        Returns:
            CustomLoss: A Sample instance containing the result samples.
        """

        nm, th = 10, 0.8
        
        if self.inseed is not None:
            np.random.seed(self.inseed)

        time_ = time.time()

        r_randoms = np.random.uniform(-1, 1, (nm * Ncal, npart, ndim))
        psi_ratio_randoms = np.random.uniform(0, 1, (nm * Ncal,))
        rolds = np.random.uniform(-1, 1, (npart, ndim))


        psiold = psi.psi_function(rolds)
        iacc, Nsample = 0, 0

        ERp = np.zeros((Ncal, npart, ndim), dtype=float)
        ERq = np.zeros((Ncal, npart, ndim), dtype=float)
        ERs = psi.xi_distribution(Ncal)
        
        for itot in range(nm * Ncal):
            rnews = rolds + th * r_randoms[itot]

            psinew = psi.psi_function(rnews)
            psiratio = np.real((psinew / psiold) * np.conj((psinew / psiold)))
              
            if psiratio > psi_ratio_randoms[itot]:
                rolds = rnews
                psiold = psinew
                iacc += 1

            if (itot % nm) == 0:
                s = ERs[Nsample]
                ERq[Nsample] = rolds
                # ermom_time = time.time()
                ERp[Nsample] = ERmom(psi.psi_function, rolds, s)
                # print(time.time() - ermom_time)
                Nsample += 1

        total_time = time.time() - time_
        
        return Sample(Ncal, npart, ndim, ERq, ERp, ERs, total_time, psi.uuid)
    

class MonteCarloVMC():
  
    def __init__(self, h=0.01, inseed=None):
        self.h = h
        self.inseed = inseed
        
    def sampling(self, psi: Psi, Ncal: int, npart: int, ndim: int):
        nm, th = 10, 0.8
        
        if self.inseed is not None:
            np.random.seed(self.inseed)

        time_ = time.time()

        r_randoms = np.random.uniform(-1, 1, (nm * Ncal, npart, ndim))
        psi_ratio_randoms = np.random.uniform(0, 1, (nm * Ncal,))
        rolds = np.random.uniform(-1, 1, (npart, ndim))


        psiold = psi.psi_function(rolds)
        iacc, Nsample = 0, 0

        q = np.zeros((Ncal, npart, ndim), dtype=float)
        
        for itot in range(nm * Ncal):
            rnews = rolds + th * r_randoms[itot]

            psinew = psi.psi_function(rnews)
            psiratio = np.real((psinew / psiold) * np.conj((psinew / psiold)))
              
            if psiratio > psi_ratio_randoms[itot]:
                rolds = rnews
                psiold = psinew
                iacc += 1

            if (itot % nm) == 0:
                q[Nsample] = rolds
                Nsample += 1

        total_time = time.time() - time_
        
        return q, total_time
    