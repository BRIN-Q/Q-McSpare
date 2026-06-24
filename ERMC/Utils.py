import copy
import tensorflow as tf
import numpy as np

def rho(psi, rs):
    rhof = np.conj(psi(rs))*psi(rs)
    return rhof

def ERmom(psi, rs, s):
    """
    Calculates the epistemically-restricted momentum based on the wavefunction, position, and xi. Returns the resulting momentum.

    Args:
        psi (callable): A wavefunction used to perform the sampling.
        rs (np.ndarray): A sampled position.
        s (float): A sampled xi.

    Returns:
        p_arr (np.ndarray): The epistemically-restricted momentum.
    """
    
    h = 0.001
    hbar = 1.0

    npart, ndim = rs.shape
    
    p_arr = np.zeros((npart, ndim), dtype=float)

    for ipart in range(npart):

        for idim in range(ndim):
            rs_updated = copy.deepcopy(rs)
            rs_updated[ipart, idim] += h

            psip = psi(rs_updated)                  # p2
            rhop = rho(psi, rs_updated)           # p1
            
            psi0 = psi(rs)                          # p2
            rho0 = rho(psi, rs)                  # p1

            dif = (psip - psi0) / h                        # p2
            dif_rho = (rhop - rho0) / h                    # p1

            p1 = (0.5 * hbar / 1j) * ((dif / psi0) - np.conj(dif / psi0))
            p2 = s * 0.5 * dif_rho / rho0  # eq. 12, Budiyono 2020

            p_arr[ipart, idim] = np.real(p1 + p2)

    return p_arr  # momentum (added for calculating Heisenberg UR)

