import numpy as np
import warnings
from typing import Tuple

def rayleigh_quotient(A: np.ndarray, b: np.ndarray) -> float:
    """
    Computes the Rayleigh quotient to approximate the eigenvalue 
    corresponding to a given eigenvector approximation.

    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n).
    b : numpy.ndarray
        Non-zero approximation of an eigenvector of shape (n,).

    Returns
    -------
    float
        The estimated eigenvalue.
        
    Raises
    ------
    ValueError
        If A is not square, dimensions mismatch, or b is a zero vector.
    """
    # --- 1. Error Handling: Shape and Zero-Vector Validation ---
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of matrix A and vector b do not match.")
    if np.linalg.norm(b) < 1e-15:
        raise ValueError("Vector b cannot be a zero vector (causes division by zero).")

    # --- Core Engine (Unchanged) ---
    lam = ((b.T) @ A @ b) / (b @ b)
    
    # Cast to float to ensure the return type is a standard Python float, not a 0D numpy array
    return float(lam)


def power_iteration(A: np.ndarray, b: np.ndarray, max_iter: int = 1000) -> Tuple[float, np.ndarray]:
    """
    Computes the dominant eigenvalue and its corresponding eigenvector 
    using the Power Iteration method.

    Parameters
    ----------
    A : numpy.ndarray
        Square matrix of shape (n, n) whose dominant eigenpair is sought.
    b : numpy.ndarray
        Initial guess vector of shape (n,). Must not be a zero vector.
    max_iter : int, optional
        Maximum number of iterations to perform. Default is 1000.

    Returns
    -------
    Tuple[float, numpy.ndarray]
        - val: The dominant eigenvalue.
        - vec: The corresponding normalized eigenvector.
        
    Raises
    ------
    ValueError
        If A is not square, dimensions mismatch, or b is a zero vector.
    RuntimeWarning
        If the algorithm fails to converge within max_iter.
    """
    # --- 2. Error Handling: Shape and Zero-Vector Validation ---
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of matrix A and vector b do not match.")
    if np.linalg.norm(b) < 1e-15:
        raise ValueError("Initial guess vector b cannot be a zero vector.")

    # --- Core Engine ---
    e = 1e-10
    b = b / np.linalg.norm(b)
    b_old = np.zeros(len(b))
    
    count = 0
    
    # Wove the max_iter check directly into your while loop
    while np.linalg.norm(b - b_old) > e and count < max_iter:
        b_old = b
        b = A @ b
        b = b / np.linalg.norm(b)
        count += 1
        
    # --- 3. Error Handling: Infinite Oscillation Protection ---
    if count >= max_iter:
        warnings.warn("Power Iteration failed to converge. The matrix might have "
                      "complex conjugate dominant eigenvalues, or the dominant eigenvalue "
                      "might be negative (causing the vector to oscillate in sign).", 
                      RuntimeWarning)

    vec = b
    val = rayleigh_quotient(A, b)

    return val, vec