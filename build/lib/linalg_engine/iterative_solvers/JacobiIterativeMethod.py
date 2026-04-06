import numpy as np
import warnings
from typing import Tuple

def jacobi_iteration(A: np.ndarray, b: np.ndarray, e: float = 1e-12, max_iter: int = 1000) -> Tuple[np.ndarray, int]:
    """
    Solves a system of linear equations Ax = b using the Jacobi iterative method.
    
    This method computes the new solution vector entirely from the previous 
    iteration's vector, making it highly parallelizable.
    
    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n). For guaranteed convergence, 
        A should be strictly diagonally dominant.
    b : numpy.ndarray
        Ordinate column vector of shape (n, 1) or (n,).
    e : float, optional
        Tolerance for the stopping criterion based on the difference norm 
        between consecutive iterations. Default is 1e-12.
    max_iter : int, optional
        Maximum number of iterations to perform before forcing a stop to 
        prevent infinite loops. Default is 1000.

    Returns
    -------
    Tuple[numpy.ndarray, int]
        - x: The computed solution column vector of shape (n, 1).
        - count: The number of iterations executed to reach convergence.
        
    Raises
    ------
    ValueError
        If matrix A is not square, dimensions mismatch, or A has zeros 
        on its main diagonal.
    RuntimeWarning
        If the algorithm fails to converge within max_iter.
    """
    # --- 1. Error Handling: Shape Validation ---
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
        
    # Ensure b is strictly a column vector for consistent broadcasting
    b = b.reshape(-1, 1)
    
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b do not match.")
        
    # --- 2. Error Handling: Zero Diagonal Check ---
    # The Jacobi method divides by D[i]. A zero on the diagonal causes a crash.
    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Matrix A has zero (or near-zero) elements on its main diagonal. "
                         "The Jacobi method requires non-zero diagonal elements to function. "
                         "Consider permuting the rows of your system.")

    # --- Core Engine (Unchanged) ---
    n = len(b)

    D = np.diag(A)
    R = A - np.diag(D)

    x = np.zeros([n,1])
    x_old = np.ones([n,1])*(e + 1)

    count = 0
    while np.linalg.norm(x-x_old) > e:
        
        # --- 3. Error Handling: Infinite Loop Protection ---
        # Intercepts systems that oscillate or diverge before they freeze Python.
        if count >= max_iter:
            warnings.warn(f"Jacobi method did not converge to the tolerance {e} within {max_iter} iterations. "
                          "Ensure the matrix is strictly diagonally dominant.", 
                          RuntimeWarning)
            break
            
        x_old = x.copy()
        a = b-R@x
        for i in range(n):
            x[i,0] = a[i,0]/D[i]
        count += 1

    return x, count