import numpy as np
import warnings
from typing import Tuple, Optional

def gauss_seidel(A: np.ndarray, b: np.ndarray, x0: Optional[np.ndarray] = None, 
                 max_iter: int = 1000, check_every: int = 10, e: float = 1e-12) -> Tuple[np.ndarray, int]:
    """
    Solves a system of linear equations Ax = b using the Gauss-Seidel iterative method.

    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n). 
    b : numpy.ndarray
        Ordinate vector of shape (n,).
    x0 : numpy.ndarray, optional
        Initial guess vector. If None, a vector of zeros is used.
    max_iter : int, optional
        Maximum number of iterations. Default is 1000.
    check_every : int, optional
        Frequency of iterations to check the residual norm. Default is 10.
    e : float, optional
        Tolerance for the stopping criterion. Default is 1e-12.

    Returns
    -------
    Tuple[numpy.ndarray, int]
        x: The computed solution vector.
        k: The number of iterations executed.

    Raises
    ------
    ValueError
        If matrix A is not square, dimensions mismatch, or A has zeros on the diagonal.
    RuntimeWarning
        If the algorithm fails to converge within max_iter.
    """
    # 1. Shape and Dimension Validation
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b do not match.")
        
    # 2. Diagonal Check (Critical for Iterative Solvers)
    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Matrix A has zero (or near-zero) elements on its main diagonal. "
                         "Gauss-Seidel requires non-zero diagonal elements to function. "
                         "Consider permuting the rows of your system before solving.")

    n = len(b)
    
    if x0 is None:
        x = np.zeros(n, dtype=np.float64)
    else:
        x = np.copy(x0).astype(np.float64)

    # Core Gauss-Seidel Engine
    for k in range(max_iter):
        
        for i in range(n):
            s = np.dot(A[i, :], x) - A[i, i] * x[i]
            x[i] = (b[i] - s) / A[i, i]
            
        if k % check_every == 0:
            if np.linalg.norm(A @ x - b) < e:
                return x, k  # Return immediately upon successful convergence
                
    # 3. Non-Convergence Warning
    # We use a warning instead of an error so it doesn't hard-crash a larger simulation,
    # but still alerts the user that the returned vector might be garbage.
    warnings.warn(f"Gauss-Seidel did not converge to the tolerance {e} within {max_iter} iterations. "
                  "Ensure the matrix is strictly diagonally dominant or symmetric positive-definite.", 
                  RuntimeWarning)
                  
    return x, max_iter