import numpy as np
from typing import Tuple

def cholesky(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Cholesky decomposition of a symmetric positive-definite matrix.
    
    This function factors a matrix A into a lower triangular matrix L such that 
    A = L @ L.T. 
    
    Parameters
    ----------
    A : numpy.ndarray
        A symmetric, positive-definite square matrix of shape (n, n).
        
    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray]
        - L : The resulting lower triangular matrix of shape (n, n).
        - A : The original input matrix.
        
    Raises
    ------
    ValueError
        If the matrix is not a 2D square matrix.
        If the matrix is not symmetric.
        If the matrix is not strictly positive-definite (negative root encountered).
    ZeroDivisionError
        If a zero is encountered on the diagonal of L, indicating the matrix 
        is not positive-definite.
    """
    # --- 1. Error Handling: Shape and Type Validation ---
    # Ensure A is a float64 numpy array to prevent integer truncation
    A = np.asarray(A, dtype=np.float64)
    
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be a 2D square matrix.")
        
    # --- 2. Error Handling: Symmetry Validation ---
    # Cholesky fundamentally requires A to be equal to A transpose
    if not np.allclose(A, A.T, atol=1e-12):
        raise ValueError("Matrix A must be symmetric for Cholesky decomposition.")

    # --- Core Engine (Unchanged) ---
    n = len(A[0])
    L = np.zeros([n, n])
    
    for i in range(n):
        for j in range(i + 1):
            if i == j:
                s = sum((L[i, k])**2 for k in range(i))
                
                # --- 3. Error Handling: Positive-Definite Check ---
                # Upgraded your print statement to a formal Exception.
                # If this is negative, A is not positive-definite, and L will become complex.
                if A[i, i] - s < 0:
                    raise ValueError(f"Matrix is not positive-definite. "
                                     f"Negative term ({A[i, i] - s}) encountered under root at index ({i}, {i}). "
                                     f"Cholesky decomposition failed.")
                                     
                L[i, i] = (A[i, i] - s)**0.5
            else:
                s = sum(L[i, k] * L[j, k] for k in range(j))
                
                # --- 4. Error Handling: Zero Division Check ---
                # Prevents a silent crash or NaN propagation if a diagonal element of L is exactly zero.
                if L[j, j] == 0:
                    raise ZeroDivisionError(f"Zero encountered on the diagonal of L at index ({j}, {j}). "
                                            f"Cannot divide by zero. Matrix is not strictly positive-definite.")
                                            
                L[i, j] = (A[i, j] - s) / L[j, j]
                
    return L, A