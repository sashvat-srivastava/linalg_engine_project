import numpy as np
from typing import Tuple

def lu_decomposition(A: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the LU decomposition of a square matrix with partial pivoting.
    
    Factors a matrix A into a permutation matrix P, a lower triangular matrix L, 
    and an upper triangular matrix U such that P @ A = L @ U.

    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n).
    tol : float, optional
        Tolerance for singularity and zero-detection during pivoting. 
        Default is 1e-12.

    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        - P : Permutation matrix of shape (n, n) representing row exchanges.
        - L : Lower triangular matrix of shape (n, n) with 1s on the diagonal.
        - U : Upper triangular matrix of shape (n, n).
        
    Raises
    ------
    ValueError
        If matrix A is not a 2D square matrix.
    ZeroDivisionError
        If a zero pivot is encountered and cannot be resolved via row swapping, 
        indicating the matrix is exactly singular.
    """
    # --- 1. Error Handling: Shape and Type Validation ---
    A_val = np.asarray(A, dtype=np.float64)
    
    if len(A_val.shape) != 2 or A_val.shape[0] != A_val.shape[1]:
        raise ValueError("Matrix A must be a 2D square matrix.")
        
    n = A_val.shape[0]
    
    # --- Core Engine ---

    P = np.eye(n)
    
    for i in range(n):
        if abs(A_val[i, i]) < tol:
            for k in range(i + 1, n):
                if abs(A_val[k, i]) > tol:
                    # Swap rows in both A and P
                    A_val[[i, k]] = A_val[[k, i]]
                    P[[i, k]] = P[[k, i]]
                    break
                    
    U = np.zeros([n, n])
    L = np.zeros([n, n])
    
    # Initialize the first row of U
    U[0, :] = A_val[0, :]
    
    for i in range(n):
        for j in range(n):
            if i == j:
                L[i, j] = 1.0
                s = sum(L[i, k] * U[k, j] for k in range(i))
                U[i, i] = A_val[i, i] - s
                
            elif i < j:
                s = sum(L[i, k] * U[k, j] for k in range(i))
                U[i, j] = A_val[i, j] - s
                
            else:
                s = sum(L[i, k] * U[k, j] for k in range(j))
                
                # --- 2. Error Handling: Zero Division Protection ---
                if abs(U[j, j]) < tol:
                    raise ZeroDivisionError(f"Zero pivot encountered at U[{j}, {j}]. "
                                            f"Matrix is singular and cannot be decomposed.")
                                            
                L[i, j] = (A_val[i, j] - s) / U[j, j]
                
    return P, L, U