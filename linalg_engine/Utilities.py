import numpy as np
import random as r
from typing import Tuple, Union

def random_matrix(m: int, n: int) -> np.ndarray:
    """Generates an m x n matrix with random float values between 0 and 1."""
    A = np.zeros([m, n], dtype=np.float64)
    for i in range(m):
        for j in range(n):
            A[i, j] = r.random()
    return A

def random_square_matrix(n: int) -> np.ndarray:
    """Generates an n x n square matrix with random float values between 0 and 1."""
    return random_matrix(n, n)

def random_symmetric_matrix(n: int) -> np.ndarray:
    """Generates an n x n symmetric matrix."""
    A = random_square_matrix(n)
    # A + A.T is guaranteed to be symmetric
    return (A + A.T) / 2.0

def random_diag_dom_matrix(n: int) -> np.ndarray:
    """
    Generates an n x n strictly diagonally dominant matrix.
    Useful for guaranteeing convergence in Gauss-Seidel and Jacobi iterative solvers.
    """
    A = np.zeros([n, n], dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                A[i, j] = r.random()
                
    # Ensure the diagonal element is strictly greater than the sum of the row's off-diagonals
    for i in range(n):
        A[i, i] = np.sum(np.abs(A[i, :])) + 1.0 + r.random()
        
    return A

def random_positive_definite_matrix(n: int) -> np.ndarray:
    """
    Generates an n x n symmetric positive-definite (SPD) matrix.
    Essential for testing the Cholesky decomposition.
    """
    # A well-conditioned positive definite matrix can be created by A = X^T * X
    X = random_square_matrix(n)
    A = np.dot(X.T, X)
    
    # Add a small value to the diagonal to ensure it is strictly positive-definite 
    # (prevents zero eigenvalues)
    A += np.eye(n) * 0.1
    return A

def vector_norm(x: Union[list, np.ndarray], p: float = 2.0) -> float:
    """
    Computes the p-norm of a given 1D vector.
    
    Parameters
    ----------
    x : list or numpy.ndarray
        The input vector.
    p : float, optional
        The order of the norm (e.g., 2 for Euclidean norm, 1 for Manhattan norm). 
        Default is 2.0.
        
    Returns
    -------
    float
        The calculated p-norm.
        
    Raises
    ------
    ValueError
        If the vector is empty, or if p is zero (which causes division by zero).
    """
    if len(x) == 0:
        raise ValueError("Cannot compute the norm of an empty vector.")
    if p == 0:
        raise ValueError("Norm order 'p' cannot be zero. Division by zero encountered.")
        
    s = 0.0
    for i in x:
        s += abs(i)**p  
        
    return float(s**(1.0/p))

def row_echelon_form(A: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Row Echelon Form (REF) of a linear system.
    
    Internally augments the square coefficient matrix A and vector b, 
    applies partial pivoting, and normalizes leading coefficients.
    
    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n).
    b : numpy.ndarray
        Ordinate values of shape (n, 1) or (n,).
    tol : float, optional
        Tolerance for zero-detection. Default is 1e-12.

    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray]
        A tuple containing the transformed coefficient matrix (A') 
        and the transformed ordinate vector (b').
    """
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b do not match.")
        
    b = b.reshape(-1, 1)
    n = A.shape[0]
    
    # Augment A and b
    Ab = np.concatenate((A, b), axis=1).astype(np.float64)
    r_idx = 0  
    
    # We only want to find pivots within the columns of A
    for c in range(n):
        if r_idx >= n:
            break 
            
        pivot_row = np.argmax(np.abs(Ab[r_idx:n, c])) + r_idx
        
        # Handle free variables / singular columns
        if np.abs(Ab[pivot_row, c]) < tol:
            Ab[r_idx:n, c] = 0.0  
            continue
            
        if pivot_row != r_idx:
            Ab[[r_idx, pivot_row]] = Ab[[pivot_row, r_idx]]
            
        Ab[r_idx, :] = Ab[r_idx, :] / Ab[r_idx, c]
        
        # Eliminate below
        if r_idx < n - 1:
            m = Ab[r_idx+1:n, c]
            Ab[r_idx+1:n, :] -= m[:, None] * Ab[r_idx, :]
            
        r_idx += 1  
        
    Ab[np.abs(Ab) < tol] = 0.0
    
    # Split the augmented matrix back into disjoint A' and b'
    A_prime = Ab[:, :n]
    b_prime = Ab[:, n:]
    
    return A_prime, b_prime

def reduced_row_echelon_form(A: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Reduced Row Echelon Form (RREF) of a linear system.
    
    Internally augments the square coefficient matrix A and vector b, 
    applies partial pivoting, and eliminates entries both above and 
    below the leading pivots.
    
    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix of shape (n, n).
    b : numpy.ndarray
        Ordinate values of shape (n, 1) or (n,).
    tol : float, optional
        Tolerance for zero-detection. Default is 1e-12.

    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray]
        A tuple containing the transformed coefficient matrix (A') 
        and the transformed ordinate vector (b').
    """
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b do not match.")
        
    b = b.reshape(-1, 1)
    n = A.shape[0]
    
    # Augment A and b
    Ab = np.concatenate((A, b), axis=1).astype(np.float64)
    r_idx = 0  
    
    for c in range(n):
        if r_idx >= n:
            break
            
        pivot_row = np.argmax(np.abs(Ab[r_idx:n, c])) + r_idx
        
        # Handle free variables / singular columns
        if np.abs(Ab[pivot_row, c]) < tol:
            Ab[r_idx:n, c] = 0.0
            continue
            
        if pivot_row != r_idx:
            Ab[[r_idx, pivot_row]] = Ab[[pivot_row, r_idx]]
            
        Ab[r_idx, :] = Ab[r_idx, :] / Ab[r_idx, c]
        
        # Eliminate above AND below
        rows_to_update = np.arange(n) != r_idx
        m = Ab[rows_to_update, c]
        Ab[rows_to_update, :] -= m[:, None] * Ab[r_idx, :]
            
        r_idx += 1
        
    Ab[np.abs(Ab) < tol] = 0.0
    
    # Split the augmented matrix back into disjoint A' and b'
    A_prime = Ab[:, :n]
    b_prime = Ab[:, n:]
    
    return A_prime, b_prime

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

    # --- Core Engine ---
    lam = ((b.T) @ A @ b) / (b @ b)
    
    # Cast to float to ensure the return type is a standard Python float, not a 0D numpy array
    return float(lam)