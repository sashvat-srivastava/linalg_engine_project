import numpy as np
import math
from typing import Tuple

def threshold(A: np.ndarray) -> float:
    """
    Computes the threshold for the current sweep of the Jacobi method.
    
    The threshold is based on the average absolute value of the off-diagonal 
    elements in the strictly upper triangle of the matrix.
    
    Parameters
    ----------
    A : numpy.ndarray
        The current state of the symmetric matrix.
        
    Returns
    -------
    float
        The threshold value (mu) for the current sweep.
    """
    n = len(A)
    s = 0.0
    
    # We strictly loop over the upper triangle (j > i). 
    for i in range(n):
        for j in range(i + 1, n):
            s += abs(A[i, j])

    mu = 0.5 * s / (n * (n - 1))
    return mu

def rotate(A: np.ndarray, P: np.ndarray, k: int, l: int) -> None:
    """
    Performs a Jacobi rotation to zero out the A[k, l] element.
    
    This function utilizes rotational shortcuts and operates strictly on the 
    upper triangle of the matrix to optimize performance. It modifies the 
    matrix A and the eigenvector transformation matrix P in-place.
    
    Parameters
    ----------
    A : numpy.ndarray
        The symmetric matrix being diagonalized. Modified in-place.
    P : numpy.ndarray
        The accumulated eigenvector transformation matrix. Modified in-place.
    k : int
        Row index of the target element.
    l : int
        Column index of the target element.
    """
    n = len(A)
    
    aDiff = A[l, l] - A[k, k]
    
    # Small-angle approximation
    if abs(A[k, l]) < 1.0e-15 * abs(aDiff):
        t = A[k, l] / aDiff
        
    else:
        phi = aDiff / (2.0 * A[k, l])
        # Rationalized root to guarantee |t| <= 1
        t = 1.0 / (abs(phi) + math.sqrt(phi**2 + 1.0))
        if phi < 0.0:
            t = -t
            
    # Compute trigonometry shortcuts
    c = 1.0 / math.sqrt(1.0 + t**2)
    s = t * c
    tau = s / (1.0 + c)

    # Update the diagonals and set the target element to exactly zero.
    # define temp vars for old values.
    temp_kk = A[k, k]
    temp_ll = A[l, l]
    A[k, k] = temp_kk - t * A[k, l]
    A[l, l] = temp_ll + t * A[k, l]
    
    A[k, l] = 0.0 
    #we DO NOT zero out A[l, k]. The instructions forbid touching the lower triangle.

    # Update the rest of the upper triangle using three separate loops.
    # We use 'temp' variables everywhere here. 
        
    # Elements strictly above row k (i < k)
    for i in range(k):
        temp = A[i, k]
        A[i, k] = temp - s * (A[i, l] + tau * temp)
        A[i, l] = A[i, l] + s * (temp - tau * A[i, l])

    # Loop 2: Elements sandwiched between row k and row l (k < i < l)
    for i in range(k + 1, l):
        temp = A[k, i]
        A[k, i] = temp - s * (A[i, l] + tau * temp)
        A[i, l] = A[i, l] + s * (temp - tau * A[i, l])

    # Loop 3: Elements strictly to the right of column l (i > l)
    for i in range(l + 1, n):
        temp = A[k, i]
        A[k, i] = temp - s * (A[l, i] + tau * temp)
        A[l, i] = A[l, i] + s * (temp - tau * A[l, i])

    # 7. Update the eigenvector transformation matrix P.
    # Unlike A, P is a full matrix, so we can use a single standard loop.
    for i in range(n):
        temp_pk = P[i, k]
        temp_pl = P[i, l]
        P[i, k] = temp_pk - s * (temp_pl + tau * temp_pk)
        P[i, l] = temp_pl + s * (temp_pk - tau * temp_pl)

def jacobi(A: np.ndarray, tol: float = 1.0e-8, max_sweeps: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the eigenvalues and eigenvectors of a symmetric matrix using 
    the Jacobi eigenvalue algorithm.
    
    Parameters
    ----------
    A : numpy.ndarray
        A symmetric square matrix of shape (n, n).
    tol : float, optional
        Tolerance for convergence based on the threshold of off-diagonal elements. 
        Default is 1.0e-8.
    max_sweeps : int, optional
        Maximum number of sweeps over the upper triangle before forcing a stop. 
        Default is 20.
        
    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray]
        - lam: 1D array of length n containing the eigenvalues.
        - P: 2D array of shape (n, n) containing the corresponding eigenvectors as columns.
        
    Raises
    ------
    ValueError
        If the matrix is not a 2D square matrix or is not symmetric.
    numpy.linalg.LinAlgError
        If the algorithm fails to converge within the maximum number of sweeps.
    """
    # --- 1. Error Handling: Shape and Type Validation ---
    A_val = np.asarray(A, dtype=np.float64)
    if len(A_val.shape) != 2 or A_val.shape[0] != A_val.shape[1]:
        raise ValueError("Matrix A must be a 2D square matrix.")
        
    # --- 2. Error Handling: Symmetry Validation ---
    # The Jacobi eigenvalue method mathematically requires a symmetric matrix.
    if not np.allclose(A_val, A_val.T, atol=1e-12):
        raise ValueError("Matrix A must be symmetric for the Jacobi eigenvalue algorithm.")

    # --- Core Engine ---
    n = len(A_val)
    
    # Must work on a copy to avoid mutating the user's original input array
    A_copy = A_val.copy() 
    
    # P starts as the identity matrix and accumulates our rotations
    P = np.eye(n)
    
    for sweep in range(max_sweeps):
        # Get the threshold for this specific sweep
        mu = threshold(A_copy)
        
        # If the threshold is tiny, the off-diagonals are basically zero. We are done!
        if mu <= tol:
            lam = np.diag(A_copy) # Extract the diagonal as a 1D array of eigenvalues
            return lam, P
            
        # Sweep through the strictly upper triangle
        for i in range(n):
            for j in range(i + 1, n):
                # If an element is larger than our threshold, hunt it down and rotate it
                if abs(A_copy[i, j]) > mu:
                    rotate(A_copy, P, i, j)
                    
    # raise error if convergence fails
    raise np.linalg.LinAlgError(f"Jacobi method did not converge to tolerance {tol} within {max_sweeps} sweeps.")