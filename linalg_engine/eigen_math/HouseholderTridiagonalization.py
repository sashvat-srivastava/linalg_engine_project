import numpy as np

def householder_tridiagonalization(A: np.ndarray) -> np.ndarray:
    """
    Reduces a symmetric matrix to a similar tridiagonal matrix using 
    Householder reflections.
    
    This is typically used as a preprocessing step to accelerate eigenvalue 
    computations (like the QR algorithm).

    Parameters
    ----------
    A : numpy.ndarray
        A symmetric square matrix of shape (n, n).

    Returns
    -------
    numpy.ndarray
        The similar tridiagonal matrix of shape (n, n).

    Raises
    ------
    ValueError
        If the matrix is not a 2D square matrix.
        If the matrix is not symmetric.
    """
    # --- 1. Error Handling: Shape and Type Validation ---
    # Cast to float64 to prevent integer division truncation
    A = np.asarray(A, dtype=np.float64)
    
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be a 2D square matrix.")
        
    # --- 2. Error Handling: Symmetry Validation ---
    # Householder tridiagonalization strictly requires a symmetric matrix.
    # (If applied to a non-symmetric matrix, it yields an upper Hessenberg matrix instead).
    if not np.allclose(A, A.T, atol=1e-12):
        raise ValueError("Matrix A must be symmetric for Householder tridiagonalization.")

    # --- Core Engine (Unchanged) ---
    n = len(A[0])
    A_tri = np.copy(A)
    
    for j in range(n-2):
        x = np.copy(A_tri[j+1:, j])

        e = np.zeros(len(x))
        e[0] = 1.0

        u = x - np.sign(x[0])*np.linalg.norm(x)*e
        
        # --- 3. Error Handling: Zero Division Check ---
        # If the sub-diagonal vector is already in the correct form, u will be 
        # a zero vector. Attempting to divide by its norm will cause a division 
        # by zero (NaNs). We catch this and skip the transformation for this step.
        norm_u = np.linalg.norm(u)
        if norm_u < 1e-12:
            continue
            
        v = u / norm_u

        H = np.eye(len(x))
        H -= 2*np.outer(v,v)

        Q = np.eye(n)
        Q[j+1:,j+1:] = H

        A_tri = (Q.T)@A_tri@Q
        
    # Optional Polish: Clean up floating-point dust to return a pristine tridiagonal matrix
    A_tri[np.abs(A_tri) < 1e-12] = 0.0

    return A_tri