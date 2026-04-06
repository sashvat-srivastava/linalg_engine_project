import numpy as np

def gauss_jordan_elimination(A: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """
    Solves a system of linear equations Ax = b using Gauss-Jordan elimination.
    
    This solver utilizes true partial pivoting for numerical stability and 
    fully vectorized row operations to eliminate elements both above and 
    below the pivot simultaneously.

    Parameters
    ----------
    A : numpy.ndarray
        Coefficient matrix of shape (n, n). Must be a square matrix.
    b : numpy.ndarray
        Ordinate values of shape (n, 1) or (n,).
    tol : float, optional
        Tolerance for singularity detection. If the absolute value of the maximum 
        pivot in a column is smaller than `tol`, the matrix is considered singular. 
        Default is 1e-12.

    Returns
    -------
    x : numpy.ndarray
        Solution column vector of shape (n, 1).

    Raises
    ------
    ValueError
        If matrix `A` is not square, if dimensions of `A` and `b` mismatch, 
        or if `A` is singular within the given tolerance.
    """
    # 1. Input Validation
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b do not match.")
    
    b = b.reshape(-1, 1)
    
    # 2. Type Casting
    Ab = np.concatenate((A, b), axis=1).astype(np.float64)
    n = len(b)
    
    # 3. Elimination (Forward and Upward)
    for j in range(n):
        # True Partial Pivoting
        max_row_index = np.argmax(np.abs(Ab[j:n, j])) + j
        
        # Singularity Check
        if abs(Ab[max_row_index, j]) < tol:
            raise ValueError(f"Matrix is singular or nearly singular (tolerance: {tol}).")
        
        # Swap current row with the max pivot row
        if max_row_index != j:
            Ab[[j, max_row_index]] = Ab[[max_row_index, j]]
        
        # Normalize the pivot row so the pivot element becomes exactly 1
        # This step is crucial for Gauss-Jordan to avoid back-substitution
        Ab[j, :] = Ab[j, :] / Ab[j, j]
        
        # Fully Vectorized Row Operations (Above and Below the pivot)
        # Create a boolean mask of all rows EXCEPT the current pivot row
        rows_to_update = np.arange(n) != j
        
        # Extract multipliers for all non-pivot rows in the current column
        m = Ab[rows_to_update, j]
        
        # Update all non-pivot rows simultaneously using broadcasting
        Ab[rows_to_update, :] -= m[:, None] * Ab[j, :]

    # 4. Extract Solution
    # The left side (n x n) is now the identity matrix.
    # The right side contains the solution vector.
    x = Ab[:, n:]
    
    return x

