import numpy as np

def gaussian_elimination(A: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """
    Solves a system of linear equations Ax = b using Gaussian elimination.
    
    This solver utilizes true partial pivoting for enhanced numerical stability 
    and a fully vectorized forward elimination phase for performance.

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
    
    # Ensure b is a column vector for consistent broadcasting
    b = b.reshape(-1, 1)
    
    # 2. Type Casting
    # Cast to float64 to prevent integer division truncation and ensure high precision
    Ab = np.concatenate((A, b), axis=1).astype(np.float64)
    n = len(b)
    
    # 3. Forward Elimination
    for j in range(n):
        # True Partial Pivoting: Find the row with the largest absolute value in the current column
        max_row_index = np.argmax(np.abs(Ab[j:n, j])) + j
        
        # Singularity Check
        if abs(Ab[max_row_index, j]) < tol:
            raise ValueError(f"Matrix is singular or nearly singular (tolerance: {tol}).")
        
        # Swap current row with the max pivot row
        if max_row_index != j:
            Ab[[j, max_row_index]] = Ab[[max_row_index, j]]
            
        # Fully Vectorized Row Operations
        if j < n - 1:
            # Calculate all multipliers for the column below the pivot simultaneously
            m = Ab[j+1:n, j] / Ab[j, j]
            # Update all lower rows simultaneously using numpy broadcasting
            Ab[j+1:n, j:] -= m[:, None] * Ab[j, j:]

    # 4. Back Substitution
    A_elim, b_elim = np.hsplit(Ab, [n])
    x = np.zeros((n, 1), dtype=np.float64)
    
    for i in range(n - 1, -1, -1):
        # Vectorized dot product for fast back substitution
        sum_ax = np.dot(A_elim[i, i + 1:], x[i + 1:])
        x[i] = (b_elim[i] - sum_ax) / A_elim[i, i]
        
    return x

