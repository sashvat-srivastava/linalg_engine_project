"""
Test Suite for linalg_engine
Run this file using the command: pytest tests/
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

# Import everything from the top-level package
from linalg_engine import (
    random_matrix, random_square_matrix, random_symmetric_matrix,
    random_diag_dom_matrix, random_positive_definite_matrix, vector_norm,
    row_echelon_form, reduced_row_echelon_form, rayleigh_quotient,
    gaussian_elimination, gauss_jordan_elimination, lu_decomposition, inverse,
    gauss_seidel, jacobi_iteration,
    cholesky, householder_tridiagonalization, jacobi, power_iteration
)

# ==========================================
# 1. UTILITIES TESTS
# ==========================================

def test_matrix_generators():
    n = 5
    # Shape checks
    assert random_matrix(3, 4).shape == (3, 4)
    assert random_square_matrix(n).shape == (n, n)
    
    # Symmetry check
    A_sym = random_symmetric_matrix(n)
    assert_allclose(A_sym, A_sym.T, err_msg="Matrix is not symmetric")
    
    # Diagonal dominance check
    A_dom = random_diag_dom_matrix(n)
    for i in range(n):
        row_sum = np.sum(np.abs(A_dom[i, :])) - np.abs(A_dom[i, i])
        assert np.abs(A_dom[i, i]) > row_sum, "Matrix is not strictly diagonally dominant"
        
    # Positive definite check (all eigenvalues must be > 0)
    A_spd = random_positive_definite_matrix(n)
    eigenvalues = np.linalg.eigvals(A_spd)
    assert np.all(eigenvalues > 0), "Matrix is not positive-definite"

def test_vector_norm():
    v = np.array([-3.0, 4.0])
    # Euclidean norm (p=2) of a 3-4-5 triangle
    assert_allclose(vector_norm(v, p=2), 5.0)
    # Manhattan norm (p=1)
    assert_allclose(vector_norm(v, p=1), 7.0)
    
    with pytest.raises(ValueError):
        vector_norm([], p=2)
    with pytest.raises(ValueError):
        vector_norm(v, p=0)

def test_echelon_forms():
    A = np.array([[1.0, 2.0, -1.0], 
                  [-2.0, -5.0, 5.0], 
                  [3.0, 7.0, -5.0]])
    b = np.array([3.0, -9.0, 10.0])
    
    A_ref, b_ref = row_echelon_form(A, b)
    # Ensure REF produces an upper triangular matrix
    assert np.allclose(np.tril(A_ref, -1), 0.0)
    
    A_rref, b_rref = reduced_row_echelon_form(A, b)
    # Ensure RREF produces the identity matrix for a non-singular system
    assert_allclose(A_rref, np.eye(3))

# ==========================================
# 2. DIRECT SOLVERS TESTS
# ==========================================

def test_direct_solvers():
    np.random.seed(42)
    A = np.random.rand(4, 4)
    b = np.random.rand(4)
    
    # Ground truth from NumPy
    x_true = np.linalg.solve(A, b).reshape(-1, 1)
    
    x_gauss = gaussian_elimination(A, b)
    assert_allclose(x_gauss, x_true, atol=1e-10)
    
    x_gauss_jordan = gauss_jordan_elimination(A, b)
    assert_allclose(x_gauss_jordan, x_true, atol=1e-10)

def test_lu_decomposition():
    A = random_square_matrix(4)
    P, L, U = lu_decomposition(A)
    
    # Verify L is lower triangular and U is upper triangular
    assert np.allclose(np.triu(L, 1), 0.0)
    assert np.allclose(np.tril(U, -1), 0.0)
    
    # Verify PA = LU
    assert_allclose(P @ A, L @ U, atol=1e-10)

def test_inverse():
    A = random_square_matrix(4)
    A_inv = inverse(A)
    
    # Verify A * A^-1 = Identity Matrix
    assert_allclose(A @ A_inv, np.eye(4), atol=1e-10)

# ==========================================
# 3. ITERATIVE SOLVERS TESTS
# ==========================================

def test_iterative_solvers():
    # Iterative solvers strictly require diagonally dominant matrices to guarantee convergence
    A = random_diag_dom_matrix(5)
    b = np.random.rand(5)
    
    x_true = np.linalg.solve(A, b).reshape(-1, 1)
    
    x_gs, iters_gs = gauss_seidel(A, b, max_iter=2000, e=1e-10)
    # Use .flatten() to ensure dimensions match perfectly
    assert_allclose(x_gs.flatten(), x_true.flatten(), atol=1e-8)
    
    x_jacobi, iters_jacobi = jacobi_iteration(A, b, max_iter=2000, e=1e-10)
    # Use .flatten() here as well just to be safe
    assert_allclose(x_jacobi.flatten(), x_true.flatten(), atol=1e-8)

# ==========================================
# 4. EIGEN MATH TESTS
# ==========================================

def test_cholesky():
    A = random_positive_definite_matrix(4)
    L, original_A = cholesky(A)
    
    # Verify L is lower triangular
    assert np.allclose(np.triu(L, 1), 0.0)
    # Verify A = L * L^T
    assert_allclose(L @ L.T, original_A, atol=1e-10)

def test_householder_tridiagonalization():
    A = random_symmetric_matrix(4)
    T = householder_tridiagonalization(A)
    
    # Verify T is tridiagonal (elements outside main and first off-diagonals are zero)
    mask = np.ones(T.shape, dtype=bool)
    np.fill_diagonal(mask, False)
    np.fill_diagonal(mask[1:], False)
    np.fill_diagonal(mask[:, 1:], False)
    assert np.allclose(T[mask], 0.0)
    
    # Verify eigenvalues are perfectly preserved
    eig_A = np.sort(np.linalg.eigvals(A))
    eig_T = np.sort(np.linalg.eigvals(T))
    assert_allclose(eig_A, eig_T, atol=1e-10)

def test_jacobi_eigenvalue():
    A = random_symmetric_matrix(4)
    eigenvalues, eigenvectors = jacobi(A)
    
    # Sort custom results
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    
    # Sort NumPy results for comparison
    np_evals = np.sort(np.linalg.eigvalsh(A))
    
    assert_allclose(eigenvalues, np_evals, atol=1e-8)

def test_power_iteration():
    # Use SPD matrix to avoid complex eigenvalues or sign-flipping issues during basic testing
    A = random_positive_definite_matrix(4)
    b_guess = np.ones(4)
    
    dom_val, dom_vec = power_iteration(A, b_guess)
    
    # Extract the absolute maximum eigenvalue from NumPy
    np_evals = np.linalg.eigvals(A)
    true_dom_val = np_evals[np.argmax(np.abs(np_evals))]
    
    assert_allclose(dom_val, true_dom_val, atol=1e-6)

# ==========================================
# 5. EXCEPTION HANDLING TESTS
# ==========================================

def test_singular_matrix_errors():
    # Matrix of all ones is strictly singular
    A_singular = np.ones((3, 3))
    b = np.ones(3)
    
    with pytest.raises(ValueError):
        gaussian_elimination(A_singular, b)
        
    with pytest.raises(ValueError):
        inverse(A_singular)
        
    with pytest.raises(ZeroDivisionError):
        lu_decomposition(A_singular)

def test_shape_errors():
    A_rect = np.ones((3, 4))
    b = np.ones(3)
    
    with pytest.raises(ValueError):
        gaussian_elimination(A_rect, b)
        
    with pytest.raises(ValueError):
        cholesky(A_rect)