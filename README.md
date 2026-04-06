# linalg_engine: A Numerical Linear Algebra Library

A pure-Python, NumPy-accelerated numerical linear algebra engine. 

This package provides a comprehensive suite of computational mathematics algorithms, ranging from direct and iterative solvers to complex matrix decompositions and eigenvalue computations. It is designed to bridge the gap between theoretical mathematical formulation and applied, numerically stable software engineering, relying strictly on native Python and NumPy's array broadcasting for optimized performance.

## Theoretical Overview and Features

The engine is modularized into distinct mathematical domains. Every algorithm is engineered with rigorous error handling to manage edge cases such as exact singularities, loss of positive-definiteness, and infinite oscillations in non-convergent systems.

### 1. Direct Solvers (`direct_solvers`)
These algorithms compute the exact solution (subject to machine precision) for systems of linear equations of the form $Ax = b$.

* **Gaussian Elimination & Gauss-Jordan Elimination:** Both solvers are implemented with true partial pivoting. Rather than simply swapping rows to avoid division by exactly zero, the algorithms dynamically select the pivot with the largest absolute value in the current column. This bounds the elimination multipliers to $|m| \le 1$, strictly mitigating the exponential growth of floating-point roundoff errors. The forward elimination phases are fully vectorized using NumPy broadcasting to bypass slow Python `for` loops.
* **LU Decomposition:** Implements the Doolittle algorithm to factorize a square matrix into a lower triangular matrix $L$ (with unit diagonal) and an upper triangular matrix $U$. To maintain numerical stability, it incorporates a permutation matrix $P$, effectively computing $PA = LU$. 
* **Matrix Inversion:** Computes the exact inverse of a matrix without relying on cofactor expansion. It utilizes the highly efficient LU decomposition engine to independently invert $L$ and $U$ via forward substitution, subsequently constructing the true inverse using the relation $A^{-1} = U^{-1} L^{-1} P$.

### 2. Iterative Solvers (`iterative_solvers`)
Direct solvers scale at $O(n^3)$, which becomes computationally prohibitive for massive systems derived from discretized partial differential equations. These algorithms approximate solutions iteratively and are highly efficient for large, sparse, or diagonally dominant matrices.

* **Gauss-Seidel Method:** A successive displacement method. Unlike the Jacobi method, Gauss-Seidel updates the solution vector in place, utilizing the most recently calculated elements immediately. This generally results in faster convergence. Convergence is mathematically guaranteed if the coefficient matrix is strictly diagonally dominant or symmetric positive-definite (SPD).
* **Jacobi Iterative Method:** A simultaneous displacement method. It computes the next iteration entirely from the previous iteration's state ($x^{(k+1)} = D^{-1}(b - Rx^{(k)}$). While typically slower to converge than Gauss-Seidel, its independent row operations make it highly parallelizable for modern compute architectures.

### 3. Eigenvalue Computations & Decompositions (`eigen_math`)
Advanced routines for matrix transformations, spectral analysis, and specialized system solving.

* **Cholesky Decomposition:** A highly optimized factorization method specifically for Symmetric Positive-Definite (SPD) matrices, decomposing the matrix such that $A = LL^T$. Because it exploits symmetry, it requires half the computational operations and memory of a standard LU decomposition. It features strict internal checks to halt and raise errors if negative roots or zero diagonals are encountered, ensuring the matrix is strictly SPD.
* **Householder Tridiagonalization:** Utilizes orthogonal Householder reflections ($H = I - 2vv^T$) to apply similarity transformations to a symmetric matrix. This reduces the dense symmetric matrix to a similar tridiagonal matrix ($Q^T A Q = T$). Because the transformations are strictly orthogonal, the eigenvalues are perfectly preserved. This is a critical preprocessing step that reduces the complexity of subsequent eigenvalue algorithms from $O(n^3)$ to $O(n^2)$.
* **Jacobi Eigenvalue Algorithm:** Computes all eigenvalues and eigenvectors for symmetric matrices. It applies successive Givens rotations to systematically annihilate the largest off-diagonal elements. The matrix converges to a diagonal matrix $\Lambda$ containing the eigenvalues, while the accumulated rotation matrix $P$ contains the corresponding orthogonal eigenvectors ($P^T A P = \Lambda$).
* **Power Iteration & Rayleigh Quotient:** An iterative method ($x_{k+1} = \frac{Ax_k}{\|Ax_k\|}$) used to isolate the single dominant eigenvalue and its corresponding eigenvector. The algorithm couples with a Rayleigh Quotient evaluation ($\lambda = \frac{x^T A x}{x^T x}$) to extract the precise eigenvalue from the converged vector. It includes fail-safes to catch infinite sign-flipping oscillations caused by negative dominant eigenvalues.

### 4. Utilities (`Utilities.py`)
A robust set of foundational tools necessary for rigorous algorithmic testing and matrix analysis.

* **Matrix Generators:** Includes dedicated generators for Square, Symmetric, Strictly Diagonally Dominant, and Symmetric Positive-Definite matrices. These are essential for ensuring iterative solvers and specific decompositions (like Cholesky) are validated against mathematically compliant data structures.
* **Echelon Forms:** Standalone implementations for Row Echelon Form (REF) and Reduced Row Echelon Form (RREF). These handle rectangular augmented matrices and are capable of skipping columns to gracefully manage systems with free variables, making them ideal for determining matrix rank and null spaces.
* **Vector Norms:** Custom $p$-norm calculators for convergence thresholding.

---

## Installation

This package is configured with a `pyproject.toml` for standard distribution and installation. It is recommended to install the package in editable mode (`-e`) for continuous development and testing.

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/linalg_engine_project.git](https://github.com/yourusername/linalg_engine_project.git)
   cd linalg_engine_project