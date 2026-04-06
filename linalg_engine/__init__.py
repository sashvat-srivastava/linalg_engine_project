__version__ = "0.1.0"

# 1. Import all utilities
from .Utilities import (
    random_matrix, 
    random_square_matrix, 
    random_symmetric_matrix,
    random_diag_dom_matrix, 
    random_positive_definite_matrix,
    vector_norm, 
    row_echelon_form, 
    reduced_row_echelon_form, 
    rayleigh_quotient
)

# 2. Expose all solvers at the top level
from .direct_solvers import (
    gaussian_elimination, 
    gauss_jordan_elimination, 
    lu_decomposition, 
    inverse
)

from .iterative_solvers import (
    gauss_seidel, 
    jacobi_iteration
)

from .eigen_math import (
    cholesky, 
    householder_tridiagonalization, 
    jacobi, 
    power_iteration
)