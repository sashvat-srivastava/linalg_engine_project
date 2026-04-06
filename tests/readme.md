# linalg_engine Test Suite

This directory contains the automated testing suite for the `linalg_engine` package. These tests validate mathematical accuracy, dimensional consistency, and exception handling against NumPy's native functions.

## Prerequisites

Before running the tests, ensure your environment is set up correctly.

1. Install pytest:
    pip install pytest

2. Install the package (Editable Mode):
    Navigate to the root directory of the project (`linalg_engine_project/`) and run:
    pip install -e .

## Running the Tests

CRITICAL: All test commands must be executed from the root directory (`linalg_engine_project/`), not from inside the `tests/` folder.

Standard Run:
    pytest tests/

Verbose Run (Recommended):
Displays a line-by-line breakdown of every test executed.
    pytest tests/ -v

## Interpreting the Results

When you execute the tests in verbose mode (`-v`), `pytest` will output a list of functions followed by a status indicator.

### Green PASSED
* What it means: The custom algorithm's output matched NumPy's output perfectly within the defined floating-point tolerance (typically `1e-8` or `1e-10`), or the expected error was successfully caught.
* Action: None. The logic is mathematically sound.

### Red FAILED
* What it means: There is a discrepancy between your solver and the expected result. `pytest` will print a detailed traceback.
* Common Causes:
    * AssertionError (Mismatched Values): The mathematical output is incorrect. Check your algorithm's core logic.
    * AssertionError (Shape Mismatch): The numbers are correct, but the array dimensions differ (e.g., `(n,)` vs `(n, 1)`). Ensure outputs are flattened or reshaped appropriately in the test file.
    * Unexpected Exceptions: The code crashed before completing (e.g., `ZeroDivisionError` or `IndexError`). Look at the specific line number in the traceback to find the bug.

### Yellow WARNINGS
* What it means: The test passed, but Python flagged a potential issue during execution.
* Common Causes: In numerical linear algebra, this usually means an iterative solver hit its `max_iter` limit without converging, triggering a `RuntimeWarning`. Check if the input matrix meets the mathematical requirements for convergence (e.g., strictly diagonally dominant for Gauss-Seidel).

## Troubleshooting

Error: ModuleNotFoundError: No module named 'linalg_engine'
* Cause: The Python interpreter running `pytest` is not aware of the current directory, or you are running the command from inside the `tests/` folder.
* Solution: Force Python to recognize the current path by running the tests as a module from the project root:
    python -m pytest tests/ -v