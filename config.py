"""Central configuration for Distributed Matrix Multiplication."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Matrix sizes and their recommended square block sizes.
MATRIX_BLOCK_SIZES = {
    50: 10,
    100: 25,
    250: 25,
    500: 50,
    1000: 100,
}

# One process is useful as an MPI baseline; four is the default demonstration.
PROCESS_OPTIONS = (1, 2, 4, 8)
DEFAULT_PROCESS_COUNT = 4
RANDOM_MIN = 1
RANDOM_MAX = 10  # np.random integers are generated in [min, max).
RANDOM_SEED = None  # None means a fresh random input on every run.

APP_NAME = "Distributed Matrix Multiplication"
APP_VERSION = "1.2.0"
