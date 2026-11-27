import numpy as np

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def fibonacci_spiral(num_points: int, phi_delta: float = 2 * np.pi / PHI) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.integer]],
    np.ndarray[tuple[int], np.dtype[np.integer]],
]:
    index_fib = np.arange(num_points, dtype=float)
    thetas_fib = np.acos(1 - 2 * index_fib / (num_points - 1))
    phis_fib = phi_delta * index_fib

    return thetas_fib, np.pi - np.mod(np.pi - phis_fib, 2 * np.pi)
