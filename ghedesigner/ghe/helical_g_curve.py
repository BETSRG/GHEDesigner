from dataclasses import dataclass

import numpy as np


@dataclass
class HelicalGCurve:
    """
    An externally computed (e.g. COMSOL) g-function for a single, isolated helical coil ground heat exchanger.

    The g-function is borehole-wall referenced and per metre of active length:
        T_b(t) - T_ug(t) = sum(dq' / (2 pi k_s) * g(ln(t / t_s)))
    with t_s = H^2 / (9 alpha_s) evaluated at ``length_m``.
    """

    log_time: np.ndarray  # ln(t / t_s), strictly increasing
    g: np.ndarray  # g-function values at log_time
    length_m: float  # active length of the helix the curve was computed for (m)

    def __post_init__(self) -> None:
        self.log_time = np.asarray(self.log_time, dtype=float)
        self.g = np.asarray(self.g, dtype=float)
        if self.log_time.ndim != 1 or self.log_time.shape != self.g.shape:
            raise ValueError("Helical g-function log-time and g arrays must be one-dimensional and the same length")
        if self.log_time.size < 2:  # noqa: PLR2004
            raise ValueError("Helical g-function requires at least two points")
        if not np.all(np.diff(self.log_time) > 0.0):
            raise ValueError("Helical g-function log-time values must be strictly increasing")
        if not (np.all(np.isfinite(self.log_time)) and np.all(np.isfinite(self.g))):
            raise ValueError("Helical g-function values must all be finite")
        if self.length_m <= 0.0:
            raise ValueError("Helical g-function length must be positive")

    def check_length(self, length_m: float, rel_tol: float = 1.0e-3) -> None:
        if abs(length_m - self.length_m) > rel_tol * self.length_m:
            raise ValueError(
                f"The helical g-function was computed for a {self.length_m:.4f} m coil, but the active length is "
                f"{length_m:.4f} m. Provide a g-function computed for this length."
            )
