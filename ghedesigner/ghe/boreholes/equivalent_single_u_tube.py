from copy import deepcopy
from dataclasses import dataclass
from typing import Self

from numpy import log, sqrt
from scipy.optimize import brentq

from ghedesigner.constants import PI, TWO_PI
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Grout
from ghedesigner.utilities import solve_root

# Temperature for the reporting model's Rb*, in C. At a cold ground temperature the fitted model cannot reach the Rb* of
# some double U-tubes with laminar legs, because the equivalent leg's laminar film and pipe wall already exceed it. The
# model therefore keeps the 20 C it used before Rb* moved to the ground temperature until the equivalent fit is
# reworked.
REPORTING_RB_TEMPERATURE = 20.0


@dataclass(frozen=True)
class EquivalentSingleUTube:
    """Store the equivalent two-leg geometry and fit a single U-tube at the current length."""

    r_in: float
    r_out: float
    borehole_radius: float
    shank_spacing: float

    @classmethod
    def from_volumes(cls, borehole_radius: float, vol_fluid: float, vol_pipe: float) -> Self:
        """Size two legs from fluid and pipe volumes per metre of borehole."""
        r_in = sqrt(vol_fluid / (2 * PI))
        r_out = sqrt((vol_fluid + vol_pipe) / (2 * PI))

        # If the two legs do not fit, enlarge the reporting model's radius. The physical borehole keeps its drilled
        # radius, and short-time responses never use this geometry.
        clearance = 2 * borehole_radius - 4 * r_out
        if clearance <= 0.0:
            borehole_radius -= clearance
            clearance = 2 * borehole_radius / 10
            borehole_radius += clearance
        return cls(r_in, r_out, borehole_radius, clearance / 3)

    def fit(
        self, source: BoreholeHeatExchanger, *, fluid_pipe_resistance: float, pipe_resistance: float
    ) -> SingleUTube:
        """Fit pipe and grout conductivities on a fresh model of the source exchanger."""
        borehole = deepcopy(source.borehole)
        borehole.r_b = self.borehole_radius
        pipe_k = log(self.r_out / self.r_in) / (TWO_PI * 2 * pipe_resistance)
        pipe = Pipe.init_single_u_tube(
            pipe_k, source.pipe.rho_cp, self.r_in * 2, self.r_out * 2, self.shank_spacing, source.pipe.roughness
        )
        grout = Grout(source.grout.k, source.grout.rho_cp)
        tube = SingleUTube(
            source.m_flow_borehole,
            source.fluid,
            borehole,
            pipe,
            grout,
            source.soil,
            rb_temperature=REPORTING_RB_TEMPERATURE,
        )
        self._fit_pipe(tube, fluid_pipe_resistance)
        self._fit_grout(tube, source.calc_effective_borehole_resistance())
        return tube

    @staticmethod
    def _fit_pipe(tube: SingleUTube, target_resistance: float) -> None:
        def residual(pipe_k: float) -> float:
            tube.pipe.k = pipe_k
            tube.init_bhr_borehole()
            return tube.calc_fluid_pipe_resistance() - target_resistance

        initial_k = tube.pipe.k
        tube.pipe.k = solve_root(initial_k, residual, lower=initial_k / 100.0, upper=initial_k * 10.0)
        # Rebuild at the solution in case the last trial used a different conductivity.
        tube.init_bhr_borehole()

    @staticmethod
    def _fit_grout(tube: SingleUTube, target_resistance: float) -> None:
        def residual(grout_k: float) -> float:
            tube.grout.k = grout_k
            tube.init_bhr_borehole()
            return tube.calc_effective_borehole_resistance() - target_resistance

        source_grout_k = tube.grout.k
        lower, upper = 0.01, 7.0
        # Numerical search limit for the synthetic grout, in W/(m.K).
        max_upper = 1e6
        f_lower, f_upper = residual(lower), residual(upper)
        while f_lower * f_upper > 0:
            if upper >= max_upper:
                raise ValueError(
                    f"Cannot bracket the equivalent grout conductivity for a target borehole resistance of "
                    f"{target_resistance:.6g} m.K/W over 0.01 to {upper:g} W/(m.K) "
                    f"(source grout conductivity {source_grout_k:g} W/(m.K))."
                )
            lower, f_lower = upper, f_upper
            upper = min(2 * upper, max_upper)
            f_upper = residual(upper)

        tube.grout.k = brentq(residual, lower, upper, xtol=1e-6, rtol=1e-6)
        tube.init_bhr_borehole()
