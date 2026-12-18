from abc import ABC, abstractmethod
from math import sqrt

from bhr.borehole import Borehole as BHRBorehole
from pygfunction.boreholes import Borehole

from ghedesigner.constants import PI, TWO_PI
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver, STSResponse
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class BoreholeHeatExchanger(ABC):
    """Common resistance model and short-time response for a physical borehole."""

    _sts_solver: RadialShortTimeSolver

    def __init__(
        self,
        m_flow_borehole: float,
        fluid: Fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
    ) -> None:
        self.m_flow_borehole = m_flow_borehole
        self.pipe = pipe
        self.soil = soil
        self.grout = grout
        self.fluid = fluid
        self.borehole = borehole

    @abstractmethod
    def _make_bhr_borehole(self) -> BHRBorehole:
        """Build the resistance model from the current geometry and materials."""

    def init_bhr_borehole(self) -> None:
        self._bhr_borehole = self._make_bhr_borehole()
        self._bhr_height = self.borehole.H

    @property
    def bhr_borehole(self) -> BHRBorehole:
        # BHResist copies the length at initialization. Sizing changes H in place.
        if self._bhr_height != self.borehole.H:
            self.init_bhr_borehole()
        return self._bhr_borehole

    def u_tube_mass_flow_rate(self) -> float:
        """Return the mass flow rate through one U-tube in kg/s."""
        return self.m_flow_borehole

    def _init_single_u_grid(self, r_in: float, r_out: float, *, borehole_radius: float | None = None) -> None:
        self._sts_solver = RadialShortTimeSolver(
            self, sqrt(2) * r_out, r_out - r_in, TWO_PI * r_in**2, borehole_radius=borehole_radius
        )

    @abstractmethod
    def _film_resistance(self) -> float:
        """Effective resistance of the fluid film facing the ground, in m.K/W."""

    def compute_sts_response(self, final_time: float | None = None) -> STSResponse:
        """Compute a short-time response for the current borehole length."""
        return self._sts_solver.solve(
            self, self.calc_effective_borehole_resistance(), self._film_resistance(), final_time
        )

    @abstractmethod
    def calc_effective_borehole_resistance(self) -> float:
        pass

    @abstractmethod
    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Return pressure loss through one complete borehole flow path in Pa."""

    @staticmethod
    def compute_reynolds(m_flow_pipe: float, r_in: float, fluid: Fluid) -> float:
        # Hydraulic diameter
        dia_hydraulic = 2.0 * r_in
        # Fluid velocity
        vol_flow_rate = m_flow_pipe / fluid.rho
        area_cr_inner = PI * r_in**2
        velocity = vol_flow_rate / area_cr_inner
        # Reynolds number
        return fluid.rho * velocity * dia_hydraulic / fluid.mu
