from abc import ABC, abstractmethod

from bhr.borehole import Borehole as BHRBorehole
from pygfunction.boreholes import Borehole

from ghedesigner.constants import PI
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver, STSResponse
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class BoreholeHeatExchanger(ABC):
    """Common resistance model and short-time response for a physical borehole."""

    _sts_solver: RadialShortTimeSolver
    # Temperature for Rb*, in C. None means the undisturbed ground temperature, as for the fluid film.
    _rb_temperature: float | None = None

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

    @abstractmethod
    def _film_resistance(self) -> float:
        """Effective resistance of the fluid film facing the ground, in m.K/W."""

    def compute_sts_response(self, final_time: float | None = None) -> STSResponse:
        """Solve through the first 120-second step ending at or after final_time (positive, finite seconds).

        The default duration depends on the current borehole length. A one-step solve returns one sample.
        """
        return self._sts_solver.solve(
            self, self.calc_effective_borehole_resistance(), self._film_resistance(), final_time
        )

    def calc_effective_borehole_resistance(self) -> float:
        """Return Rb* at the undisturbed ground temperature, the temperature of the fluid film resistance.

        Only the equivalent single U-tube for reporting sets another temperature. Its Rb* and film then differ in
        temperature, so it must not be used for an STS solve.
        """
        temperature = self.soil.ugt if self._rb_temperature is None else self._rb_temperature
        return self.bhr_borehole.calc_bh_resist(self.m_flow_borehole, temperature)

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
