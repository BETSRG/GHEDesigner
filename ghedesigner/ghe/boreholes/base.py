from abc import abstractmethod

from bhr.borehole import Borehole as BHRBorehole
from pygfunction.boreholes import Borehole

from ghedesigner.constants import PI, TWO_PI
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class GHEDesignerBoreholeBase:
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
    def calc_effective_borehole_resistance(self) -> float:
        pass

    @abstractmethod
    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Return pressure loss through one complete borehole flow path in Pa."""

    @staticmethod
    def compute_fluid_resistance(h_conv: float, radius: float) -> float:
        return 1 / (h_conv * TWO_PI * radius)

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
