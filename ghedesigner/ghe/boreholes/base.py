from abc import abstractmethod
from math import ceil, exp

import numpy as np
import pygsts
from bhtypes import Borehole as BHTBorehole
from bhtypes import BoreholeHeatExchanger
from bhtypes import Grout as BHTGrout
from bhtypes import Soil as BHTSoil
from pygfunction.boreholes import Borehole
from scipy.interpolate import interp1d

from ghedesigner.constants import PI, SEC_IN_HR, TWO_PI
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil

# Short-time-step (STS) g-functions: pygsts' Xu & Spitler finite volumes, at the end of every 2 minute step
STS_TIME_STEP = 120.0  # [s]
STS_NUM_POINTS = 30  # points kept, evenly spaced in ln(t/t_s)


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

        # short-time-step g-functions, filled by calc_sts_g_functions
        self.lntts = np.array([], dtype=np.double)
        self.g = np.array([], dtype=np.double)
        self.g_bhw = np.array([], dtype=np.double)
        self.g_sts: interp1d | None = None

    @abstractmethod
    def calc_effective_borehole_resistance(self) -> float:
        pass

    @abstractmethod
    def calc_sts_convective_resistance(self) -> float:
        """Convective resistance of the fluid films facing the ground [m.K/W], for the STS convection layer."""

    @abstractmethod
    def bhtypes_pipe(self):
        """The pipe as a bhtypes ``SingleUTube``, ``DoubleUTube`` or ``Coaxial``."""

    @abstractmethod
    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Return pressure loss through one complete borehole flow path in Pa."""

    @property
    def t_s(self) -> float:
        """Eskilson's time scale, ``H^2 / (9 alpha)`` [s]."""
        return self.borehole.H**2 / (9 * self.soil.alpha)

    def as_bhtypes(self) -> BoreholeHeatExchanger:
        """This borehole heat exchanger as a bhtypes ``BoreholeHeatExchanger``, the input pygsts takes."""
        return BoreholeHeatExchanger(
            BHTBorehole(length_m=self.borehole.H, diameter_m=2.0 * self.borehole.r_b),
            self.bhtypes_pipe(),
            BHTGrout(self.grout.k, self.grout.rho_cp),
            BHTSoil(self.soil.k, self.soil.rho_cp),
        )

    def calc_sts_g_functions(self) -> tuple:
        """Short-time-step g-functions ``(lntts, g)`` from pygsts, for this heat exchanger's own geometry.

        pygsts solves Xu & Spitler's radial model at the end of every ``STS_TIME_STEP``, up to the later of
        49 h and ``ln(t/t_s) = -8.6`` (or pygsts' range end, if earlier). It is given this borehole's own
        ``R_b*`` and convective resistance, so the ``R_b*`` subtracted from ``g`` is the one the simulation
        adds back. Two responses are kept, resampled to ``STS_NUM_POINTS`` evenly spaced in ``ln(t/t_s)``:

        - ``g``: the fluid response less ``R_b*`` (Yavuzturk & Spitler 1999);
        - ``g_bhw``: the borehole-wall response, no resistance subtracted (Mitchell 2019, Sec. 3.3.5).
        """
        bhe = self.as_bhtypes()
        end_time = max(self.t_s * exp(-8.6), 49.0 * SEC_IN_HR)
        final_time = min(STS_TIME_STEP * ceil(end_time / STS_TIME_STEP), pygsts.sts_end_time(bhe))
        options = {
            "fluid_temperature_c": self.fluid.temperature,
            "method": pygsts.xu_spitler.FiniteVolume(time_step_s=STS_TIME_STEP, final_time_s=final_time),
            "resistance": _FixedResistance(
                self.calc_effective_borehole_resistance(), self.calc_sts_convective_resistance()
            ),
        }
        lntts, g = pygsts.sts_g_function(bhe, self.fluid.scp_fluid, self.m_flow_borehole, **options)
        _, g_bhw = pygsts.sts_g_function(
            bhe, self.fluid.scp_fluid, self.m_flow_borehole, response="borehole_wall", **options
        )

        self.lntts = np.linspace(lntts[0], lntts[-1], STS_NUM_POINTS)
        self.g = np.interp(self.lntts, lntts, g)
        self.g_bhw = np.interp(self.lntts, lntts, g_bhw)
        self.g_sts = interp1d(self.lntts, self.g)

        return self.lntts, self.g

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


class _FixedResistance:
    """A pygsts resistance model returning a borehole's own R_b* and convective resistance."""

    source = "ghedesigner"

    def __init__(self, resist_bh_effective: float, resist_conv: float) -> None:
        self._resist_bh_effective = resist_bh_effective
        self._resist_conv = resist_conv

    def effective(self, _m_flow: float, _temperature: float) -> float:
        return self._resist_bh_effective

    def convective(self, _m_flow: float, _temperature: float) -> float:
        return self._resist_conv
