import numpy as np
from pygfunction.boreholes import Borehole

from ghedesigner.enums import BHType
from ghedesigner.ghe.boreholes.base import GHEDesignerBoreholeBase
from ghedesigner.ghe.helical_g_curve import HelicalGCurve
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class HelicalCoil(GHEDesignerBoreholeBase):
    """
    Shallow helical coil ground heat exchanger.

    The coil-to-ground thermal behavior is entirely user supplied: a constant effective borehole thermal resistance
    R_b* (m-K/W per metre of active length) relating the mean fluid temperature to the borehole wall temperature, and
    an externally computed (e.g. COMSOL) single-coil g-function that covers both short and long time steps. No
    short-time-step radial model is used.
    """

    def __init__(
        self,
        m_flow_borehole: float,
        fluid: Fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
    ) -> None:
        super().__init__(m_flow_borehole, fluid, borehole, pipe, grout, soil)
        if pipe.type != BHType.HELICAL or pipe.rb_star is None or pipe.helical_g is None:
            raise ValueError("A helical coil requires a helical pipe with an effective resistance and a g-function")
        self.rb_star: float = pipe.rb_star
        self.g_curve: HelicalGCurve = pipe.helical_g

    @property
    def t_s(self) -> float:
        """Characteristic time (s) for the current active length."""
        return self.borehole.H**2 / (9.0 * self.soil.alpha)

    @property
    def lntts(self) -> np.ndarray:
        return self.g_curve.log_time

    @property
    def g(self) -> np.ndarray:
        return self.g_curve.g

    @property
    def g_bhw(self) -> np.ndarray:
        # The supplied g-function is already borehole-wall referenced
        return self.g_curve.g

    def calc_sts_g_functions(self, final_time=None) -> tuple:  # noqa: ARG002
        # The external g-function already covers the short time steps
        return self.lntts, self.g

    def calc_effective_borehole_resistance(self) -> float:
        return self.rb_star

    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        raise NotImplementedError("Pressure loss is not yet available for helical coils")

    def to_single(self):
        return self

    def as_dict(self) -> dict:
        return {
            "type": str(self.__class__),
            "effective_borehole_thermal_resistance": {"value": self.rb_star, "units": "m-K/W"},
            "g_function_source": "external single-coil g-function",
            "g_function_reference_length": {"value": self.g_curve.length_m, "units": "m"},
        }
