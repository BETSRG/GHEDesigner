from math import sqrt
from typing import cast

from bhr.borehole import Borehole as BHRBorehole
from bhr.single_u_borehole import SingleUBorehole as BHRSingleUBorehole
from pygfunction.boreholes import Borehole

from ghedesigner.constants import TWO_PI
from ghedesigner.enums import BHType
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class SingleUTube(BoreholeHeatExchanger):
    def __init__(
        self,
        m_flow_borehole: float,
        fluid: Fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
        *,
        rb_temperature: float | None = None,
    ) -> None:
        super().__init__(m_flow_borehole, fluid, borehole, pipe, grout, soil)
        self.R_fp = 0.0
        # Only the equivalent single U-tube for reporting sets this; physical boreholes use the ground temperature.
        self._rb_temperature = rb_temperature

        # Ensure r_in and r_out are floats rather than list[float]
        if not isinstance(pipe.r_out, float) or not isinstance(pipe.r_in, float):
            raise TypeError("pipe r_in and r_out must be floats")
        if pipe.type != BHType.SINGLEUTUBE:
            raise ValueError(f"SingleUTube requires a single-U pipe, got {pipe.type.name}.")

        self.init_bhr_borehole()

        self._sts_solver = RadialShortTimeSolver(
            self, sqrt(2) * pipe.r_out, pipe.r_out - pipe.r_in, TWO_PI * pipe.r_in**2
        )

    def _film_resistance(self) -> float:
        # The two legs transfer heat through parallel fluid films.
        return self.bhr_borehole.calc_fluid_resist(self.m_flow_borehole, self.soil.ugt) / 2

    def _make_bhr_borehole(self) -> BHRBorehole:
        r_out = cast(float, self.pipe.r_out)
        r_in = cast(float, self.pipe.r_in)
        model = BHRBorehole()
        model.init_single_u_borehole(
            borehole_diameter=self.borehole.r_b * 2,
            pipe_outer_diameter=(2.0 * r_out),
            pipe_dimension_ratio=(2.0 * r_out) / (r_out - r_in),
            length=self.borehole.H,
            shank_space=(self.pipe.s / 2.0 + r_out),
            pipe_conductivity=self.pipe.k,
            grout_conductivity=self.grout.k,
            soil_conductivity=self.soil.k,
            boundary_condition="UNIFORM_BOREHOLE_WALL_TEMP",
            fluid=self.fluid.scp_fluid,
        )
        return model

    def calc_fluid_pipe_resistance(self) -> float:
        self.R_fp = self.bhr_borehole.calc_fluid_pipe_resist(self.m_flow_borehole, self.soil.ugt)
        return self.R_fp

    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Use BHResist to calculate loss through both legs of the U-tube."""
        bhr_borehole = cast(BHRSingleUBorehole, self.bhr_borehole._bh)
        return bhr_borehole.pressure_loss(mass_flow_rate, temperature)

    def to_single(self):
        return self

    @classmethod
    def as_dict(cls) -> dict:
        return {"type": str(cls)}
