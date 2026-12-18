from typing import cast

from bhr.borehole import Borehole as BHRBorehole
from bhr.double_u_borehole import DoubleUTube as BHRDoubleUTube
from bhr.pipe import Pipe as BHRPipe
from pygfunction.boreholes import Borehole

from ghedesigner.constants import PI
from ghedesigner.enums import DoubleUTubeConnType
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.equivalent_single_u_tube import EquivalentSingleUTube
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class DoubleUTube(BoreholeHeatExchanger):
    def __init__(
        self,
        m_flow_borehole: float,
        fluid: Fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
        config=DoubleUTubeConnType.PARALLEL,
    ) -> None:
        # Ensure r_in and r_out are floats rather than list[float]
        if not isinstance(pipe.r_out, float) or not isinstance(pipe.r_in, float):
            raise TypeError("pipe r_in and r_out must be floats")

        super().__init__(m_flow_borehole, fluid, borehole, pipe, grout, soil)

        self.R_fp = 0.0
        self.m_flow_pipe = self.calc_mass_flow_pipe(self.m_flow_borehole, config)
        self.flow_config = config
        self.n_pipes = 2

        self.init_bhr_borehole()
        self.calc_fluid_pipe_resistance()

        self._equivalent = EquivalentSingleUTube.from_volumes(borehole.r_b, *self.u_tube_volumes())
        r_in, r_out = self._equivalent.r_in, self._equivalent.r_out
        self._init_single_u_grid(r_in, r_out, borehole_radius=self._equivalent.borehole_radius)
        # The two equivalent legs set the film diameter. Convection per metre is
        # independent of length and pipe conductivity, so no conductivity fit is needed.
        self._sts_leg = BHRPipe(
            pipe_outer_diameter=2 * r_out,
            pipe_dimension_ratio=2 * r_out / (r_out - r_in),
            pipe_length=borehole.H,
            pipe_conductivity=pipe.k,
            fluid=fluid.scp_fluid,
        )

    @staticmethod
    def calc_mass_flow_pipe(m_flow_borehole: float, config: DoubleUTubeConnType | None = None) -> float:
        if config == DoubleUTubeConnType.SERIES or config is None:
            return m_flow_borehole
        elif config == DoubleUTubeConnType.PARALLEL:
            return m_flow_borehole / 2.0
        else:
            raise ValueError(f"Invalid flow configuration: {config!s}")

    def _film_resistance(self) -> float:
        # Each equivalent leg carries full borehole flow. Their two films transfer heat in parallel.
        return self._sts_leg.calc_conv_resist(self.m_flow_borehole, self.soil.ugt) / 2

    def _make_bhr_borehole(self) -> BHRBorehole:
        r_out = cast(float, self.pipe.r_out)
        r_in = cast(float, self.pipe.r_in)
        model = BHRBorehole()
        model.init_double_u_borehole(
            borehole_diameter=self.borehole.r_b * 2,
            pipe_outer_diameter=2.0 * r_out,
            pipe_dimension_ratio=2.0 * r_out / (r_out - r_in),
            length=self.borehole.H,
            shank_space=self.pipe.s / 2.0 + r_out,
            pipe_conductivity=self.pipe.k,
            grout_conductivity=self.grout.k,
            soil_conductivity=self.soil.k,
            boundary_condition="UNIFORM_BOREHOLE_WALL_TEMP",
            pipe_inlet_arrangement="ADJACENT",
            fluid=self.fluid.scp_fluid,
        )

        return model

    def u_tube_mass_flow_rate(self) -> float:
        """Return the mass flow rate through one U-tube in kg/s: parallel U-tubes split the borehole flow."""
        return self.m_flow_pipe

    def calc_fluid_pipe_resistance(self) -> float:
        self.R_fp = self.bhr_borehole.calc_fluid_pipe_resist(self.m_flow_borehole, self.soil.ugt)
        return self.R_fp

    def calc_effective_borehole_resistance(self) -> float:
        resist_bh_effective = self.bhr_borehole.calc_bh_resist(self.m_flow_borehole, self.soil.ugt)
        return resist_bh_effective

    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Use BHResist for each U-tube path and honor the series/parallel connection."""
        bhr_borehole = cast(BHRDoubleUTube, self.bhr_borehole._bh)
        pipe_flow = self.calc_mass_flow_pipe(mass_flow_rate, self.flow_config)
        pressure_loss = bhr_borehole.pressure_loss(pipe_flow, temperature)
        if self.flow_config == DoubleUTubeConnType.SERIES:
            pressure_loss *= 2.0
        return pressure_loss

    def u_tube_volumes(self) -> tuple[float, float]:
        # Compute volumes for U-tube geometry
        # Effective parameters
        n = self.n_pipes * 2  # Total number of tubes

        # Volumes
        vol_fluid = n * PI * (cast(float, self.pipe.r_in) ** 2)
        vol_pipe = n * PI * (cast(float, self.pipe.r_out) ** 2) - vol_fluid

        return vol_fluid, vol_pipe

    def to_single(self) -> SingleUTube:
        return self._equivalent.fit(
            self, fluid_pipe_resistance=self.R_fp, pipe_resistance=self.bhr_borehole.calc_pipe_cond_resist()
        )

    def as_dict(self) -> dict:
        pipe_flow = self.u_tube_mass_flow_rate()
        reynolds = self.compute_reynolds(pipe_flow, cast(float, self.pipe.r_in), self.fluid)
        return {
            "type": str(self.__class__),
            "flow_config": self.flow_config.name,
            "mass_flow_borehole": {"value": self.m_flow_borehole, "units": "kg/s"},
            "mass_flow_pipe": {"value": pipe_flow, "units": "kg/s"},
            "soil": self.soil.as_dict(),
            "grout": self.grout.as_dict(),
            "pipe": self.pipe.as_dict(),
            "reynolds": {"value": reynolds, "units": ""},
        }
