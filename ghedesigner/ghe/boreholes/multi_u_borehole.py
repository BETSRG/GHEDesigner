from typing import cast

from bhr.borehole import Borehole as BHRBorehole
from bhr.double_u_borehole import DoubleUTube as BHRDoubleUTube
from bhtypes import DoubleUTube as BHTDoubleUTube
from bhtypes import Tube
from pygfunction.boreholes import Borehole

from ghedesigner.enums import DoubleUTubeConnType
from ghedesigner.ghe.boreholes.base import GHEDesignerBoreholeBase
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class GHEDesignerBoreholeWithMultiplePipes(GHEDesignerBoreholeBase):
    @staticmethod
    def calc_mass_flow_pipe(m_flow_borehole: float, config: DoubleUTubeConnType | None = None) -> float:
        if config == DoubleUTubeConnType.SERIES or config is None:
            return m_flow_borehole
        elif config == DoubleUTubeConnType.PARALLEL:
            return m_flow_borehole / 2.0
        else:
            raise ValueError(f"Invalid flow configuration: {config!s}")


class MultipleUTube(GHEDesignerBoreholeWithMultiplePipes):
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
        self.fluid = fluid
        self.m_flow_borehole = m_flow_borehole
        self.m_flow_pipe = self.calc_mass_flow_pipe(self.m_flow_borehole, config)
        self.borehole = borehole
        self.pipe = pipe
        self.soil = soil
        self.grout = grout
        self.flow_config = config
        self.bhr_borehole = BHRBorehole()
        self.n_pipes = 2

        self.bhr_borehole.init_double_u_borehole(
            borehole_diameter=borehole.r_b * 2,
            pipe_outer_diameter=(2.0 * pipe.r_out),
            pipe_dimension_ratio=(2.0 * pipe.r_out) / (pipe.r_out - pipe.r_in),
            length=borehole.H,
            shank_space=(pipe.s / 2.0 + pipe.r_out),
            pipe_conductivity=pipe.k,
            grout_conductivity=grout.k,
            soil_conductivity=soil.k,
            boundary_condition="UNIFORM_BOREHOLE_WALL_TEMP",
            pipe_inlet_arrangement="ADJACENT",
            fluid=self.fluid.scp_fluid,
        )

        self.calc_fluid_pipe_resistance()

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

    def calc_sts_convective_resistance(self) -> float:
        """One leg's fluid film (bhresist's parallel double U-tube), the four legs in parallel."""
        return self.bhr_borehole.calc_fluid_resist(self.m_flow_borehole, self.soil.ugt) / 4.0

    def bhtypes_pipe(self) -> BHTDoubleUTube:
        tube = Tube(
            inner_diameter_m=2.0 * cast(float, self.pipe.r_in),
            outer_diameter_m=2.0 * cast(float, self.pipe.r_out),
            thermal_conductivity_w_per_m_k=self.pipe.k,
            volumetric_heat_capacity_j_per_m3_k=self.pipe.rho_cp,
            roughness_m=self.pipe.roughness,
        )
        flow = "series" if self.flow_config == DoubleUTubeConnType.SERIES else "parallel"
        return BHTDoubleUTube(tube, shank_spacing_m=self.pipe.s, inlets="adjacent", flow=flow)
