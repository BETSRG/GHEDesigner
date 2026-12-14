from typing import cast

from bhr.borehole import Borehole as BHRBorehole
from bhr.single_u_borehole import SingleUBorehole as BHRSingleUBorehole
from bhtypes import SingleUTube as BHTSingleUTube
from bhtypes import Tube
from pygfunction.boreholes import Borehole

from ghedesigner.ghe.boreholes.base import GHEDesignerBoreholeBase
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class SingleUTube(GHEDesignerBoreholeBase):
    def __init__(
        self,
        m_flow_borehole: float,
        fluid: Fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
    ) -> None:
        GHEDesignerBoreholeBase.__init__(self, m_flow_borehole, fluid, borehole, pipe, grout, soil)
        self.R_fp = 0.0

        self.bhr_borehole = BHRBorehole()

        # Ensure r_in and r_out are floats rather than list[float]
        if not isinstance(pipe.r_out, float) or not isinstance(pipe.r_in, float):
            raise TypeError("pipe r_in and r_out must be floats")

        self.init_bhr_borehole()

        # fluid temperature at which R_b* is evaluated
        self.init_temp = 20

    def init_bhr_borehole(self) -> None:
        """(Re)build the bhr borehole from the current geometry and conductivities.

        bhr copies these values when the borehole is initialized, so this must be called
        again whenever ``pipe.k`` or ``grout.k`` changes, or bhr keeps using the old values.
        """
        r_out = cast(float, self.pipe.r_out)
        r_in = cast(float, self.pipe.r_in)
        self.bhr_borehole.init_single_u_borehole(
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

    def calc_fluid_pipe_resistance(self) -> float:
        self.R_fp = self.bhr_borehole.calc_fluid_pipe_resist(self.m_flow_borehole, self.soil.ugt)
        return self.R_fp

    def calc_effective_borehole_resistance(self) -> float:
        # resist_bh_effective = self.bhr_borehole.calc_bh_resist(self.m_flow_borehole, self.soil.ugt)
        resist_bh_effective = self.bhr_borehole.calc_bh_resist(self.m_flow_borehole, self.init_temp)  # change by NB
        return resist_bh_effective

    def calc_sts_convective_resistance(self) -> float:
        """One leg's fluid film, the two legs in parallel."""
        return self.bhr_borehole.calc_fluid_resist(self.m_flow_borehole, self.soil.ugt) / 2.0

    def bhtypes_pipe(self) -> BHTSingleUTube:
        tube = Tube(
            inner_diameter_m=2.0 * cast(float, self.pipe.r_in),
            outer_diameter_m=2.0 * cast(float, self.pipe.r_out),
            thermal_conductivity_w_per_m_k=self.pipe.k,
            volumetric_heat_capacity_j_per_m3_k=self.pipe.rho_cp,
            roughness_m=self.pipe.roughness,
        )
        return BHTSingleUTube(tube, shank_spacing_m=self.pipe.s)

    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Use BHResist to calculate loss through both legs of the U-tube."""
        bhr_borehole = cast(BHRSingleUBorehole, self.bhr_borehole._bh)
        return bhr_borehole.pressure_loss(mass_flow_rate, temperature)

    def as_dict(self) -> dict:
        return {"type": str(self.__class__)}
