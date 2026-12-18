from typing import cast

from bhr.borehole import Borehole as BHRBorehole
from bhr.coaxial_borehole import Coaxial as BHRCoaxial
from bhr.pipe import Pipe as BHRPipe
from pygfunction.boreholes import Borehole

from ghedesigner.constants import PI
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.equivalent_single_u_tube import EquivalentSingleUTube
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


class CoaxialPipe(BoreholeHeatExchanger):
    def __init__(
        self, m_flow_borehole: float, fluid: Fluid, borehole: Borehole, pipe: Pipe, grout: Grout, soil: Soil
    ) -> None:
        super().__init__(m_flow_borehole, fluid, borehole, pipe, grout, soil)

        # Ensure r_in and r_out are list[float] rather than floats
        if not isinstance(pipe.r_out, list) or not isinstance(pipe.r_in, list):
            raise TypeError("pipe r_in and r_out must be list[float]")

        # Unpack the radii to reduce confusion in the future
        # Pipe naming nomenclature
        # <var>_<inner/outer pipe>_<inner/outer surface>
        # e.g. r_in_in is inner radius of the inner pipe
        self.r_inner = cast(tuple[float, float], pipe.r_in)
        self.r_outer = cast(tuple[float, float], pipe.r_out)
        self.r_in_in, self.r_in_out = self.r_inner
        self.r_out_in, self.r_out_out = self.r_outer

        # Store pipe roughness
        self.roughness = self.pipe.roughness

        self.init_bhr_borehole()
        fluid_area, pipe_area = self.concentric_tube_volumes()
        self._equivalent = EquivalentSingleUTube.from_volumes(borehole.r_b, fluid_area, pipe_area)
        r_in, r_out = self._equivalent.r_in, self._equivalent.r_out
        self._init_single_u_grid(r_in, r_out, borehole_radius=self._equivalent.borehole_radius)
        # The two equivalent legs set the film diameter. Convection per metre is
        # independent of length and pipe conductivity, so no conductivity fit is needed.
        self._sts_leg = BHRPipe(
            pipe_outer_diameter=2 * r_out,
            pipe_dimension_ratio=2 * r_out / (r_out - r_in),
            pipe_length=borehole.H,
            pipe_conductivity=self.pipe.k[1],
            fluid=fluid.scp_fluid,
        )

    def _film_resistance(self) -> float:
        # Each equivalent leg carries full borehole flow. Their two films transfer heat in parallel.
        return self._sts_leg.calc_conv_resist(self.m_flow_borehole, self.soil.ugt) / 2

    def _make_bhr_borehole(self) -> BHRBorehole:
        model = BHRBorehole()
        model.init_coaxial_borehole(
            borehole_diameter=self.borehole.r_b * 2,
            outer_pipe_outer_diameter=(2.0 * self.r_out_out),
            outer_pipe_dimension_ratio=(2.0 * self.r_out_out) / (self.r_out_out - self.r_out_in),
            outer_pipe_conductivity=self.pipe.k[1],
            inner_pipe_outer_diameter=(2.0 * self.r_in_out),
            inner_pipe_dimension_ratio=(2.0 * self.r_in_out) / (self.r_in_out - self.r_in_in),
            inner_pipe_conductivity=self.pipe.k[0],
            length=self.borehole.H,
            grout_conductivity=self.grout.k,
            soil_conductivity=self.soil.k,
            boundary_condition="UNIFORM_BOREHOLE_WALL_TEMP",
            fluid=self.fluid.scp_fluid,
        )
        return model

    def calc_effective_borehole_resistance(self) -> float:
        resist_bh_effective = self.bhr_borehole.calc_bh_resist(self.m_flow_borehole, self.soil.ugt)
        return resist_bh_effective

    def calc_pressure_loss(self, mass_flow_rate: float, temperature: float) -> float:
        """Use BHResist pipe and friction equations for the inner tube and annulus."""
        if mass_flow_rate <= 0.0:
            return 0.0
        bhr_borehole = cast(BHRCoaxial, self.bhr_borehole._bh)
        inner_pressure_loss = bhr_borehole.inner_pipe.pressure_loss(mass_flow_rate, temperature)

        annulus_area = PI * (self.r_out_in**2 - self.r_in_out**2)
        density = bhr_borehole.fluid.density(temperature)
        annulus_velocity = mass_flow_rate / (density * annulus_area)
        annulus_reynolds = bhr_borehole.re_annulus(mass_flow_rate, temperature)
        annulus_friction_factor = bhr_borehole.inner_pipe.friction_factor(annulus_reynolds)
        annulus_pressure_loss = (
            annulus_friction_factor
            * self.borehole.H
            / bhr_borehole.annular_hydraulic_diameter
            * density
            * annulus_velocity**2
            / 2.0
        )
        return inner_pressure_loss + annulus_pressure_loss

    def to_single(self) -> SingleUTube:
        # The outward path runs from the annular fluid through the outer pipe wall.
        model = self.bhr_borehole
        return self._equivalent.fit(
            self,
            fluid_pipe_resistance=model.calc_fluid_pipe_resist(self.m_flow_borehole, self.soil.ugt),
            pipe_resistance=model.calc_pipe_cond_resist(),
        )

    @staticmethod
    def compute_reynolds_concentric(m_flow_pipe: float, r_a_in: float, r_a_out: float, fluid: Fluid) -> float:
        # Hydraulic diameter and radius for concentric tube annulus region
        dia_hydraulic = 2 * (r_a_out - r_a_in)
        # r_h = dia_hydraulic / 2
        # Cross-sectional area of the annulus region
        area_cr_annular = PI * ((r_a_out**2) - (r_a_in**2))
        # Volume flow rate
        vol_flow_rate = m_flow_pipe / fluid.rho
        # Average velocity
        velocity = vol_flow_rate / area_cr_annular
        # Reynolds number
        return fluid.rho * velocity * dia_hydraulic / fluid.mu

    def as_dict(self) -> dict:
        reynold_no = self.compute_reynolds_concentric(self.m_flow_borehole, self.r_in_out, self.r_out_in, self.fluid)
        blob = {
            "type": str(self.__class__),
            "mass_flow_borehole": {"value": self.m_flow_borehole, "units": "kg/s"},
            "mass_flow_pipe": {"value": self.m_flow_borehole, "units": "kg/s"},
            "soil": self.soil.as_dict(),
            "grout": self.grout.as_dict(),
            "pipe": self.pipe.as_dict(),
            "reynolds": {"value": reynold_no, "units": ""},
        }
        return blob

    def concentric_tube_volumes(self) -> tuple[float, float]:
        # Compute volumes for concentric ghe geometry
        vol_fluid = PI * ((self.r_in_in**2) + (self.r_out_in**2) - (self.r_in_out**2))
        vol_pipe = PI * ((self.r_in_out**2) - (self.r_in_in**2) + (self.r_out_out**2) - (self.r_out_in**2))
        return vol_fluid, vol_pipe
