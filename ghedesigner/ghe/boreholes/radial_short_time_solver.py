from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, auto
from math import exp, inf, isclose, log, pi
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg.lapack import dgtsv

from ghedesigner.constants import SEC_IN_HR, TWO_PI

if TYPE_CHECKING:
    from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger


# A nearly zero resistance makes the pipe and grout conductances large enough
# to lose the transient term in the radial equations. This is a numerical limit in m·K/W.
_MIN_PIPE_GROUT_RESISTANCE = 1e-8


@dataclass(frozen=True, eq=False)
class STSResponse:
    """Fluid and borehole-wall g-functions sampled at ln(t/t_s) for one solve."""

    lntts: np.ndarray
    g: np.ndarray
    g_bhw: np.ndarray
    g_sts: interp1d  # Fluid g-function interpolator over lntts
    t_s: float  # Characteristic time in seconds

    def __post_init__(self) -> None:
        # Freezing the dataclass alone leaves the samples and interp1d's copies writable.
        for samples in (self.lntts, self.g, self.g_bhw, self.g_sts.x, self.g_sts.y):
            samples.setflags(write=False)


class CellProps(IntEnum):
    R_IN = 0
    R_CENTER = auto()
    R_OUT = auto()
    K = auto()
    RHO_CP = auto()
    TEMP = auto()
    VOL = auto()


class RadialShortTimeSolver:
    """Xu-Spitler radial grid and short-time response for one borehole cross section."""

    def __init__(
        self,
        bhe: BoreholeHeatExchanger,
        tube_radius: float,
        wall_thickness: float,
        fluid_area: float,
    ) -> None:
        self.r_borehole = bhe.borehole.r_b
        if isclose(tube_radius, self.r_borehole, rel_tol=1e-12):
            tube_radius = self.r_borehole
        elif tube_radius > self.r_borehole:
            raise ValueError("The pipe cross section exceeds the drilled borehole area.")
        self.fluid_area = fluid_area
        self.num_fluid_cells = 3
        self.num_conv_cells = 1
        self.num_pipe_cells = 4
        self.num_grout_cells = 27 if tube_radius < self.r_borehole else 0
        self.num_soil_cells = 500

        self.num_cells = sum(
            (self.num_fluid_cells, self.num_conv_cells, self.num_pipe_cells, self.num_grout_cells, self.num_soil_cells)
        )
        self.bh_wall_idx = sum((self.num_fluid_cells, self.num_conv_cells, self.num_pipe_cells, self.num_grout_cells))

        # far-field radius is set to 10m
        self.r_far_field = 10

        self.r_out_tube = tube_radius
        self.t_pipe_wall_effective = wall_thickness
        self.r_in_tube = self.r_out_tube - self.t_pipe_wall_effective

        # r_convection is set to r_in_tube - 1/4 * t_p
        self.r_convection = self.r_in_tube - self.t_pipe_wall_effective / 4.0

        # r_fluid is set to r_in_convection - 3/4 * t_p
        self.r_fluid = max(0.0, self.r_convection - (3.0 / 4.0 * self.t_pipe_wall_effective))

        # Thicknesses of the grid regions
        self.thickness_soil_cell = (self.r_far_field - self.r_borehole) / self.num_soil_cells
        self.thickness_grout_cell = (
            (self.r_borehole - self.r_out_tube) / self.num_grout_cells if self.num_grout_cells else 0.0
        )
        self.thickness_pipe_cell = (self.r_out_tube - self.r_in_tube) / self.num_pipe_cells
        self.thickness_conv_cell = (self.r_in_tube - self.r_convection) / self.num_conv_cells
        self.thickness_fluid_cell = (self.r_convection - self.r_fluid) / self.num_fluid_cells

        self.init_temp = 20

    def fill_radial_cells(self, bhe: BoreholeHeatExchanger, resist_f_effective, resist_pg_effective):
        radial_cells = np.zeros(shape=(len(CellProps), self.num_cells), dtype=np.double)

        cell_summation = 0

        def fill_single_cell(inner_radius, thickness, conductivity, rho_cp):
            center_radius = inner_radius + thickness / 2.0
            outer_radius = inner_radius + thickness
            volume = pi * (outer_radius**2 - inner_radius**2)
            return np.array(
                [inner_radius, center_radius, outer_radius, conductivity, rho_cp, self.init_temp, volume],
                dtype=np.double,
            )

        # load fluid cells
        # The equivalent thermal mass of the fluid can be calculated from
        # equation (2)
        # pi (r_in_conv ** 2 - r_f **2) C_eq_f = fluid_area * C_f
        rho_cp_eq_fluid = self.fluid_area / pi * bhe.fluid.rho_cp
        rho_cp_eq_fluid /= (self.r_convection**2) - (self.r_fluid**2)
        conductivity_fluid = 200
        for idx in range(cell_summation, self.num_fluid_cells + cell_summation):
            inner_radius_fluid_cell = self.r_fluid + idx * self.thickness_fluid_cell
            radial_cells[:, idx] = fill_single_cell(
                inner_radius_fluid_cell, self.thickness_fluid_cell, conductivity_fluid, rho_cp_eq_fluid
            )

        cell_summation += self.num_fluid_cells

        # load convection cells
        conductivity_conv = log(self.r_in_tube / self.r_convection) / (TWO_PI * resist_f_effective)
        rho_cp_conv = 1.0
        for j, idx in enumerate(range(cell_summation, self.num_conv_cells + cell_summation)):
            inner_radius_conv_cell = self.r_convection + j * self.thickness_conv_cell
            radial_cells[:, idx] = fill_single_cell(
                inner_radius_conv_cell, self.thickness_conv_cell, conductivity_conv, rho_cp_conv
            )

        cell_summation += self.num_conv_cells

        # load pipe cells
        conductivity_pipe_grout = log(self.r_borehole / self.r_in_tube) / (TWO_PI * resist_pg_effective)
        rho_cp_pipe = bhe.pipe.rho_cp
        for j, idx in enumerate(range(cell_summation, self.num_pipe_cells + cell_summation)):
            inner_radius_pipe_cell = self.r_in_tube + j * self.thickness_pipe_cell
            radial_cells[:, idx] = fill_single_cell(
                inner_radius_pipe_cell, self.thickness_pipe_cell, conductivity_pipe_grout, rho_cp_pipe
            )

        cell_summation += self.num_pipe_cells

        # load grout cells
        rho_cp_grout = bhe.grout.rho_cp
        for j, idx in enumerate(range(cell_summation, self.num_grout_cells + cell_summation)):
            inner_radius_grout_cell = self.r_out_tube + j * self.thickness_grout_cell
            radial_cells[:, idx] = fill_single_cell(
                inner_radius_grout_cell, self.thickness_grout_cell, conductivity_pipe_grout, rho_cp_grout
            )

        cell_summation += self.num_grout_cells

        # load soil cells
        conductivity_soil = bhe.soil.k
        rho_cp_soil = bhe.soil.rho_cp
        for j, idx in enumerate(range(cell_summation, self.num_soil_cells + cell_summation)):
            inner_radius_soil_cell = self.r_borehole + j * self.thickness_soil_cell
            radial_cells[:, idx] = fill_single_cell(
                inner_radius_soil_cell, self.thickness_soil_cell, conductivity_soil, rho_cp_soil
            )

        cell_summation += self.num_soil_cells

        return radial_cells

    def solve(
        self,
        bhe: BoreholeHeatExchanger,
        resist_bh_effective: float,
        resist_f_effective: float,
        final_time: float | None = None,
    ) -> STSResponse:
        if not (
            0 < resist_f_effective < resist_bh_effective < inf
            and resist_bh_effective - resist_f_effective > _MIN_PIPE_GROUT_RESISTANCE
        ):
            raise ValueError(
                f"Cannot compute STS for {bhe.pipe.type.name} at {bhe.borehole.H:g} m. "
                "Resistances must be finite and satisfy 0 < Rfilm < Rb* "
                f"with Rb* - Rfilm > {_MIN_PIPE_GROUT_RESISTANCE:g} m·K/W. "
                f"Got Rfilm={resist_f_effective} m·K/W and Rb*={resist_bh_effective} m·K/W."
            )

        two_pi_k = TWO_PI * bhe.soil.k
        t_s = bhe.borehole.H**2 / (9 * bhe.soil.alpha)
        if final_time is None:
            final_time = max(t_s * exp(-8.6), 49.0 * SEC_IN_HR)
        if not 0 < final_time < inf:
            raise ValueError(f"STS final_time must be finite and positive in seconds, got {final_time}.")

        # effective combined pipe-grout resistance. assumes Rees 2016, eq. 3.6 applies
        resist_pg_effective = resist_bh_effective - resist_f_effective

        radial_cells = self.fill_radial_cells(bhe, resist_f_effective, resist_pg_effective)

        # The borehole wall is the face between the outermost borehole cell and the first soil cell. Its temperature
        # follows from the two cell-center temperatures, weighted by the half-cell conductances on either side
        # (the same conductances that couple the two cells in the solver).
        inside_idx = self.bh_wall_idx - 1
        soil_idx = self.bh_wall_idx
        conductance_inside = (
            TWO_PI
            * radial_cells[CellProps.K, inside_idx]
            / log(self.r_borehole / radial_cells[CellProps.R_CENTER, inside_idx])
        )
        conductance_soil = (
            TWO_PI
            * radial_cells[CellProps.K, soil_idx]
            / log(radial_cells[CellProps.R_CENTER, soil_idx] / self.r_borehole)
        )
        weight_inside = conductance_inside / (conductance_inside + conductance_soil)

        g = []
        g_bhw = []
        lntts = []

        _dl = np.zeros(self.num_cells - 1)
        _d = np.zeros(self.num_cells)
        _du = np.zeros(self.num_cells - 1)
        _b = np.zeros(self.num_cells)

        heat_flux = 1.0
        init_temp = self.init_temp

        # time is the end of the current step: the values computed in a step belong to the end of that step
        time_step = 120
        time = 0.0

        _fe_1 = np.zeros(shape=(self.num_cells - 2), dtype=np.double)
        _fe_2 = np.zeros_like(_fe_1)
        _ae = np.zeros_like(_fe_2)
        _fw_1 = np.zeros_like(_ae)
        _fw_2 = np.zeros_like(_fw_1)
        _aw = np.zeros_like(_fw_2)
        _ad = np.zeros_like(_aw)

        _west_cell = radial_cells[:, 0 : self.num_cells - 2]
        _center_cell = radial_cells[:, 1 : self.num_cells - 1]
        _east_cell = radial_cells[:, 2 : self.num_cells - 0]

        fe_1 = log(radial_cells[CellProps.R_OUT, 0] / radial_cells[CellProps.R_CENTER, 0])
        fe_1 /= TWO_PI * radial_cells[CellProps.K, 0]

        fe_2 = log(radial_cells[CellProps.R_CENTER, 1] / radial_cells[CellProps.R_IN, 1])
        fe_2 /= TWO_PI * radial_cells[CellProps.K, 1]

        ae = 1 / (fe_1 + fe_2)
        ad = radial_cells[CellProps.RHO_CP, 0] * radial_cells[CellProps.VOL, 0] / time_step
        _d[0] = -ae / ad - 1
        _du[0] = ae / ad

        def fill_f1(fx_1, cell):
            fx_1[:] = np.log(cell[CellProps.R_OUT, :] / cell[CellProps.R_CENTER, :]) / (TWO_PI * cell[CellProps.K, :])

        def fill_f2(fx_2, cell):
            fx_2[:] = np.log(cell[CellProps.R_CENTER, :] / cell[CellProps.R_IN, :]) / (TWO_PI * cell[CellProps.K, :])

        fill_f1(_fe_1, _center_cell)
        fill_f2(_fe_2, _east_cell)
        _ae[:] = 1.0 / (_fe_1 + _fe_2)

        fill_f1(_fw_1, _west_cell)
        fill_f2(_fw_2, _center_cell)
        _aw[:] = -1.0 / (_fw_1 + _fw_2)

        _ad[:] = _center_cell[CellProps.RHO_CP, :] * _center_cell[CellProps.VOL, :] / time_step
        _dl[0 : self.num_cells - 2] = -_aw / _ad
        _d[1 : self.num_cells - 1] = _aw / _ad - _ae / _ad - 1.0
        _du[1 : self.num_cells - 1] = _ae / _ad

        while True:
            time += time_step

            # For the idx == 0 case:

            _b[0] = -radial_cells[CellProps.TEMP, 0] - heat_flux / ad

            # For the idx == n-1 case

            _dl[self.num_cells - 2] = 0.0
            _d[self.num_cells - 1] = 1.0
            _b[self.num_cells - 1] = radial_cells[CellProps.TEMP, self.num_cells - 1]

            # Now handle the 1 to n-2 cases with numpy slicing and vectorization
            _b[1 : self.num_cells - 1] = -radial_cells[CellProps.TEMP, 1 : self.num_cells - 1]

            _, _, _, temperatures, info = dgtsv(_dl, _d, _du, _b, overwrite_b=1)
            if info != 0:
                raise ValueError(
                    f"STS solve failed for {bhe.pipe.type.name} at {bhe.borehole.H:g} m "
                    f"after {time:g} s (LAPACK dgtsv info={info})."
                )
            radial_cells[CellProps.TEMP, :] = temperatures

            # compute standard g-functions
            g.append(two_pi_k * ((radial_cells[CellProps.TEMP, 0] - init_temp) / heat_flux - resist_bh_effective))

            # compute g-functions at bh wall
            bh_wall_temp = (
                weight_inside * radial_cells[CellProps.TEMP, inside_idx]
                + (1.0 - weight_inside) * radial_cells[CellProps.TEMP, soil_idx]
            )
            g_bhw.append(two_pi_k * ((bh_wall_temp - init_temp) / heat_flux))

            lntts.append(log(time / t_s))

            if time >= final_time:
                break

        # A single time step has no interval to resample.
        if len(lntts) == 1:
            return STSResponse(
                lntts=np.asarray(lntts),
                g=np.asarray(g),
                g_bhw=np.asarray(g_bhw),
                g_sts=interp1d(lntts, g, kind="nearest"),
                t_s=t_s,
            )

        # Resample longer responses on a uniform log-time grid.
        num_intervals = 30
        g_tmp = interp1d(lntts, g)
        uniform_lntts_vals = np.linspace(lntts[0], lntts[-1], num_intervals)
        uniform_g_vals = g_tmp(uniform_lntts_vals)

        g_bhw_tmp = interp1d(lntts, g_bhw)
        uniform_g_bhw_vals = g_bhw_tmp(uniform_lntts_vals)

        return STSResponse(
            lntts=uniform_lntts_vals,
            g=uniform_g_vals,
            g_bhw=uniform_g_bhw_vals,
            g_sts=interp1d(uniform_lntts_vals, uniform_g_vals),
            t_s=t_s,
        )
