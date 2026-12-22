from inspect import isabstract
from math import pi
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
from bhr.coaxial_borehole import Coaxial as BHRCoaxial
from bhr.double_u_borehole import DoubleUTube as BHRDoubleUTube
from bhr.single_u_borehole import SingleUBorehole as BHRSingleUBorehole

from ghedesigner.enums import BHType, DoubleUTubeConnType
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.double_u_borehole import DoubleUTube
from ghedesigner.ghe.boreholes.equivalent_single_u_tube import EquivalentSingleUTube
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.tests.test_base_case import GHEBaseTest


@pytest.fixture(
    params=[
        Pipe.init_single_u_tube(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6),
        Pipe.init_double_u_tube_parallel(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6),
        Pipe.init_double_u_tube_series(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6),
        Pipe.init_coaxial((0.4, 0.4), 1542000, 0.0442, 0.05, 0.0974, 0.11, 1e-6),
    ],
    ids=lambda pipe: pipe.type.name,
)
def make_bhe(request):
    pipe = request.param
    fluid = Fluid("Water")

    def make(height):
        borehole = Borehole(burial_depth=2.0, borehole_radius=0.07, borehole_height=height)
        grout = Grout(1.0, 3901000)
        soil = Soil(2.0, 2343493, 18.3)
        return get_bhe_object(pipe.type, 0.0005 * fluid.rho, fluid, borehole, pipe, grout, soil)

    return make


def test_borehole_types_share_the_sts_entry_point():
    assert isabstract(BoreholeHeatExchanger)
    for exchanger in (SingleUTube, DoubleUTube, CoaxialPipe):
        assert not isabstract(exchanger)
        assert exchanger.compute_sts_response is BoreholeHeatExchanger.compute_sts_response


def test_equivalent_single_u_tube_is_fitted_only_for_reporting(make_bhe):
    with patch.object(EquivalentSingleUTube, "from_volumes", side_effect=AssertionError("Unexpected reporting model")):
        source = make_bhe(135)
        source.compute_sts_response(final_time=3600)
        if isinstance(source, SingleUTube):
            assert source.to_single() is source
            return

    original = source.to_single()
    source.borehole.H = 60
    current = source.to_single()
    fresh = make_bhe(60).to_single()
    assert isinstance(current, SingleUTube)
    assert original.borehole.H == 135
    assert current.borehole.H == 60
    assert current.pipe is not source.pipe
    assert current.grout is not source.grout
    assert current.pipe.k == fresh.pipe.k
    assert current.grout.k == fresh.grout.k
    assert current.calc_effective_borehole_resistance() == pytest.approx(
        source.calc_effective_borehole_resistance(), abs=1e-6
    )


@pytest.mark.parametrize(
    ("pipe_init", "connection", "flow_share"),
    [
        (Pipe.init_double_u_tube_series, DoubleUTubeConnType.SERIES, 1.0),
        (Pipe.init_double_u_tube_parallel, DoubleUTubeConnType.PARALLEL, 0.5),
    ],
)
def test_double_u_infers_connection_from_pipe(pipe_init, connection, flow_share):
    pipe = pipe_init(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    args = (0.5, Fluid("Water"), Borehole(2, 0.055), pipe, Grout(1, 3901000), Soil(2, 2343493, 18.3))
    reference = get_bhe_object(pipe.type, *args)
    for bhe in (DoubleUTube(*args), DoubleUTube(*args, config=None), DoubleUTube(*args, config=connection)):
        assert bhe.flow_config is connection
        assert bhe.as_dict()["flow_config"] == connection.name
        assert bhe.m_flow_pipe == bhe.m_flow_borehole * flow_share
        assert bhe.calc_mass_flow_pipe(0.8) == 0.8 * flow_share
        assert bhe.calc_pressure_loss(0.5, 18.3) == reference.calc_pressure_loss(0.5, 18.3)


@pytest.mark.parametrize(
    ("pipe_init", "conflicting_config", "conflicting_type"),
    [
        (Pipe.init_double_u_tube_series, DoubleUTubeConnType.PARALLEL, BHType.DOUBLEUTUBEPARALLEL),
        (Pipe.init_double_u_tube_parallel, DoubleUTubeConnType.SERIES, BHType.DOUBLEUTUBESERIES),
    ],
)
def test_double_u_rejects_conflicting_connections(pipe_init, conflicting_config, conflicting_type):
    pipe = pipe_init(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    args = (0.5, Fluid("Water"), Borehole(2, 0.055), pipe, Grout(1, 3901000), Soil(2, 2343493, 18.3))
    with pytest.raises(ValueError, match=pipe.type.name):
        DoubleUTube(*args, config=conflicting_config)
    with pytest.raises(ValueError, match=pipe.type.name):
        get_bhe_object(conflicting_type, *args)


def test_double_u_rejects_single_u_pipe():
    pipe = Pipe.init_single_u_tube(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    with pytest.raises(ValueError, match=pipe.type.name):
        DoubleUTube(0.5, Fluid("Water"), Borehole(2, 0.055), pipe, Grout(1, 3901000), Soil(2, 2343493, 18.3))


@pytest.mark.parametrize("pipe_init", [Pipe.init_double_u_tube_parallel, Pipe.init_double_u_tube_series])
def test_single_u_rejects_double_u_pipe(pipe_init):
    pipe = pipe_init(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    with pytest.raises(ValueError, match=pipe.type.name):
        SingleUTube(0.5, Fluid("Water"), Borehole(2, 0.055), pipe, Grout(1, 3901000), Soil(2, 2343493, 18.3))


def test_resistance_and_sts_follow_trial_length(make_bhe):
    trial = make_bhe(135)
    original = trial.calc_effective_borehole_resistance()
    for height in (60, 100, 135):
        trial.borehole.H = height
        fresh = make_bhe(height)
        expected = fresh.calc_effective_borehole_resistance()
        if height != 135:
            assert expected != pytest.approx(original)
        assert trial.calc_effective_borehole_resistance() == pytest.approx(expected)

        trial_sts = trial.compute_sts_response()
        fresh_sts = fresh.compute_sts_response()
        if isinstance(trial, DoubleUTube):
            assert trial.to_single().calc_effective_borehole_resistance() == pytest.approx(expected, abs=1e-6)
        np.testing.assert_array_equal(trial_sts.lntts, fresh_sts.lntts)
        np.testing.assert_array_equal(trial_sts.g, fresh_sts.g)
        np.testing.assert_array_equal(trial_sts.g_bhw, fresh_sts.g_bhw)


def test_sts_response_samples_are_read_only(make_bhe):
    response = make_bhe(100).compute_sts_response(final_time=3600)
    for samples in (response.lntts, response.g, response.g_bhw, response.g_sts.x, response.g_sts.y):
        with pytest.raises(ValueError, match="read-only"):
            samples[0] = 9999.0
    np.testing.assert_array_equal(response.g_sts(response.lntts), response.g)


def test_sts_response_survives_next_solve(make_bhe):
    trial = make_bhe(135)
    first = trial.compute_sts_response(final_time=3600)
    reference = make_bhe(135).compute_sts_response(final_time=3600)
    trial.borehole.H = 60
    second = trial.compute_sts_response()

    assert first is not second
    assert first.t_s == reference.t_s
    assert first.t_s != second.t_s
    np.testing.assert_array_equal(first.lntts, reference.lntts)
    np.testing.assert_array_equal(first.g, reference.g)
    np.testing.assert_array_equal(first.g_bhw, reference.g_bhw)
    midpoints = (reference.lntts[1:] + reference.lntts[:-1]) / 2
    np.testing.assert_array_equal(first.g_sts(midpoints), reference.g_sts(midpoints))


class TestBHResistance(GHEBaseTest):
    def test_bh_resistance_coaxial(self):
        # Borehole dimensions
        h = 100.0  # Borehole length (m)
        d = 2.0  # Borehole buried depth (m)
        dia = 150.0 / 1000.0  # Borehole diameter

        # Pipe dimensions
        # Inner pipe radii
        r_in_in = 44.2 / 1000.0 / 2.0
        r_in_out = 50.0 / 1000.0 / 2.0
        # Outer pipe radii
        r_out_in = 97.4 / 1000.0 / 2.0
        r_out_out = 110.0 / 1000.0 / 2.0
        # Pipe radii
        # Note: This convention is different from pygfunction
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Thermal properties
        k_p = (0.4, 0.4)  # Inner and outer pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)

        # Volumetric heat capacities
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Thermal properties
        # Pipe
        pipe = Pipe.init_coaxial(
            conductivity=k_p,
            inner_pipe_d_in=r_in_in * 2,
            inner_pipe_d_out=r_in_out * 2,
            outer_pipe_d_in=r_out_in * 2,
            outer_pipe_d_out=r_out_out * 2,
            roughness=epsilon,
            rho_cp=rho_cp_p,
        )
        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        grout = Grout(k_g, rho_cp_g)

        # Fluid properties
        fluid = Fluid(fluid_name="Water", percent=0.0)
        v_flow_borehole = 0.8  # Volumetric flow rate per borehole (L/s)
        # Total fluid mass flow rate per borehole (kg/s)
        m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho

        # Define a borehole
        borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)
        coaxial = CoaxialPipe(m_flow_borehole, fluid, borehole, pipe, grout, soil)
        r_b = coaxial.calc_effective_borehole_resistance()

        assert self.rel_error_within_tol(r_b, 0.1086, 0.01)
        bhr_coaxial = cast(BHRCoaxial, coaxial.bhr_borehole._bh)
        inner_loss = bhr_coaxial.inner_pipe.pressure_loss(m_flow_borehole, ugt)
        density = bhr_coaxial.fluid.density(ugt)
        annulus_area = pi * (coaxial.r_out_in**2 - coaxial.r_in_out**2)
        annulus_velocity = m_flow_borehole / (density * annulus_area)
        annulus_reynolds = bhr_coaxial.re_annulus(m_flow_borehole, ugt)
        annulus_loss = (
            bhr_coaxial.inner_pipe.friction_factor(annulus_reynolds)
            * h
            / bhr_coaxial.annular_hydraulic_diameter
            * density
            * annulus_velocity**2
            / 2.0
        )
        assert coaxial.calc_pressure_loss(m_flow_borehole, ugt) == pytest.approx(inner_loss + annulus_loss)

    def test_bh_resistance_double_u_tube(self):
        # borehole
        h = 100.0  # borehole length (m)
        d = 2.0  # borehole buried depth (m)
        dia = 0.150  # borehole diameter (m)
        borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)

        # pipe
        d_out = 0.02667  # pipe outer diameter (m)
        d_in = 0.0216  # pipe inner diameter (m)
        r_in = d_in / 2.0
        s = 0.0323  # shank spacing (m)
        k_p = 0.4  # pipe thermal conductivity (W/m.K)
        rho_cp_p = 1542000.0  # pipe volumetric heat capacity (J/K.m3)
        epsilon = 1.0e-6  # pipe roughness (m)

        pipe_parameters = (k_p, rho_cp_p, d_in, d_out, s, epsilon)

        # soil
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)

        # grout
        k_g = 1.0  # Grout thermal conductivity (W/m.K)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)
        grout = Grout(k_g, rho_cp_g)

        # fluid
        fluid = Fluid(fluid_name="Water", percent=0.0)

        # U-tubes
        v_flow_borehole = 0.2  # volumetric flow rate per borehole (L/s)
        m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho  # mass flow rate (kg/s)

        # Series
        series_pipe = Pipe.init_double_u_tube_series(*pipe_parameters)
        double_u_tube_series = DoubleUTube(m_flow_borehole, fluid, borehole, series_pipe, grout, soil)
        r_b_series = double_u_tube_series.calc_effective_borehole_resistance()
        re = DoubleUTube.compute_reynolds(double_u_tube_series.m_flow_pipe, r_in, fluid)

        # TODO: evaluate whether these tests are still needed
        # test values pinned to current performance because GLHEPro doesn't offer a series connection
        assert self.rel_error_within_tol(re, 11744.0, 0.01)
        assert self.rel_error_within_tol(r_b_series, 0.1597, 0.01)
        bhr_series = cast(BHRDoubleUTube, double_u_tube_series.bhr_borehole._bh)
        assert double_u_tube_series.calc_pressure_loss(m_flow_borehole, ugt) == pytest.approx(
            2.0 * bhr_series.pressure_loss(m_flow_borehole, ugt)
        )

        # Parallel
        parallel_pipe = Pipe.init_double_u_tube_parallel(*pipe_parameters)
        double_u_tube_parallel = DoubleUTube(m_flow_borehole, fluid, borehole, parallel_pipe, grout, soil)
        r_b_parallel = double_u_tube_parallel.calc_effective_borehole_resistance()
        re = DoubleUTube.compute_reynolds(double_u_tube_parallel.m_flow_pipe, r_in, fluid)

        # test values from GLHEPro v5.1
        assert self.rel_error_within_tol(re, 5820.0, 0.01)
        assert self.rel_error_within_tol(r_b_parallel, 0.1591, 0.005)
        bhr_parallel = cast(BHRDoubleUTube, double_u_tube_parallel.bhr_borehole._bh)
        assert double_u_tube_parallel.calc_pressure_loss(m_flow_borehole, ugt) == pytest.approx(
            bhr_parallel.pressure_loss(m_flow_borehole / 2.0, ugt)
        )

    def test_bh_resistance_single_u_tube(self):
        # Borehole dimensions
        h = 100.0  # Borehole length (m)
        d = 2.0  # Borehole buried depth (m)
        dia = 150.0 / 1000.0  # Borehole diameter

        # Pipe dimensions
        d_out = 0.02667  # Pipe outer diameter (m)
        d_in = 0.0216  # Pipe inner diameter (m)
        r_in = d_in / 2.0
        s = 0.0323  # Inner-tube to inner-tube Shank spacing (m)
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Pipe positions
        # Single U-tube [(x_in, y_in), (x_out, y_out)]

        # Thermal conductivities
        k_p = 0.4  # Pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)

        # Volumetric heat capacities
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Thermal properties
        # Pipe
        pipe = Pipe.init_single_u_tube(
            conductivity=k_p,
            inner_diameter=d_in,
            outer_diameter=d_out,
            shank_spacing=s,
            roughness=epsilon,
            rho_cp=rho_cp_p,
        )
        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        grout = Grout(k_g, rho_cp_g)

        # Fluid properties
        fluid = Fluid(fluid_name="Water", percent=0.0)
        v_flow_borehole = 0.2  # Volumetric flow rate per borehole (L/s)
        # Total fluid mass flow rate per borehole (kg/s)
        m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho

        # Define a borehole
        borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)

        single_u_tube = SingleUTube(m_flow_borehole, fluid, borehole, pipe, grout, soil)

        # Intermediate variables
        re = SingleUTube.compute_reynolds(single_u_tube.m_flow_borehole, r_in, fluid)

        r_b = single_u_tube.calc_effective_borehole_resistance()

        # comparison values from GLHEPro v5.1
        assert self.rel_error_within_tol(re, 11748.0, 0.005)
        assert self.rel_error_within_tol(r_b, 0.2073, 0.005)
        bhr_single = cast(BHRSingleUBorehole, single_u_tube.bhr_borehole._bh)
        assert single_u_tube.calc_pressure_loss(m_flow_borehole, ugt) == pytest.approx(
            bhr_single.pressure_loss(m_flow_borehole, ugt)
        )

    def test_bh_resistance_validation(self):
        # Dictionary for storing PLAT variations
        borehole_values = {"Single U-tube": {}, "Double U-tube": {}, "Coaxial": {}}
        # Borehole dimensions
        h = 100.0  # Borehole length (m)
        d = 2.0  # Borehole buried depth (m)
        dia = 150.0 / 1000.0  # Borehole diameter

        # Pipe dimensions
        d_out = 0.02667  # Pipe outer diameter (m)
        d_in = 0.0216  # Pipe inner diameter (m)
        r_in = d_in / 2.0
        s = 0.0323  # Inner-tube to inner-tube Shank spacing (m)
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Thermal conductivities
        k_p = 0.4  # Pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)

        # Volumetric heat capacities
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Thermal properties
        # Pipe
        pipe_s = Pipe.init_single_u_tube(
            conductivity=k_p,
            inner_diameter=d_in,
            outer_diameter=d_out,
            shank_spacing=s,
            roughness=epsilon,
            rho_cp=rho_cp_p,
        )
        pipe_d = Pipe.init_double_u_tube_parallel(
            conductivity=k_p,
            inner_diameter=d_in,
            outer_diameter=d_out,
            shank_spacing=s,
            roughness=epsilon,
            rho_cp=rho_cp_p,
        )
        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        grout = Grout(k_g, rho_cp_g)

        # Fluid properties
        fluid = Fluid(fluid_name="Water", percent=0.0)

        # A list of volumetric flow rates to check borehole resistances for (L/s)
        v_flow_rates = [0.3, 0.2, 0.18, 0.15, 0.12, 0.1, 0.08, 0.07, 0.06, 0.05]
        v_flow_rates_coaxial = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.29, 0.28, 0.27, 0.26]

        re_glhepro_single = [17621, 11748, 10573, 8811, 7049, 5874, 4699, 4112, 3524, 2937]
        rb_glhepro_single = [0.2021, 0.2073, 0.2094, 0.214, 0.2223, 0.232, 0.2491, 0.2629, 0.2833, 0.3199]

        re_glhepro_double = [8811, 5874, 5286, 4405, 3524, 2937, 2350, 2056, 1762, 1468]
        rb_glhepro_double = [0.1502, 0.1597, 0.1635, 0.1720, 0.1868, 0.2037, 0.2329, 0.2615, 0.2879, 0.3287]

        re_glhepro_coaxial = [8607, 7747, 6886, 6025, 5164, 4304, 3443, 2582, 2496, 2410, 2324, 2238]
        rb_glhepro_coaxial = [
            0.1052,
            0.1064,
            0.1086,
            0.1128,
            0.1211,
            0.1350,
            0.1515,
            0.1673,
            0.1691,
            0.1709,
            0.1768,
            0.1784,
        ]

        # Single and Double U-tubes
        borehole_values["Single U-tube"] = {"V_dot": [], "Rb": [], "Re": []}
        borehole_values["Double U-tube"] = {"V_dot": [], "Rb": [], "Re": []}

        for idx, v_flow_borehole in enumerate(v_flow_rates):
            # Store volumetric flow rates in (L/s)
            borehole_values["Single U-tube"]["V_dot"].append(v_flow_borehole)
            borehole_values["Double U-tube"]["V_dot"].append(v_flow_borehole)

            # Total fluid mass flow rate per borehole (kg/s)
            m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho

            # Define a borehole
            borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)
            single_u_tube = SingleUTube(m_flow_borehole, fluid, borehole, pipe_s, grout, soil)

            # check Reynolds numbers
            re = SingleUTube.compute_reynolds(single_u_tube.m_flow_borehole, r_in, fluid)
            borehole_values["Single U-tube"]["Re"].append(re)
            assert self.rel_error_within_tol(re, re_glhepro_single[idx], 0.01)

            # check BH resistance
            resist_bh = single_u_tube.calc_effective_borehole_resistance()
            borehole_values["Single U-tube"]["Rb"].append(resist_bh)
            assert self.rel_error_within_tol(resist_bh, rb_glhepro_single[idx], 0.01)

            # Define a borehole
            double_u_tube_parallel = DoubleUTube(m_flow_borehole, fluid, borehole, pipe_d, grout, soil)

            # check Reynolds numbers
            re = DoubleUTube.compute_reynolds(double_u_tube_parallel.m_flow_pipe, r_in, fluid)
            borehole_values["Double U-tube"]["Re"].append(re)
            assert self.rel_error_within_tol(re, re_glhepro_double[idx], 0.01)

            # check BH resistance
            resist_bh = double_u_tube_parallel.calc_effective_borehole_resistance()
            borehole_values["Double U-tube"]["Rb"].append(resist_bh)
            assert self.rel_error_within_tol(resist_bh, rb_glhepro_double[idx], 0.05)

        # Pipe dimensions
        # Inner pipe radii
        r_in_in = 44.2 / 1000.0 / 2.0
        r_in_out = 50.0 / 1000.0 / 2.0
        # Outer pipe radii
        r_out_in = 97.4 / 1000.0 / 2.0
        r_out_out = 110.0 / 1000.0 / 2.0
        # Pipe radii
        # Note: This convention is different from pygfunction
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Thermal properties
        k_p = (0.4, 0.4)  # Inner and outer pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)

        # Volumetric heat capacities
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Thermal properties
        # Pipe
        pipe = Pipe.init_coaxial(
            conductivity=k_p,
            inner_pipe_d_in=r_in_in * 2,
            inner_pipe_d_out=r_in_out * 2,
            outer_pipe_d_in=r_out_in * 2,
            outer_pipe_d_out=r_out_out * 2,
            roughness=epsilon,
            rho_cp=rho_cp_p,
        )

        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        grout = Grout(k_g, rho_cp_g)

        borehole_values["Coaxial"] = {"V_dot": [], "Rb": [], "Re": []}
        for idx, v_flow_borehole in enumerate(v_flow_rates_coaxial):
            # Total fluid mass flow rate per borehole (kg/s)
            m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho
            borehole_values["Coaxial"]["V_dot"].append(v_flow_borehole)

            # Define a borehole
            borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)
            coaxial = CoaxialPipe(m_flow_borehole, fluid, borehole, pipe, grout, soil)

            # check Reynolds number
            re = CoaxialPipe.compute_reynolds_concentric(coaxial.m_flow_borehole, r_in_out, r_out_in, fluid)
            borehole_values["Coaxial"]["Re"].append(re)
            assert self.rel_error_within_tol(re, re_glhepro_coaxial[idx], 0.01)

            resist_bh = coaxial.calc_effective_borehole_resistance()
            borehole_values["Coaxial"]["Rb"].append(resist_bh)

            assert self.rel_error_within_tol(resist_bh, rb_glhepro_coaxial[idx], 0.02)
