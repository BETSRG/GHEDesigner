import unittest
from math import inf, log, nan, pi, sqrt
from unittest.mock import patch

import numpy as np
import pytest

from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.equivalent_single_u_tube import EquivalentSingleUTube
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.boreholes.radial_short_time_solver import CellProps
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


@pytest.fixture(params=[Pipe.init_double_u_tube_parallel, Pipe.init_double_u_tube_series], ids=["parallel", "series"])
def double_u_pipe(request):
    return request.param(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)


def _double_u_borehole(pipe, radius, flow_lps, fluid=None, height=100, grout_k=1, ugt=18.3):
    fluid = fluid or Fluid("Water")
    return get_bhe_object(
        pipe.type,
        flow_lps / 1000 * fluid.rho,
        fluid,
        Borehole(2, radius, height),
        pipe,
        Grout(grout_k, 3901000),
        Soil(2, 2343493, ugt),
    )


def _four_leg_film(bhe):
    # BHResist gives one leg's film at its per-U-tube flow; the four legs are in parallel.
    return bhe.bhr_borehole.calc_fluid_resist(bhe.m_flow_borehole, bhe.soil.ugt) / 4


@pytest.mark.parametrize(
    ("radius", "report_radius", "flow_lps", "expected_fluid", "expected_wall"),
    [
        (0.055, 0.077095785, 0.12, 2.494698, 2.500015),
        (0.055, 0.077095785, 0.50, 2.501139, 2.503248),
        (0.070, 0.070, 0.12, 2.240563, 2.250511),
        (0.070, 0.070, 0.50, 2.248819, 2.254635),
    ],
)
def test_double_u_sts_at_drilled_radius(double_u_pipe, radius, report_radius, flow_lps, expected_fluid, expected_wall):
    with patch.object(EquivalentSingleUTube, "from_volumes", side_effect=AssertionError("Unexpected reporting model")):
        bhe = _double_u_borehole(double_u_pipe, radius, flow_lps)
        response = bhe.compute_sts_response()

    # Reporting may need extra clearance for two legs. The four physical legs set the STS grid.
    fitted = bhe.to_single()
    assert fitted.borehole.r_b == pytest.approx(report_radius)
    assert bhe._film_resistance() == pytest.approx(_four_leg_film(bhe), rel=1e-13)
    grid = bhe._sts_solver
    assert grid.r_borehole == bhe.borehole.r_b == radius
    assert grid.fluid_area == pytest.approx(4 * pi * double_u_pipe.r_in**2)
    assert grid.r_out_tube == pytest.approx(2 * double_u_pipe.r_out)
    assert grid.t_pipe_wall_effective == pytest.approx(sqrt(2) * (double_u_pipe.r_out - double_u_pipe.r_in))
    assert np.exp(response.lntts[-1]) * response.t_s == pytest.approx(66.6 * 3600)
    assert response.g[-1] == pytest.approx(expected_fluid, abs=1e-5)
    assert response.g_bhw[-1] == pytest.approx(expected_wall, abs=1e-5)


@pytest.mark.parametrize("flow_lps", [0.5, 0.12])
def test_double_u_sts_differs_from_fitted_response_only_by_film(double_u_pipe, flow_lps):
    bhe = _double_u_borehole(double_u_pipe, 0.070, flow_lps)
    for height, duration in [(135, 3600), (60, None)]:
        bhe.borehole.H = height
        fitted = bhe.to_single()
        film = _four_leg_film(bhe)
        # The equivalent single U-tube has its own two-leg film. With the four-leg film it gives the same grid.
        with patch.object(fitted, "_film_resistance", return_value=film):
            previous = fitted.compute_sts_response(duration)
        with patch.object(bhe, "to_single", side_effect=AssertionError("STS requested a reporting fit")):
            response = bhe.compute_sts_response(duration)
        assert bhe.borehole.r_b == fitted.borehole.r_b == 0.070
        assert bhe._film_resistance() == pytest.approx(film, rel=1e-13)
        assert response.t_s == previous.t_s
        np.testing.assert_array_equal(response.lntts, previous.lntts)
        # The old grout fit matched physical Rb* to the root finder's tolerance.
        np.testing.assert_allclose(response.g, previous.g, rtol=0, atol=1e-6)
        np.testing.assert_allclose(response.g_bhw, previous.g_bhw, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("fluid_name", "percent", "ugt", "film", "rb_eff", "g_1h"),
    [
        # Leg Reynolds numbers are about 1075, 2680, and 8930. The laminar case was rejected with the two-leg film.
        ("propylene_glycol", 40, 5.0, 0.050768, 0.099441, 0.104695),
        ("propylene_glycol", 25, 10.0, 0.014355, 0.058199, 0.299772),
        ("Water", 0, 18.3, 0.001835, 0.042726, 0.357286),
    ],
    ids=["laminar", "transitional", "turbulent"],
)
def test_double_u_film_uses_four_physical_legs(double_u_pipe, fluid_name, percent, ugt, film, rb_eff, g_1h):
    fluid = Fluid(fluid_name, percent=percent)
    bhe = _double_u_borehole(double_u_pipe, 0.055, 0.5, fluid, height=60, grout_k=4.5, ugt=ugt)
    rb = bhe.calc_effective_borehole_resistance()
    # BHResist splits the flow between the U-tubes for series too, so the film shares Rb*'s leg flow.
    assert bhe._film_resistance() == pytest.approx(_four_leg_film(bhe), rel=1e-13)
    assert bhe._film_resistance() == pytest.approx(film, abs=1e-6)
    assert rb == pytest.approx(rb_eff, abs=1e-6)
    # Rb* adds the four pipe walls and the grout to the same film, so the pipe and grout share stays positive.
    assert rb - bhe._film_resistance() > bhe.bhr_borehole.calc_pipe_cond_resist() / 4
    # The film shapes the early response; late-time values hardly depend on it.
    response = bhe.compute_sts_response()
    assert float(response.g_sts(log(3600 / response.t_s))) == pytest.approx(g_1h, abs=1e-5)


def test_double_u_film_matches_cook_thesis_example():
    # Cook (2021), Tables 3.1, 3.2, and 3.4: water at 20 C, 0.2 L/s, parallel legs at Re 5833 and h 1292 W/(m2 K).
    # The film uses all four wetted perimeters. Table 3.4's 0.0952 m K/W "convective resistance" adds one leg's pipe
    # wall to one leg's film, and Table 3.5's 0.132 m K/W comes from Eq. 3.17's misprinted n*pi*D^2 area.
    pipe = Pipe.init_double_u_tube_parallel(0.4, 1542000, 0.0216, 0.0266, 0.0323, 1e-6)
    bhe = _double_u_borehole(pipe, 0.075, 0.2, Fluid("Water", temperature=20), ugt=20)
    # BHResist's h is 1320 W/(m2 K). The old film and films at the wrong leg flow or divisor are at least 40% off.
    assert bhe._film_resistance() == pytest.approx(1 / (1292 * 4 * pi * 0.0216), rel=0.05)
    assert bhe.calc_effective_borehole_resistance() == pytest.approx(0.1597, rel=0.001)


@pytest.mark.parametrize(
    ("film", "total"),
    [(0, 0.1), (-0.01, 0.1), (0.1, 0.1), (0.2, 0.1), (nan, 0.1), (inf, 0.1), (0.01, nan), (0.01, inf)],
)
def test_invalid_resistances_stop_before_radial_cells(double_u_pipe, film, total):
    bhe = _double_u_borehole(double_u_pipe, 0.055, 0.5)
    solver = bhe._sts_solver
    with (
        patch.object(solver, "fill_radial_cells", side_effect=AssertionError("Unexpected radial cells")),
        pytest.raises(ValueError, match=r"0 < Rfilm < Rb\*") as error,
    ):
        solver.solve(bhe, total, film)
    assert f"Rfilm={film}" in str(error.value)
    assert f"Rb*={total}" in str(error.value)


def test_double_u_rejects_pipe_grout_resistance_below_cutoff():
    pipe = Pipe.init_double_u_tube_parallel(1.0, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    bhe = _double_u_borehole(pipe, 0.055, 0.5, Fluid("propylene_glycol", percent=40), height=60, grout_k=2.0, ugt=5)
    rb = bhe.calc_effective_borehole_resistance()
    expected_wall = bhe.compute_sts_response().g_bhw[-1]

    # No physical grout brings the film this close to Rb*, so set the film directly. As Rb* - Rfilm shrinks, the
    # shared pipe and grout conductivity grows; without the cutoff, a 1e-12 m K/W gap gives a wrong wall response.
    with (
        patch.object(bhe, "_film_resistance", return_value=rb - 5e-9),
        patch.object(bhe._sts_solver, "fill_radial_cells", side_effect=AssertionError("Unexpected radial cells")),
        pytest.raises(ValueError, match=r"DOUBLEUTUBEPARALLEL at 60 m.*Rb\* - Rfilm"),
    ):
        bhe.compute_sts_response()

    # Just above the cutoff the wall response stays close to the physical one.
    with patch.object(bhe, "_film_resistance", return_value=rb - 2e-8):
        response = bhe.compute_sts_response()
    assert response.g_bhw[-1] == pytest.approx(expected_wall, abs=2e-3)


@pytest.mark.parametrize("info", [-1, 2])
def test_sts_stops_on_lapack_error(double_u_pipe, info):
    bhe = _double_u_borehole(double_u_pipe, 0.055, 0.5)
    with (
        patch("ghedesigner.ghe.boreholes.radial_short_time_solver.dgtsv", return_value=(None,) * 4 + (info,)),
        pytest.raises(ValueError, match=rf"120 s.*info={info}"),
    ):
        bhe.compute_sts_response(final_time=240)


@pytest.mark.parametrize("duration", [0, -1, nan, inf, -inf])
def test_invalid_duration_stops_before_radial_cells(duration):
    pipe = Pipe.init_double_u_tube_parallel(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    bhe = _double_u_borehole(pipe, 0.055, 0.5)
    with (
        patch.object(bhe._sts_solver, "fill_radial_cells", side_effect=AssertionError("Unexpected radial cells")),
        pytest.raises(ValueError, match="final_time"),
    ):
        bhe.compute_sts_response(final_time=duration)


@pytest.mark.parametrize("duration", [1, 120])
def test_single_step_returns_one_sample(double_u_pipe, duration):
    bhe = _double_u_borehole(double_u_pipe, 0.055, 0.5)
    response = bhe.compute_sts_response(final_time=duration)
    reference = bhe.compute_sts_response(final_time=121)
    assert np.all(np.diff(reference.lntts) > 0)
    assert response.lntts.tolist() == [log(120 / response.t_s)]
    np.testing.assert_array_equal(response.g, reference.g[:1])
    np.testing.assert_array_equal(response.g_bhw, reference.g_bhw[:1])
    np.testing.assert_array_equal(response.g_sts(response.lntts), response.g)


class TestRadialShortTimeSolver(unittest.TestCase):
    def test_coaxial_pipe_at_drilled_wall(self):
        # When the outer pipe touches the wall, the soil starts at the pipe surface.
        pipe = Pipe.init_coaxial((0.4, 0.4), 1542000, 0.0442, 0.05, 0.0974, 0.11, 1e-6)
        fluid = Fluid("Water")
        bh = CoaxialPipe(
            0.0005 * fluid.rho,
            fluid,
            Borehole(burial_depth=2, borehole_radius=0.055, borehole_height=100),
            pipe,
            Grout(1, 3901000),
            Soil(2, 2343493, 18.3),
        )
        response = bh.compute_sts_response()
        self.assertEqual(bh._sts_solver.num_grout_cells, 0)
        self.assertAlmostEqual(response.g[-1], 2.496359, delta=1e-5)
        self.assertAlmostEqual(response.g_bhw[-1], 2.501236, delta=1e-5)

    def test_compute_sts_response(self):
        fluid = Fluid(fluid_name="WATER", percent=0)
        borehole = Borehole(burial_depth=2.0, borehole_radius=0.075)
        grout = Grout(k=2.0, rho_cp=2000000.0)

        r_out = 0.04216 / 2.0
        r_in = 0.03404 / 2.0
        shank_spacing = 0.02
        roughness = 1e-6
        k_pipe = 0.4
        rho_cp_pipe = 1542000
        pipe = Pipe.init_single_u_tube(k_pipe, rho_cp_pipe, r_in * 2, r_out * 2, shank_spacing, roughness)
        soil = Soil(k=2.0, rho_cp=3901000, ugt=20)
        m_dot_bh = 0.5
        bh = SingleUTube(m_dot_bh, fluid, borehole, pipe, grout, soil)
        response = bh.compute_sts_response()

        self.assertAlmostEqual(-1.180, response.g[0], delta=0.001)
        self.assertAlmostEqual(2.217, response.g[-1], delta=0.001)
        self.assertAlmostEqual(0.0, response.g_bhw[0], delta=0.001)
        self.assertAlmostEqual(2.219, response.g_bhw[-1], delta=0.001)
        # By the end of the short-time range the borehole interior is near steady state, so the fluid
        # g-function (which subtracts R_b*) and the borehole-wall g-function nearly coincide
        self.assertAlmostEqual(response.g[-1], response.g_bhw[-1], delta=0.005)

        # The initial cell temperature does not set Rb*, which uses the ground temperature like the fluid film.
        solver = bh._sts_solver
        solver.init_temp = 15.0
        cells = solver.fill_radial_cells(bh, 0.01, 0.1)
        np.testing.assert_array_equal(cells[CellProps.TEMP], 15.0)
        self.assertAlmostEqual(
            bh.calc_effective_borehole_resistance(), bh.bhr_borehole.calc_bh_resist(m_dot_bh, soil.ugt)
        )
        self.assertNotAlmostEqual(
            bh.calc_effective_borehole_resistance(), bh.bhr_borehole.calc_bh_resist(m_dot_bh, 15.0)
        )

        # The interpolator uses the time grid and fluid curve of this solve.
        response = bh.compute_sts_response(final_time=3600)
        self.assertAlmostEqual(response.lntts[-1], log(3600 / response.t_s))
        np.testing.assert_array_equal(response.g_sts(response.lntts), response.g)

        for name in ("lntts", "g", "g_bhw", "g_sts", "t_s"):
            with self.subTest(field=name):
                self.assertFalse(hasattr(bh, name))
                with pytest.raises(AttributeError):
                    setattr(response, name, None)
