import unittest
from math import log
from unittest.mock import patch

import numpy as np
import pytest

from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.boreholes.radial_short_time_solver import CellProps
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


@pytest.mark.parametrize(
    "pipe_init", [Pipe.init_double_u_tube_parallel, Pipe.init_double_u_tube_series], ids=["parallel", "series"]
)
@pytest.mark.parametrize(("radius", "flow_lps"), [(0.070, 0.5), (0.055, 0.12)])
def test_double_u_sts_matches_fitted_response_without_fitting(pipe_init, radius, flow_lps):
    pipe = pipe_init(0.4, 1542000, 0.03404, 0.04216, 0.01856, 1e-6)
    fluid = Fluid("Water")
    bhe = get_bhe_object(
        pipe.type,
        flow_lps / 1000 * fluid.rho,
        fluid,
        Borehole(2, radius, 135),
        pipe,
        Grout(1, 3901000),
        Soil(2, 2343493, 18.3),
    )
    for height, duration in [(135, 3600), (60, None)]:
        bhe.borehole.H = height
        fitted = bhe.to_single()
        previous = fitted.compute_sts_response(duration)
        with patch.object(bhe, "to_single", side_effect=AssertionError("STS requested a reporting fit")):
            response = bhe.compute_sts_response(duration)
        assert bhe.borehole.r_b == radius
        assert bhe._film_resistance() == pytest.approx(fitted._film_resistance(), rel=1e-13)
        assert response.t_s == previous.t_s
        np.testing.assert_array_equal(response.lntts, previous.lntts)
        # The old grout fit matched physical Rb* to the root finder's tolerance.
        np.testing.assert_allclose(response.g, previous.g, rtol=0, atol=1e-6)
        np.testing.assert_allclose(response.g_bhw, previous.g_bhw, rtol=0, atol=1e-6)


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

        # Single-U resistance and the initial radial cell temperatures use the same temperature.
        solver = bh._sts_solver
        solver.init_temp = 15.0
        cells = solver.fill_radial_cells(bh, 0.01, 0.1)
        np.testing.assert_array_equal(cells[CellProps.TEMP], 15.0)
        self.assertAlmostEqual(bh.calc_effective_borehole_resistance(), bh.bhr_borehole.calc_bh_resist(m_dot_bh, 15.0))

        # The interpolator uses the time grid and fluid curve of this solve.
        response = bh.compute_sts_response(final_time=3600)
        self.assertAlmostEqual(response.lntts[-1], log(3600 / response.t_s))
        np.testing.assert_array_equal(response.g_sts(response.lntts), response.g)

        for name in ("lntts", "g", "g_bhw", "g_sts", "t_s"):
            with self.subTest(field=name):
                self.assertFalse(hasattr(bh, name))
                with pytest.raises(AttributeError):
                    setattr(response, name, None)
