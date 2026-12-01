import numpy as np
import pytest

from ghedesigner.constants import HOURS_IN_YEAR
from ghedesigner.enums import BHType, TimestepType
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.coordinates import rectangle
from ghedesigner.ghe.gfunction import calc_g_func_for_multiple_lengths
from ghedesigner.ghe.ground_heat_exchangers import GHE
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import eskilson_log_times


def sinusoidal_ugt(mean: float = 15.0, amplitude: float = 8.0) -> np.ndarray:
    hours = np.arange(HOURS_IN_YEAR)
    return mean + amplitude * np.cos(2.0 * np.pi * (hours - 24.0 * 200.0) / HOURS_IN_YEAR)


class TestSoilHourlyUGT(GHEBaseTest):
    def test_constant_soil_returns_constant(self):
        soil = Soil(2.0, 2.3e6, 12.5)
        self.assertFalse(soil.has_hourly_ugt)
        np.testing.assert_array_equal(soil.ugt_at_hours([1, 5000, 20000]), [12.5, 12.5, 12.5])

    def test_hourly_profile_wraps_every_year(self):
        profile = np.arange(HOURS_IN_YEAR, dtype=float)
        soil = Soil(2.0, 2.3e6, ugt_hourly=profile)
        self.assertTrue(soil.has_hourly_ugt)
        self.assertAlmostEqual(soil.ugt, float(profile.mean()))
        hours = [1, 2, HOURS_IN_YEAR, HOURS_IN_YEAR + 1, 3 * HOURS_IN_YEAR + 10]
        np.testing.assert_array_equal(soil.ugt_at_hours(hours), [0, 1, HOURS_IN_YEAR - 1, 0, 9])

    def test_hourly_profile_requires_8760_values(self):
        with pytest.raises(ValueError, match="exactly 8760 values"):
            Soil(2.0, 2.3e6, ugt_hourly=np.zeros(8784))
        with pytest.raises(ValueError, match="Either a constant or an hourly"):
            Soil(2.0, 2.3e6)


class TestHourlyUGTSimulation(GHEBaseTest):
    def setUp(self):
        self.H = 100.0
        self.B = 6.0
        self.r_b = 0.07
        self.coordinates = rectangle(2, 2, self.B, self.B)
        self.fluid = Fluid("water")
        self.grout = Grout(1.0, 3901000.0)
        self.pipe = Pipe.init_single_u_tube(
            conductivity=0.4,
            rho_cp=1542000.0,
            inner_diameter=0.03404,
            outer_diameter=0.04216,
            shank_spacing=0.01856,
            roughness=1.0e-6,
        )
        self.v_flow_borehole = 0.3
        self.m_flow_borehole = self.v_flow_borehole / 1000.0 * self.fluid.rho
        # scale building loads down to a sensible level for a 4-borehole field
        self.loads = [x * 0.02 for x in self.get_atlanta_loads()]
        self.k_s = 2.0
        self.rho_cp_s = 2343493.0

    def make_ghe(self, soil: Soil) -> GHE:
        g_function = calc_g_func_for_multiple_lengths(
            self.B,
            [self.H],
            self.r_b,
            2.0,
            self.m_flow_borehole,
            BHType.SINGLEUTUBE,
            eskilson_log_times(),
            self.coordinates,
            self.fluid,
            self.pipe,
            self.grout,
            soil,
        )
        borehole = Borehole(borehole_height=self.H, burial_depth=2.0, borehole_radius=self.r_b)
        return GHE(
            self.v_flow_borehole * len(self.coordinates),
            self.B,
            BHType.SINGLEUTUBE,
            self.fluid,
            borehole,
            self.pipe,
            self.grout,
            soil,
            g_function,
            1,
            12,
            self.loads,
        )

    def test_hourly_ugt_superposes_on_borehole_response(self):
        profile = sinusoidal_ugt()
        mean_ugt = float(profile.mean())

        ghe_const = self.make_ghe(Soil(self.k_s, self.rho_cp_s, mean_ugt))
        ghe_const.simulate(TimestepType.HOURLY)

        ghe_varying = self.make_ghe(Soil(self.k_s, self.rho_cp_s, mean_ugt, ugt_hourly=profile))
        ghe_varying.simulate(TimestepType.HOURLY)

        self.assertEqual(len(ghe_varying.hp_eft), HOURS_IN_YEAR)
        np.testing.assert_allclose(ghe_varying.tg_series, profile)
        # The ground response is unchanged; only the undisturbed temperature it rides on differs.
        np.testing.assert_allclose(ghe_varying.dTb, ghe_const.dTb, atol=1e-10)
        np.testing.assert_allclose(
            np.array(ghe_varying.hp_eft) - np.array(ghe_const.hp_eft), profile - mean_ugt, atol=1e-10
        )
        np.testing.assert_allclose(ghe_varying.tb_series, profile + np.array(ghe_const.dTb), atol=1e-10)

    def test_constant_hourly_profile_matches_scalar_ugt(self):
        ghe_scalar = self.make_ghe(Soil(self.k_s, self.rho_cp_s, 16.0))
        ghe_scalar.simulate(TimestepType.HOURLY)
        ghe_profile = self.make_ghe(Soil(self.k_s, self.rho_cp_s, ugt_hourly=np.full(HOURS_IN_YEAR, 16.0)))
        ghe_profile.simulate(TimestepType.HOURLY)
        np.testing.assert_allclose(ghe_profile.hp_eft, ghe_scalar.hp_eft, atol=1e-10)

    def test_hourly_fft_convolution_matches_direct_superposition(self):
        ghe = self.make_ghe(Soil(self.k_s, self.rho_cp_s, 16.0))
        ghe.simulate(TimestepType.HOURLY)
        g, _ = ghe.grab_g_function(ghe.b_spacing / ghe.bhe.borehole.H)

        # direct (loop) evaluation of the temporal superposition for the first 2000 hours
        n_check = 2000
        q_b = np.hstack((0.0, np.asarray(ghe.loading)[:n_check] / ghe.nbh))
        dq = np.diff(q_b)
        times = np.hstack((0.0, ghe.times[:n_check]))
        two_pi_k = 2.0 * np.pi * ghe.bhe.soil.k
        expected = np.empty(n_check)
        for i in range(1, n_check + 1):
            elapsed = (times[i] - times[0:i]) * 3600.0
            expected[i - 1] = (dq[0:i] / ghe.bhe.borehole.H / two_pi_k).dot(g(np.log(elapsed / ghe.bhe_eq.t_s)))

        np.testing.assert_allclose(np.asarray(ghe.dTb)[:n_check], expected, rtol=0.0, atol=1e-9)

    def test_hybrid_method_rejects_hourly_ugt(self):
        ghe = self.make_ghe(Soil(self.k_s, self.rho_cp_s, ugt_hourly=sinusoidal_ugt()))
        with pytest.raises(ValueError, match="requires the hourly simulation method"):
            ghe.simulate(TimestepType.HYBRID)
