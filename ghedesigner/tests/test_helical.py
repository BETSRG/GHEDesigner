import numpy as np
import pytest

from ghedesigner.constants import HOURS_IN_YEAR, SEC_IN_HR, TWO_PI
from ghedesigner.enums import BHType, TimestepType
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.boreholes.helical_borehole import HelicalCoil
from ghedesigner.ghe.coordinates import rectangle
from ghedesigner.ghe.gfunction import (
    HELICAL_MIN_INTERACTION_LOG_TIME,
    GFunction,
    calc_g_func_for_multiple_lengths,
    calc_helical_field_g_function,
    load_helical_g_curve,
)
from ghedesigner.ghe.ground_heat_exchangers import GHE
from ghedesigner.ghe.helical_g_curve import HelicalGCurve
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.tests.test_base_case import GHEBaseTest

HELIX_LENGTH = 7.62  # 25 ft
RB_STAR = 0.12


def synthetic_g_curve(length: float = HELIX_LENGTH) -> HelicalGCurve:
    # smooth, increasing curve shaped like a single-borehole g-function, spanning hourly to multi-decade times
    log_time = np.linspace(-12.0, 6.0, 181)
    g = 2.0 * np.log1p(np.exp(0.6 * (log_time + 10.0))) / 0.6 * 0.35
    return HelicalGCurve(log_time=log_time, g=g, length_m=length)


def helical_g_function(curve: HelicalGCurve, coordinates=None) -> GFunction:
    coordinates = coordinates or [(0.0, 0.0)]
    return GFunction(
        b=5.0,
        d=0.5,
        r_b_values={curve.length_m: 0.15},
        g_lts={curve.length_m: curve.g.tolist()},
        log_time=curve.log_time.tolist(),
        bore_locations=coordinates,
    )


def sinusoidal_ugt(mean: float = 13.0, amplitude: float = 9.0) -> np.ndarray:
    hours = np.arange(HOURS_IN_YEAR)
    return mean + amplitude * np.cos(2.0 * np.pi * (hours - 24.0 * 200.0) / HOURS_IN_YEAR)


class TestHelicalCoil(GHEBaseTest):
    def setUp(self):
        self.curve = synthetic_g_curve()
        self.pipe = Pipe.init_helical(RB_STAR, self.curve)
        self.fluid = Fluid("water")
        self.grout = Grout(1.0, 3901000.0)
        self.soil = Soil(1.8, 2.2e6, ugt_hourly=sinusoidal_ugt())
        self.v_flow = 0.15  # L/s per coil
        hours = np.arange(HOURS_IN_YEAR)
        # alternating heating and cooling season, W per coil
        self.loads = (300.0 * np.cos(2.0 * np.pi * hours / HOURS_IN_YEAR) + 80.0 * np.sin(hours)).tolist()

    def make_ghe(self, curve: HelicalGCurve | None = None, length: float = HELIX_LENGTH, n_months: int = 12) -> GHE:
        curve = curve or self.curve
        pipe = Pipe.init_helical(RB_STAR, curve)
        borehole = Borehole(borehole_height=length, burial_depth=0.5, borehole_radius=0.15)
        return GHE(
            self.v_flow,
            5.0,
            BHType.HELICAL,
            self.fluid,
            borehole,
            pipe,
            self.grout,
            self.soil,
            helical_g_function(curve),
            1,
            n_months,
            self.loads,
        )

    def test_factory_builds_helical_coil(self):
        borehole = Borehole(borehole_height=HELIX_LENGTH, burial_depth=0.5, borehole_radius=0.15)
        bhe = get_bhe_object(BHType.HELICAL, 0.15, self.fluid, borehole, self.pipe, self.grout, self.soil)
        self.assertIsInstance(bhe, HelicalCoil)
        self.assertEqual(bhe.calc_effective_borehole_resistance(), RB_STAR)
        self.assertIs(bhe.to_single(), bhe)
        self.assertAlmostEqual(bhe.t_s, HELIX_LENGTH**2 / (9.0 * self.soil.alpha))
        with pytest.raises(NotImplementedError):
            bhe.calc_pressure_loss(0.15, 10.0)

    def test_hourly_simulation_matches_direct_calculation(self):
        ghe = self.make_ghe()
        ghe.simulate(TimestepType.HOURLY)
        self.assertEqual(len(ghe.hp_eft), HOURS_IN_YEAR)

        # independent superposition: T_b = T_ug + sum(dq'/(2 pi k) g), T_f = T_b + q' R_b*, EFT = T_f - q/(2 m cp)
        q = -np.asarray(self.loads)  # heat rejection to ground (W)
        dq = np.diff(np.hstack((0.0, q)))
        ts = HELIX_LENGTH**2 / (9.0 * self.soil.alpha)
        g = np.interp(np.log(np.arange(1, HOURS_IN_YEAR + 1) * SEC_IN_HR / ts), self.curve.log_time, self.curve.g)
        n_check = 1500
        delta_tb = np.array([dq[: i + 1].dot(g[i::-1]) / HELIX_LENGTH / (TWO_PI * self.soil.k) for i in range(n_check)])
        tg = sinusoidal_ugt()[:n_check]
        tb = tg + delta_tb
        tf = tb + q[:n_check] / HELIX_LENGTH * RB_STAR
        m_dot = self.v_flow / 1000.0 * self.fluid.rho
        eft = tf - q[:n_check] / (2.0 * m_dot * self.fluid.cp)

        np.testing.assert_allclose(ghe.tb_series[:n_check], tb, atol=1e-8)
        np.testing.assert_allclose(ghe.tf_mean_series[:n_check], tf, atol=1e-8)
        np.testing.assert_allclose(ghe.hp_eft[:n_check], eft, atol=1e-8)

    def test_hybrid_method_is_rejected(self):
        ghe = self.make_ghe()
        with pytest.raises(ValueError, match="hourly simulation method"):
            ghe.simulate(TimestepType.HYBRID)

    def test_length_must_match_g_function(self):
        ghe = self.make_ghe(length=9.0)
        with pytest.raises(ValueError, match="does not match the active length"):
            ghe.simulate(TimestepType.HOURLY)

    def test_g_function_must_cover_simulation_period(self):
        short_curve = HelicalGCurve(
            log_time=self.curve.log_time[:100], g=self.curve.g[:100], length_m=HELIX_LENGTH
        )  # ends near ln(t/ts) = -2, well short of one year
        ghe = self.make_ghe(curve=short_curve)
        with pytest.raises(ValueError, match="Extend the g-function data"):
            ghe.simulate(TimestepType.HOURLY)

    def test_compute_g_functions_keeps_fixed_length_curve(self):
        ghe = self.make_ghe()
        original = ghe.gFunction
        ghe.compute_g_functions(5.0, 10.0)
        self.assertIs(ghe.gFunction, original)

    def test_curve_validation(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            HelicalGCurve(log_time=np.array([0.0, -1.0]), g=np.array([1.0, 2.0]), length_m=HELIX_LENGTH)
        with pytest.raises(ValueError, match="computed for a"):
            self.curve.check_length(10.0)


class TestHelicalGFunction(GHEBaseTest):
    def setUp(self):
        self.curve = synthetic_g_curve()
        self.alpha = 1.8 / 2.2e6
        self.ts = HELIX_LENGTH**2 / (9.0 * self.alpha)

    def test_load_curve_from_log_time_or_seconds(self):
        out_dir = self.test_outputs_directory / "helical_curve"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "comsol_g.csv"
        seconds = np.exp(self.curve.log_time) * self.ts
        rows = ["ln_t_ts,time_s,g"] + [
            f"{float(lt)!r},{float(s)!r},{float(g)!r}" for lt, s, g in zip(self.curve.log_time, seconds, self.curve.g)
        ]
        csv_path.write_text("\n".join(rows) + "\n")

        by_log_time = load_helical_g_curve(csv_path, HELIX_LENGTH, self.alpha, g_column="g", log_time_column="ln_t_ts")
        by_seconds = load_helical_g_curve(csv_path, HELIX_LENGTH, self.alpha, g_column=2, time_seconds_column="time_s")
        np.testing.assert_allclose(by_log_time.log_time, self.curve.log_time)
        np.testing.assert_allclose(by_seconds.log_time, self.curve.log_time, atol=1e-10)
        np.testing.assert_allclose(by_seconds.g, self.curve.g)
        self.assertEqual(by_seconds.length_m, HELIX_LENGTH)

        with pytest.raises(ValueError, match="Exactly one of"):
            load_helical_g_curve(csv_path, HELIX_LENGTH, self.alpha, g_column="g")

    def test_single_coil_field_is_the_external_curve(self):
        g = calc_helical_field_g_function(self.curve, [(0.0, 0.0)], 0.5, 0.15, self.alpha)
        np.testing.assert_array_equal(g, self.curve.g)

    def test_field_adds_non_negative_interaction(self):
        g = calc_helical_field_g_function(self.curve, rectangle(2, 2, 3.0, 3.0), 0.5, 0.15, self.alpha)
        correction = g - self.curve.g
        self.assertTrue(np.all(np.isfinite(g)))
        self.assertTrue(np.all(correction >= 0.0))
        # no interaction at short times, substantial interaction at long times
        np.testing.assert_array_equal(correction[self.curve.log_time < HELICAL_MIN_INTERACTION_LOG_TIME], 0.0)
        self.assertLess(correction[np.searchsorted(self.curve.log_time, -5.0)], 1e-3)
        self.assertGreater(correction[-1], 0.5)
        # the interaction grows with time
        long_time = self.curve.log_time > 0.0
        self.assertTrue(np.all(np.diff(correction[long_time]) >= -1e-9))

    def test_multiple_length_dispatch_for_helical(self):
        pipe = Pipe.init_helical(RB_STAR, self.curve)
        soil = Soil(1.8, 2.2e6, 12.0)
        coordinates = rectangle(1, 3, 4.0, 4.0)
        g_function = calc_g_func_for_multiple_lengths(
            4.0, [HELIX_LENGTH], 0.15, 0.5, 0.1, BHType.HELICAL, [-1.0, 0.0], coordinates, None, pipe, None, soil
        )
        self.assertEqual(list(g_function.g_lts), [HELIX_LENGTH])
        np.testing.assert_allclose(g_function.log_time, self.curve.log_time)
        self.assertEqual(g_function.bore_locations, coordinates)

        with pytest.raises(ValueError, match="computed for a"):
            calc_g_func_for_multiple_lengths(
                4.0, [10.0], 0.15, 0.5, 0.1, BHType.HELICAL, [-1.0], coordinates, None, pipe, None, soil
            )
