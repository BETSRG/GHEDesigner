from json import loads
from pathlib import Path
from unittest import TestCase

import numpy as np
import pytest

from ghedesigner.enums import BHType
from ghedesigner.ghe.gfunction import GFunction
from ghedesigner.ghe.manager import GroundHeatExchanger


def test_reinitializing_manager_preserves_previous_field():
    data = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    field["fixed_borefield"]["active_borehole_length_m"] = 135.0
    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    first = manager.initialize_pre_designed_ghe()
    original_sts = first.sts_response
    original_resistance = first.bhe.calc_effective_borehole_resistance()
    original_curves = first.grab_g_function()

    manager.pre_designed_height = 60.0
    second = manager.initialize_pre_designed_ghe()
    assert second.bhe.borehole.H == 60.0
    assert first.bhe.borehole.H == 135.0
    assert first.bhe.soil is second.bhe.soil
    assert first.sts_response is original_sts
    assert first.bhe.calc_effective_borehole_resistance() == original_resistance
    retained_curves = first.grab_g_function()
    for original, retained in zip(original_curves, retained_curves, strict=True):
        np.testing.assert_array_equal(retained.x, original.x)
        np.testing.assert_array_equal(retained.y, original.y)


def test_field_count_and_reporting_survive_manager_coordinate_edits():
    data = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    original = manager.initialize_pre_designed_ghe()
    assert manager.pre_designed_locations is not None
    manager.pre_designed_locations.append((200.0, 200.0))
    expanded = manager.initialize_pre_designed_ghe()
    assert expanded.nbh == original.nbh + 1
    assert original.as_dict()["number_of_boreholes"] == original.nbh


@pytest.mark.parametrize("locations", [[[0.0, 0.0]], np.array([[0.0, 0.0]])])
def test_g_function_owns_coordinate_values(locations):
    curves = GFunction(5.0, 2.0, {135.0: 0.07}, {135.0: [1.0]}, [-8.5], locations)
    locations[0][0] = 5.0
    assert isinstance(curves.bore_locations, type(locations))
    assert curves.bore_locations[0][0] == 0.0


def test_combined_curves_use_current_length_for_both_responses():
    data = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    field["pipe"]["arrangement"] = "double_u_tube_series"
    field["fixed_borefield"]["active_borehole_length_m"] = 135.0
    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    trial = manager.initialize_pre_designed_ghe()
    trial.bhe.borehole.H = 60.0
    with pytest.raises(ValueError, match=r"60 m.*135 m"):
        trial.grab_g_function()

    trial.compute_g_functions(60.0, 135.0)
    manager.pre_designed_height = 60.0
    fresh = manager.initialize_pre_designed_ghe()
    for actual, expected in zip(trial.grab_g_function(), fresh.grab_g_function(), strict=True):
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_allclose(actual.y, expected.y)


@pytest.fixture
def single_height_curves():
    return GFunction(5.0, 2.0, {135.0: 0.07}, {135.0: [1.0, 2.0]}, [-8.5, -7.8], [(0.0, 0.0)])


@pytest.mark.parametrize("height", [60.0, 134.998, 135.002, 250.0])
def test_single_height_curve_rejects_other_lengths(single_height_curves, height):
    with pytest.raises(ValueError, match="two g-function curves"):
        single_height_curves.g_function_interpolation(single_height_curves.B / height)


@pytest.mark.parametrize("height", [134.9995, 135.0, 135.0005])
def test_single_height_curve_accepts_roundoff_in_either_direction(single_height_curves, height):
    values, radius, depth, _ = single_height_curves.g_function_interpolation(single_height_curves.B / height)
    assert (values, radius, depth) == ([1.0, 2.0], 0.07, 2.0)


class TestPreDesignedGHE(TestCase):
    def test_pre_designed_ghe_single_u(self):
        k_g = 1.0
        rho_cp_g = 3901000.0
        k_s = 2.0
        rho_cp_s = 2000000
        ugt = 10
        burial_depth = 2.0
        bh_radius = 0.08
        pipe_params = {
            "conductivity": 0.4,
            "rho_cp": 1500000.0,
            "inner_diameter": 0.03404,
            "outer_diameter": 0.04216,
            "shank_spacing": 0.01856,
            "roughness": 1e-6,
        }

        ghe = GroundHeatExchanger(
            grout_conductivity=k_g,
            grout_rho_cp=rho_cp_g,
            soil_conductivity=k_s,
            soil_rho_cp=rho_cp_s,
            soil_undisturbed_temperature=ugt,
            borehole_buried_depth=burial_depth,
            borehole_radius=bh_radius,
            pipe_arrangement_type=BHType.SINGLEUTUBE,
            pipe_parameters=pipe_params,
            fluid_name="water",
            fluid_concentration_percent=0,
            fluid_temperature=20,
        )

        # testing using UBWT for comparisons against the GDR g-function library
        # https://gdr.openei.org/submissions/1325

        # case 1: "g-function_library_1.0/rectangle_5m_v1.0.json, 1_1, 5._192._0.08"
        get_g_func_inputs = {
            "design_volumetric_flow_rate_per_borehole_l_per_s": 0.5,
            "fixed_borefield": {
                "arrangement": "manual",
                "active_borehole_length_m": 192,
                "borehole_coordinates_m": [{"x": 0.0, "y": 0.0}],
            },
        }
        log_time_vals, g_vals, _g_bhw_vals = ghe.get_g_function(get_g_func_inputs, boundary_condition="UBWT")
        self.assertAlmostEqual(-17.346, float(log_time_vals[0]), delta=0.001)
        self.assertAlmostEqual(3.003, float(log_time_vals[-1]), delta=0.001)
        self.assertAlmostEqual(2.8351, float(g_vals[30]), delta=0.001)
        self.assertAlmostEqual(6.7569, float(g_vals[-1]), delta=0.1)

        log_time_vals_stateful, g_vals_stateful, _g_bhw_vals_stateful = ghe.get_g_function(boundary_condition="UBWT")
        self.assertAlmostEqual(float(log_time_vals[-1]), float(log_time_vals_stateful[-1]), delta=0.001)
        self.assertAlmostEqual(float(g_vals[-1]), float(g_vals_stateful[-1]), delta=0.1)

        # case 2: "g-function_library_1.0/rectangle_5m_v1.0.json, 2_2, 5._192._0.08"
        get_g_func_inputs = {
            "design_volumetric_flow_rate_per_borehole_l_per_s": 0.5,
            "fixed_borefield": {
                "arrangement": "manual",
                "active_borehole_length_m": 192,
                "borehole_coordinates_m": [
                    {"x": 0.0, "y": 0.0},
                    {"x": 0.0, "y": 5.0},
                    {"x": 5.0, "y": 0.0},
                    {"x": 5.0, "y": 5.0},
                ],
            },
        }
        log_time_vals, g_vals, _g_bhw_vals = ghe.get_g_function(get_g_func_inputs, boundary_condition="UBWT")
        self.assertAlmostEqual(2.8351, float(g_vals[30]), delta=0.001)
        self.assertAlmostEqual(14.0908, float(g_vals[-1]), delta=0.15)

        # case 3: "g-function_library_1.0/rectangle_5m_v1.0.json, 4_4, 5._192._0.08"
        get_g_func_inputs = {
            "design_volumetric_flow_rate_per_borehole_l_per_s": 0.5,
            "fixed_borefield": {
                "arrangement": "manual",
                "active_borehole_length_m": 192,
                "borehole_coordinates_m": [
                    {"x": x, "y": y} for x in (0.0, 5.0, 10.0, 15.0) for y in (0.0, 5.0, 10.0, 15.0)
                ],
            },
        }
        log_time_vals, g_vals, _g_bhw_vals = ghe.get_g_function(get_g_func_inputs, boundary_condition="UBWT")
        self.assertAlmostEqual(2.8352, float(g_vals[30]), delta=0.15)
        self.assertAlmostEqual(33.5639, float(g_vals[-1]), delta=1.0)

        # TODO: should be investigated further - test values are not as close as I had hoped, but
        #  MIFT results are consistent with what was happening previously
