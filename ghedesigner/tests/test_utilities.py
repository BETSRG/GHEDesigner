import json

import numpy as np
import pytest

from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import HPmodel, combine_sts_lts, read_csv_column, validate_nonnegative_loads


class TestUtilities(GHEBaseTest):
    def test_g_function_join_uses_long_time_value_at_shared_endpoint(self):
        curve = combine_sts_lts(
            log_time_lts=[-8.5, -7.8], g_lts=[3.0, 4.0], log_time_sts=[-9.0, -8.5], g_sts=[1.0, 2.0]
        )

        np.testing.assert_array_equal(curve.x, [-9.0, -8.5, -7.8])
        np.testing.assert_array_equal(curve.y, [1.0, 3.0, 4.0])

    def test_validate_nonnegative_loads_reports_negative_values(self):
        with pytest.raises(
            ValueError,
            match=r"Heating loads for building 'building_a'.*first at position 2.*minimum -4 W",
        ):
            validate_nonnegative_loads([1.0, -2.0, 3.0, -4.0], "heating", "building_a")

    def test_validate_nonnegative_loads_accepts_zero_and_positive_values(self):
        loads = validate_nonnegative_loads([0.0, 1.0, 2.0], "cooling", "building_a")

        np.testing.assert_array_equal(loads, [0.0, 1.0, 2.0])

    def test_heat_pump_quadratics_hold_boundary_values_outside_curve_range(self):
        demo = json.loads((self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json").read_text())
        heat_pump = HPmodel("hp1", demo["heat_pumps"]["hp1"], ugt=20.0)
        temperatures = np.array([0.0, 10.0, 20.0, 35.0, 50.0])

        heating_ratios = heat_pump.heating_ratio(temperatures)
        cooling_ratios = heat_pump.cooling_ratio(temperatures)
        heating_capacities = heat_pump.heating_capacity(temperatures)
        cooling_capacities = heat_pump.cooling_capacity(temperatures)

        assert heating_ratios[0] == pytest.approx(heating_ratios[1])
        assert heating_ratios[-1] == pytest.approx(heating_ratios[-2])
        assert cooling_ratios[0] == pytest.approx(cooling_ratios[1])
        assert cooling_ratios[-1] == pytest.approx(cooling_ratios[-2])
        assert heating_capacities[0] == pytest.approx(heating_capacities[1])
        assert heating_capacities[-1] == pytest.approx(heating_capacities[-2])
        assert cooling_capacities[0] == pytest.approx(cooling_capacities[1])
        assert cooling_capacities[-1] == pytest.approx(cooling_capacities[-2])

        assert heat_pump.heating_ratio_slope(0.0) == 0.0
        assert heat_pump.heating_ratio_slope(50.0) == 0.0
        assert heat_pump.cooling_ratio_slope(0.0) == 0.0
        assert heat_pump.cooling_ratio_slope(50.0) == 0.0
        assert heat_pump.heating_ratio_slope(20.0) != 0.0
        assert heat_pump.cooling_ratio_slope(20.0) != 0.0

    def test_heat_pump_rejects_reversed_curve_temperature_limits(self):
        demo = json.loads((self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json").read_text())
        heat_pump_data = demo["heat_pumps"]["hp1"]
        heat_pump_data["cooling_performance"]["minimum_curve_temperature_c"] = 40.0
        heat_pump_data["cooling_performance"]["maximum_curve_temperature_c"] = 30.0

        with pytest.raises(ValueError, match="Cooling minimum curve temperature"):
            HPmodel("hp1", heat_pump_data, ugt=20.0)

    def test_read_csv_data(self):
        # test typical csv file
        f_path_loads = self.test_data_directory / "Atlanta_Office_Building_Loads.csv"

        # find by column name
        data = read_csv_column(f_path_loads, column="Hourly heat extraction (W)")
        self.assertEqual(len(data), 8760)
        self.assertEqual(data[0], 0)
        self.assertAlmostEqual(data[5000], -192013, delta=1)
        self.assertEqual(data[-1], 0)

        # find by column index
        data = read_csv_column(f_path_loads, column=0)
        self.assertEqual(len(data), 8760)
        self.assertEqual(data[0], 0)
        self.assertAlmostEqual(data[5000], -192013, delta=1)
        self.assertEqual(data[-1], 0)

        # test irregular csv file
        f_path_data = self.test_data_directory / "rowwise_reference_values.csv"

        # find by column name
        data = read_csv_column(f_path_data, column="test_normal_spacing_target_spacings")
        self.assertEqual(data[0], 10)
        self.assertEqual(data[-1], 20)

        # find by column index
        data = read_csv_column(f_path_data, column=2)
        self.assertEqual(data[0], 10)
        self.assertEqual(data[-1], 20)

        # try passing incorrect column type
        with pytest.raises(TypeError):
            read_csv_column(f_path_data, column=1.5)

        # try non-numeric
        data = read_csv_column(
            f_path_data, column="test_shape_methods_point_intersections", try_convert_to_numeric=False
        )
        self.assertEqual(data[0], "TRUE")
        self.assertEqual(data[-1], "")
