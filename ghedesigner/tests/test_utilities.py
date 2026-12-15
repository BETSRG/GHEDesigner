import json
import os
from pathlib import Path

import numpy as np
import pytest

from ghedesigner.constants import HOURS_IN_YEAR
from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import (
    HPmodel,
    LoadCsvError,
    OutputPathError,
    absolutize_file_paths,
    check_output_paths,
    combine_sts_lts,
    get_loads,
    read_csv_column,
    solve_root,
    validate_nonnegative_loads,
)


@pytest.mark.parametrize("inplace", [True, False])
def test_resolving_load_files_preserves_component_ids(tmp_path: Path, inplace: bool) -> None:
    data = {
        "ground_heat_exchangers": {"ghe": {"fixed_borefield": {}, "loads": {"file_path": "unused.csv"}}},
        "buildings": {"file_path": {"heating_load_source": {"file_path": "loads.csv"}}},
        "network": {"component_pumps": {"file_path": "building_pump"}},
    }
    source = tmp_path / "input.json"
    source.write_text(json.dumps(data))
    resolved = absolutize_file_paths(source, inplace=inplace)
    assert resolved["network"] == data["network"]
    assert resolved["buildings"]["file_path"]["heating_load_source"]["file_path"] == str(tmp_path / "loads.csv")
    assert resolved["ground_heat_exchangers"]["ghe"]["loads"]["file_path"] == str(tmp_path / "unused.csv")
    assert json.loads(source.read_text()) == (resolved if inplace else data)


@pytest.mark.parametrize("root", [60, 135])
def test_root_at_borehole_length_limit(root):
    assert solve_root(100, lambda length: length - root, lower=60, upper=135) == root


def test_rejects_named_pipes_as_csv_sources_and_outputs(tmp_path: Path, monkeypatch) -> None:
    fifo = tmp_path / "hourly.csv"
    if hasattr(os, "mkfifo"):
        os.mkfifo(fifo)
    else:
        pytest.skip("requires os.mkfifo")

    with pytest.raises(OutputPathError, match="regular file"):
        check_output_paths(tmp_path / "input.json", [fifo])
    # Opening the pipe would block until a writer connects.
    monkeypatch.setattr("ghedesigner.utilities.read_csv_column", lambda *_a, **_kw: pytest.fail("opened named pipe"))
    with pytest.raises(LoadCsvError, match="regular load CSV"):
        get_loads("field", "GHE", {"file_path": fifo, "column_number": 0})


def test_unreadable_json_output_is_protected(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "SimulationSummary.json"
    output.write_text('{"schema_version":3}')

    def deny_read(*_args, **_kwargs):
        raise PermissionError("unreadable")

    monkeypatch.setattr(Path, "read_text", deny_read)
    with pytest.raises(OutputPathError, match="Cannot check"):
        check_output_paths(tmp_path / "model.json", [output])


def test_csv_with_numeric_first_value(tmp_path: Path) -> None:
    path = tmp_path / "loads.csv"
    path.write_text("-2.5e1,2025-01-01 00:00\n0,2025-01-01 01:00\n", encoding="utf-8-sig")

    assert read_csv_column(path, 0) == [-25.0, 0.0]
    assert read_csv_column(path, 0, try_convert_to_numeric=False) == ["-2.5e1", "0"]
    assert read_csv_column(path, "-2.5e1") == [0.0]


def test_load_csv_requires_unambiguous_named_column(tmp_path: Path) -> None:
    path = tmp_path / "loads.csv"
    path.write_text("Power,Power\n" + "100,200\n" * HOURS_IN_YEAR)
    with pytest.raises(LoadCsvError, match="occurs more than once"):
        get_loads("ghe1", "GHE", {"file_path": path, "column_name": "Power"})
    assert get_loads("ghe1", "GHE", {"file_path": path, "column_number": 1}) == [200.0] * HOURS_IN_YEAR


@pytest.mark.parametrize("contents", ["", "W\n"])
def test_empty_load_csv_reports_zero_hours(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "loads.csv"
    path.write_text(contents)
    with pytest.raises(LoadCsvError, match=r"exactly 8760 hourly values.*found 0"):
        get_loads("ghe1", "GHE", {"file_path": path, "column_number": 0})


@pytest.mark.parametrize("last_cell", ["", "bad", "NaN", "inf"])
def test_load_csv_requires_a_numeric_value_for_each_hour(tmp_path: Path, last_cell: str) -> None:
    path = tmp_path / "loads.csv"
    path.write_text("Time,W\n" + "t,0\n" * (HOURS_IN_YEAR - 1) + f"t,{last_cell}\n")
    with pytest.raises(LoadCsvError, match="finite numeric load at hour 8760"):
        get_loads("building1", "heating", {"file_path": path, "column_name": "W"})


def test_headerless_load_csv_counts_first_value_and_ignores_empty_lines(tmp_path: Path) -> None:
    path = tmp_path / "loads.csv"
    path.write_text("-1\n" + "0\n" * (HOURS_IN_YEAR - 2) + "2\n\n")
    loads = get_loads("ghe1", "GHE", {"file_path": path, "column_number": 0})
    assert len(loads) == HOURS_IN_YEAR
    assert (loads[0], loads[-1]) == (-1.0, 2.0)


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

    def test_headerless_building_demo_preserves_every_hour(self):
        path = self.test_data_directory / "test_bldg_loads.csv"
        expected = np.loadtxt(path)
        assert expected.size == 8760
        np.testing.assert_array_equal(read_csv_column(path, 0), expected)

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
