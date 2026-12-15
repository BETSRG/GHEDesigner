import csv
from json import dumps, loads
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ghedesigner.main import run
from ghedesigner.utilities import eskilson_log_times

# results can be updated with the update_demo_results.py file in /scripts
# entries may contain one expected result or a list of accepted results for
# validated dependency baselines
expected_results_path = Path(__file__).parent / "expected_demo_results.json"
timeseries_baseline_path = Path(__file__).parent / "test_data"
expected_demo_results_dict = loads(expected_results_path.read_text())

# override this with a list of Paths to JSON config files to run, or set to `None` to run all demo files
files_to_debug: list[Path] = [
    # Path(__file__).parent.parent.parent / "demos" / "find_design_rowwise_single_u_tube.json"
]

limit_debug_file_count = 0


def assert_timeseries_csv_matches_baseline(actual_path: Path, baseline_path: Path) -> None:
    actual = pd.read_csv(actual_path)
    expected = pd.read_csv(baseline_path)
    numeric = actual.select_dtypes(include="number")
    assert np.all(np.isfinite(numeric.to_numpy())), f"Non-finite simulation output in {actual_path.name}"

    temperature_columns = [column for column in numeric if isinstance(column, str) and column.endswith("[C]")]
    if temperature_columns:
        max_abs_temperature = numeric[temperature_columns].abs().to_numpy().max()
        assert max_abs_temperature < 100.0, (
            f"Unbounded simulation temperature in {actual_path.name}: {max_abs_temperature:.3g} C"
        )

    assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=0.0, atol=1e-2)


def assert_demo_result_matches_any(
    actual_length: float,
    actual_nbh: int,
    expected_results: dict | list[dict],
    delta: float = 0.1,
) -> None:
    accepted_results = expected_results if isinstance(expected_results, list) else [expected_results]

    for expected_result in accepted_results:
        expected_length = expected_result["active_borehole_length"]
        expected_nbh = expected_result["number_of_boreholes"]
        if actual_nbh == expected_nbh and abs(actual_length - expected_length) <= delta:
            return

    expected_summary = ", ".join(
        "(length={length:.6f}+/-{delta:.2f}, boreholes={boreholes})".format(
            length=result["active_borehole_length"],
            delta=delta,
            boreholes=result["number_of_boreholes"],
        )
        for result in accepted_results
    )
    raise AssertionError(
        "Unexpected demo result: "
        f"length={actual_length:.6f}, boreholes={actual_nbh}; "
        f"expected one of {expected_summary}"
    )


def get_test_input_files() -> list[Path]:
    if files_to_debug:
        return files_to_debug
    demos_path = Path(__file__).parent.parent.parent / "demos"
    demo_files = demos_path.glob("*.json")
    demo_file_list = list(demo_files)
    if limit_debug_file_count > 0:
        return demo_file_list[:limit_debug_file_count]
    return demo_file_list


def test_pre_designed_ghe_does_not_require_loads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"

    assert run(input_file_path=input_path, output_directory=tmp_path) == 0

    captured = capsys.readouterr()
    assert "Bad load specified" not in captured.out
    assert (tmp_path / "Gfunction.csv").is_file()
    assert (tmp_path / "SimulationSummary.json").is_file()


@pytest.mark.parametrize(
    ("modes", "expected"),
    [
        (("heating",), [4000, 0, 4000, 0]),
        (("cooling",), [0, -2500, -2500, 0]),
        (("heating", "cooling"), [4000, -2500, 1500, 0]),
    ],
    ids=["heating-only", "cooling-only", "simultaneous"],
)
def test_standalone_sizing_uses_each_building_mode_cop(
    tmp_path: Path, modes: tuple[str, ...], expected: list[float]
) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_rectangle_single_u_tube_bldg_loads.json"
    data = loads(demo.read_text())
    data["simulation_control"]["sizing_years"] = 1
    field = data["ground_heat_exchangers"]["ghe1"]
    field["design"]["continue_if_design_unmet"] = True
    field["borefield_layout_constraints"].update(length_m=10, width_m=10)
    repeats = 8760 // len(expected)
    (tmp_path / "cooling.csv").write_text("W\n" + "0\n2000\n2000\n0\n" * repeats)
    sources = {
        "heating": {"heat_pump_cop": 3, "heat_transfer_rate_values_w": [6000, 0, 6000, 0] * repeats},
        "cooling": {"heat_pump_cop": 4, "file_path": "cooling.csv", "column_name": "W"},
    }
    data["buildings"]["building1"] = {f"{mode}_load_source": {**sources[mode], "value_units": "W"} for mode in modes}
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))

    assert run(input_path, tmp_path) == 0
    ground_loads = pd.read_csv(tmp_path / "Loadings.csv")["ghe1: Ground Heat Extraction Rate [W]"]
    np.testing.assert_allclose(ground_loads, expected * repeats)


@pytest.mark.parametrize("height", [88.3328195568267, 88.32], ids=["touching", "overlapping"])
def test_pre_designed_ghe_exports_joined_time_grid(tmp_path: Path, height: float) -> None:
    demo = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    # At this soil diffusivity the 49-hour endpoint meets or passes the first long-time sample.
    demo["soil"]["thermal_conductivity_w_per_m_k"] = 2
    demo["soil"]["volumetric_heat_capacity_j_per_m3_k"] = 2_000_000
    demo["ground_heat_exchangers"]["ghe1"]["fixed_borefield"]["active_borehole_length_m"] = height
    input_path = tmp_path / "pre_designed.json"
    input_path.write_text(dumps(demo))
    assert run(input_file_path=input_path, output_directory=tmp_path) == 0

    log_time, fluid_g, wall_g = np.loadtxt(tmp_path / "Gfunction.csv", delimiter=",", skiprows=1, unpack=True)
    long_times = eskilson_log_times()
    assert np.all(np.diff(log_time) > 0)
    long_time_rows = log_time >= long_times[0]
    np.testing.assert_array_equal(log_time[long_time_rows], long_times)
    np.testing.assert_array_equal(fluid_g[long_time_rows], wall_g[long_time_rows])
    assert fluid_g[0] != wall_g[0]


@pytest.mark.parametrize("demo_file_path", get_test_input_files(), ids=lambda f: "Demo: " + f.stem)
def test_demo_files(demo_file_path: Path, time_str: str):
    expected_results = expected_demo_results_dict.get(demo_file_path.stem)
    assert expected_results is not None, f"Missing expected demo results for {demo_file_path.stem}"

    # run demo files first
    demo_output_parent_dir = Path(__file__).parent.parent.parent / "demo_outputs"
    out_dir = demo_output_parent_dir / time_str / demo_file_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running: {demo_file_path}")
    try:
        assert run(input_file_path=demo_file_path, output_directory=out_dir) == 0
    except Exception as err:
        if isinstance(expected_results, dict) and expected_results.get("xfail_run", False):
            pytest.xfail("{}: {!r}".format(expected_results["xfail_reason"], err))
        raise

    if isinstance(expected_results, dict) and expected_results.get("xfail_run", False):
        pytest.fail(f"Demo {demo_file_path.stem} no longer fails; remove xfail_run metadata")

    timeseries_baseline = timeseries_baseline_path / f"{demo_file_path.stem}.csv"
    if timeseries_baseline.exists():
        timeseries_output = out_dir / f"{demo_file_path.stem}.csv"
        assert timeseries_output.exists(), f"Missing timeseries output CSV: {timeseries_output}"
        assert_timeseries_csv_matches_baseline(timeseries_output, timeseries_baseline)

    if isinstance(expected_results, dict) and expected_results.get("skip_checks", False):
        return

    # check the outputs
    output_files = [out_dir / "SimulationSummary.json", out_dir / "Search_Summary.csv"]
    if output_files[0].is_file():
        results_path = output_files[0]
        actual_results = loads(results_path.read_text())
        if "ghe_system" in actual_results:
            actual_length = actual_results["ghe_system"]["active_borehole_length"]["value"]
            actual_nbh = actual_results["ghe_system"]["number_of_boreholes"]

            assert_demo_result_matches_any(actual_length, actual_nbh, expected_results)

        else:
            # TODO: Verify it was intentionally predesigned
            assert "log_time" in actual_results
            assert "g_values" in actual_results
    elif output_files[1].is_file():
        with open(output_files[1]) as input_file:
            csv_reader = list(csv.reader(input_file))
            last_row = csv_reader[-1]
            actual_length = float(last_row[4])
            actual_nbh = int(last_row[3])
            assert_demo_result_matches_any(actual_length, actual_nbh, expected_results)

    else:
        raise ValueError(f"No relevant output file was found in: {out_dir}")
