import csv
import os
import re
import sys
from json import dumps, loads
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner, Result
from pandas.testing import assert_frame_equal

from ghedesigner.constants import HOURS_IN_YEAR
from ghedesigner.district_system import GHEHPSystem
from ghedesigner.ghe.boreholes.double_u_borehole import DoubleUTube
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.manager import GroundHeatExchanger
from ghedesigner.heat_pump_fixed_cop import HeatPumpFixedCOP
from ghedesigner.main import run, run_manager_from_cli
from ghedesigner.utilities import eskilson_log_times, get_building_loads, load_input_file
from ghedesigner.validate import validate_input_data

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


@pytest.mark.parametrize("contents", [b'{\n  "fluid": }', b"\xff"])
def test_cli_reports_unreadable_json(tmp_path: Path, contents: bytes) -> None:
    source = tmp_path / "broken.json"
    source.write_bytes(contents)
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "out")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert result.output.count("Cannot read JSON input") == 1
        assert str(source) in result.output
        if contents.startswith(b"{"):
            assert "line 2 column" in result.output
    assert not (tmp_path / "out").exists()


def test_summary_thermal_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SingleUTube, "h_f", 123.0, raising=False)
    demo = Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json"
    data = load_input_file(demo)
    _first_ghe(data)["pipe"]["thermal_conductivity_w_per_m_k"] = 1
    source = tmp_path / "integer_conductivity.json"
    source.write_text(dumps(data))
    assert run(source, tmp_path) == 0
    system = loads((tmp_path / "SimulationSummary.json").read_text())["ghe_system"]
    assert system["pipe_thermal_conductivity"] == {"value": 1, "units": "W/m-K"}
    assert system["effective_borehole_resistance"]["units"] == "m-K/W"
    assert system["fluid_convection_coefficient"] == {"value": 123.0, "units": "W/m2-K"}
    summary = (tmp_path / "SimulationSummary.txt").read_text()
    assert "Effective Borehole Resistance, m-K/W" in summary
    assert "Fluid Convection Coefficient, W/m2-K" in summary
    assert re.search(r"Pipe Thermal Conductivity, W/m-K:\s+1\.000", summary)


def test_pre_designed_ghe_does_not_require_loads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"

    assert run(input_file_path=input_path, output_directory=tmp_path) == 0

    captured = capsys.readouterr()
    assert "Bad load specified" not in captured.out
    assert (tmp_path / "Gfunction.csv").is_file()
    assert (tmp_path / "SimulationSummary.json").is_file()


def test_blank_standalone_field_id_is_diagnosed_before_output(tmp_path: Path) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "pre_designed_manual.json")
    data["ground_heat_exchangers"] = {" ": _first_ghe(data)}
    source = tmp_path / "input.json"
    source.write_text(dumps(data))
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "results")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert "non-whitespace" in result.output
    assert not (tmp_path / "results").exists()


def test_cli_reads_utf8_bom_in_inputs_and_summaries(tmp_path: Path) -> None:
    source = tmp_path / "model.json"
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    source.write_text(demo.read_text(), encoding="utf-8-sig")
    runner = CliRunner()
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path)]):
        result = runner.invoke(run_manager_from_cli, args)
        assert result.exit_code == 0, result.output
    summary = tmp_path / "SimulationSummary.json"
    summary.write_text(summary.read_text(), encoding="utf-8-sig")
    result = runner.invoke(run_manager_from_cli, ["--convert", "IDF", str(summary)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out.idf").is_file()


@pytest.mark.parametrize("method", ["hybrid", "hourly", "load_aggregation_hourly"])
def test_standalone_sizing_checks_requested_load_method(tmp_path: Path, method: str) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json")
    data["simulation_control"]["load_method"] = method
    source = tmp_path / "design.json"
    source.write_text(dumps(data))
    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(source)])
    assert result.exit_code == (0 if method == "hybrid" else 1)
    if method != "hybrid":
        assert "Standalone sizing uses the hybrid load method" in result.output


@pytest.mark.parametrize(
    ("demo", "x", "y", "minimum", "maximum"),
    [("rectangle", 10, 10, 6, 6), ("bi_rectangle", 10, 4, 5, 7), ("bi_zoned_rectangle", 10, 4, 5, 7)],
)
def test_validation_detects_empty_rectangular_layouts(
    tmp_path: Path, demo: str, x: float, y: float, minimum: float, maximum: float
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"find_design_{demo}_single_u_tube.json")
    layout = _first_ghe(data)["borefield_layout_constraints"]
    layout.update(length_m=x, width_m=y, minimum_borehole_spacing_m=minimum)
    for key in layout:
        if key.startswith("maximum_borehole_spacing"):
            layout[key] = maximum
    source = tmp_path / "design.json"
    source.write_text(dumps(data))
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "out")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert "No rectangular layout can span" in result.output
    layout.update(length_m=30, width_m=30)
    assert validate_input_data(data) == []


def test_cli_reports_standalone_sizing_failure(tmp_path: Path) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json")
    _first_ghe(data)["design"].update(maximum_borehole_count=1, continue_if_design_unmet=False)
    source = tmp_path / "limited.json"
    source.write_text(dumps(data))
    output = tmp_path / "results"
    result = CliRunner().invoke(run_manager_from_cli, [str(source), str(output)])
    assert result.exit_code == 1
    assert "requires more or deeper boreholes" in result.output
    assert "Error: Search failed" in result.output
    assert isinstance(result.exception, SystemExit)
    assert not output.exists()


@pytest.mark.parametrize("spacing", [0, 0.01])
def test_validation_detects_duplicate_fixed_boreholes(spacing: float) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "pre_designed_manual.json")
    field = _first_ghe(data)["fixed_borefield"]
    field["borehole_coordinates_m"].append({"x": spacing, "y": 0})
    assert "duplicate boreholes" in validate_input_data(data)[0].message


def test_validation_rejects_pipe_just_outside_borehole() -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "pre_designed_manual.json")
    ghe = _first_ghe(data)
    pipe = ghe["pipe"]
    pipe["shank_spacing_m"] = ghe["borehole"]["diameter_m"] - 2 * pipe["outer_diameter_m"] + 4e-10
    assert "pipe does not fit" in validate_input_data(data)[0].message


def test_fixed_field_ignores_spacing_on_single_borehole_axis(tmp_path: Path) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "pre_designed_rectangle.json")
    _first_ghe(data)["fixed_borefield"].update(borehole_count_x=1, borehole_spacing_x_m=0)
    source = tmp_path / "single-row.json"
    source.write_text(dumps(data))
    assert run(source, tmp_path) == 0


@pytest.mark.parametrize(
    ("demo_name", "filename"),
    [
        ("pre_designed_manual", "SimulationSummary.json"),
        ("find_design_near_square_single_u_tube", "SimulationSummary.json"),
        ("simulate_1_pipe_1_ghe_1_bldg_district", "simulation.csv"),
        ("Network_Sizing_3GHE_6HP_BUPCRS", "coordinates.json"),
        ("Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated", "minimum_system_coordinates.json"),
    ],
)
def test_cli_refuses_to_overwrite_its_input(tmp_path: Path, demo_name: str, filename: str) -> None:
    demo = Path(__file__).parents[2] / "demos" / f"{demo_name}.json"
    original = dumps(load_input_file(demo)).encode()
    input_path = tmp_path / filename
    input_path.write_bytes(original)

    result = CliRunner().invoke(run_manager_from_cli, [str(input_path), str(tmp_path)])

    assert result.exit_code == 1
    assert "would overwrite input file" in result.output
    assert str(input_path) in result.output
    assert input_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [input_path]


@pytest.mark.parametrize(
    ("demo", "collection", "key", "filename"),
    [
        ("find_design_rectangle_single_u_tube_bldg_loads", "buildings", "total_load_source", "Loadings.csv"),
        (
            "find_design_bi_rectangle_constrained_single_u_tube_loads_path",
            "ground_heat_exchangers",
            "loads",
            "Gfunction.csv",
        ),
        ("simulate_1_pipe_1_ghe_1_bldg_district", "buildings", "heating_load_source", "model.csv"),
        ("Network_Sizing_3GHE_6HP_BUPCRS", "buildings", "cooling_load_source", "Search_Summary.csv"),
        (
            "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated",
            "buildings",
            "heating_load_source",
            "minimum_system_search.csv",
        ),
    ],
)
def test_cli_preserves_referenced_load_csv(tmp_path: Path, demo: str, collection: str, key: str, filename: str) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    source = next(iter(data[collection].values()))[key]
    original = Path(source["file_path"]).read_bytes()
    output = tmp_path / "results"
    output.mkdir()
    csv_path = output / filename
    csv_path.write_bytes(original)
    source["file_path"] = str(csv_path.relative_to(tmp_path))
    input_path = tmp_path / "model.json"
    input_path.write_text(dumps(data))

    result = CliRunner().invoke(run_manager_from_cli, [str(input_path), str(output)])

    assert result.exit_code == 1
    assert "would overwrite input file" in result.output
    assert str(csv_path) in result.output
    assert csv_path.read_bytes() == original
    assert list(output.iterdir()) == [csv_path]


@pytest.mark.parametrize("link_to", [Path.symlink_to, Path.hardlink_to], ids=["symlink", "hardlink"])
@pytest.mark.parametrize("protected_name", ["input.json", "ground.csv"])
def test_multi_field_collision_preserves_earlier_outputs(tmp_path: Path, link_to, protected_name: str) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "find_design_bi_rectangle_constrained_single_u_tube_loads_path.json")
    source = data["ground_heat_exchangers"]["ghe1"]["loads"]
    csv_path = tmp_path / "ground.csv"
    csv_path.write_bytes(Path(source["file_path"]).read_bytes())
    source["file_path"] = csv_path.name
    fixed = load_input_file(demos / "pre_designed_manual.json")
    data["ground_heat_exchangers"]["second"] = fixed["ground_heat_exchangers"]["ghe1"]
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    protected_path = tmp_path / protected_name
    original = protected_path.read_bytes()
    later_directory = tmp_path / "2-second"
    later_directory.mkdir()
    alias = later_directory / "Gfunction.csv"
    try:
        link_to(alias, protected_path)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:  # Windows symlink privilege is unavailable.
            pytest.skip(str(error))
        raise

    assert run(input_path, tmp_path) == 1
    assert protected_path.read_bytes() == original
    assert not (tmp_path / "1-ghe1").exists()
    assert list(later_directory.iterdir()) == [alias]


def test_same_summary_name_is_safe_in_another_directory(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    input_path = tmp_path / "SimulationSummary.json"
    input_path.write_bytes(demo.read_bytes())
    output_directory = tmp_path / "results"

    assert run(input_path, output_directory) == 0
    assert input_path.read_bytes() == demo.read_bytes()
    assert "g_values" in loads((output_directory / input_path.name).read_text())


def test_district_keeps_timeseries_when_input_is_named_search_summary(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "Network_Sizing_3GHE_6HP_BUPCRS.json"
    data = load_input_file(demo)
    data["simulation_control"]["simulation_years"] = 1
    source = tmp_path / "Search_Summary.json"
    source.write_text(dumps(data))
    assert run(source, tmp_path) == 0
    for filename, first_column in (
        ("Search_Summary_results.csv", "Simulation: Elapsed Time [h]"),
        ("Search_Summary.csv", "Search: Iteration [-]"),
    ):
        with (tmp_path / filename).open(newline="") as stream:
            assert next(csv.reader(stream))[0] == first_column


def test_fixed_field_protects_its_unused_load_csv(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    data = load_input_file(demo)
    csv_path = tmp_path / "Gfunction.csv"
    csv_path.write_text("original\n")
    data["ground_heat_exchangers"]["ghe1"]["loads"] = {
        "file_path": csv_path.name,
        "column_number": 0,
        "value_units": "W",
    }
    input_path = tmp_path / "model.json"
    input_path.write_text(dumps(data))

    assert run(input_path, tmp_path) == 1
    assert not (tmp_path / "SimulationSummary.json").exists()
    output = tmp_path / "results"
    assert run(input_path, output) == 0
    assert (output / csv_path.name).is_file()
    assert csv_path.read_text() == "original\n"


def test_idf_conversion_uses_requested_output_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    demo = Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json"
    source = tmp_path / "design"
    assert run(demo, source) == 0
    args = ["--convert", "IDF", str(source / "SimulationSummary.json")]
    runner = CliRunner()

    result = runner.invoke(run_manager_from_cli, [*args, "exports/idf"])

    assert result.exit_code == 0, result.output
    assert not (source / "out.idf").exists()
    exported = (tmp_path / "exports" / "idf" / "out.idf").read_bytes()
    assert b"GroundHeatExchanger:ResponseFactors," in exported
    fields = [line.split("!")[0] for line in exported.decode().splitlines()]
    objects = {}
    for block in "".join(fields).split(";"):
        if block.strip():
            kind, *values = (field.strip() for field in block.split(","))
            objects[kind] = values
    system = objects["GroundHeatExchanger:System"]
    factors = objects["GroundHeatExchanger:ResponseFactors"]
    assert system[5] == objects[system[4]][0]
    assert system[8] == factors[0]
    assert factors[1] == objects["GroundHeatExchanger:Vertical:Properties"][0]

    result = runner.invoke(run_manager_from_cli, args)
    assert result.exit_code == 0, result.output
    assert (source / "out.idf").read_bytes() == exported


def _idf_g_values(idf_path: Path) -> list[float]:
    lines = idf_path.read_text().splitlines()
    return [float(line.split("!")[0].strip(" ,;")) for line in lines if "!- g-Function g Value" in line]


@pytest.mark.parametrize("records_file", [True, False], ids=["recorded-name", "legacy-suffix"])
def test_idf_conversion_uses_the_summarys_g_function(tmp_path: Path, records_file: bool) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json"
    assert run(demo, tmp_path) == 0
    summary = loads((tmp_path / "SimulationSummary.json").read_text())
    assert summary["g_function_file"] == "Gfunction.csv"
    rows = list(csv.reader((tmp_path / "Gfunction.csv").open(newline="")))
    # Design B has a distinct g-function; the unsuffixed file belongs to another design.
    design_b = [rows[0], *([x, str(float(g) + 1.0), wall] for x, g, wall in rows[1:])]
    with (tmp_path / "Gfunction_B.csv").open("w", newline="") as f:
        csv.writer(f).writerows(design_b)
    summary["g_function_file"] = "Gfunction_B.csv"
    if not records_file:
        del summary["g_function_file"]
    (tmp_path / "SimulationSummary_B.json").write_text(dumps(summary))

    result = CliRunner().invoke(
        run_manager_from_cli, ["--convert", "IDF", str(tmp_path / "SimulationSummary_B.json"), str(tmp_path / "b")]
    )

    assert result.exit_code == 0, result.output
    assert _idf_g_values(tmp_path / "b" / "out.idf") == [float(row[1]) for row in design_b[1:]]


def test_idf_conversion_reads_quoted_g_function_headers(tmp_path: Path) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "find_design_near_square_single_u_tube.json")
    data["ground_heat_exchangers"] = {"North, Loop": data["ground_heat_exchangers"]["ghe1"]}
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    assert run(input_path, tmp_path / "design") == 0
    with (tmp_path / "design" / "Gfunction.csv").open(newline="") as f:
        header, *rows = csv.reader(f)
    assert header[0] == "North, Loop: Log Time Ratio [-]"

    result = CliRunner().invoke(
        run_manager_from_cli, ["--convert", "IDF", str(tmp_path / "design" / "SimulationSummary.json"), str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert _idf_g_values(tmp_path / "out.idf") == [float(row[1]) for row in rows]


def test_idf_conversion_preserves_headerless_and_close_time_points(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    assert run(demo, tmp_path) == 0
    csv_path = tmp_path / "Gfunction.csv"
    csv_path.write_text("\n-12.34562,0.1234567\n-12.34561,0.7654321\n", encoding="utf-8-sig")
    args = ["--convert", "IDF", str(tmp_path / "SimulationSummary.json")]
    result = CliRunner().invoke(run_manager_from_cli, args)
    assert result.exit_code == 0, result.output
    exported = tmp_path / "out.idf"
    assert _idf_g_values(exported) == [0.1234567, 0.7654321]
    time_fields = [line.split("!")[0] for line in exported.read_text().splitlines() if "!- g-Function Ln" in line]
    assert [float(field.strip(" ,")) for field in time_fields] == [-12.34562, -12.34561]

    csv_path.write_text("ln(t/ts),g\n-12.34,1\n-12.34,2\n")
    result = CliRunner().invoke(run_manager_from_cli, [*args, str(tmp_path / "invalid")])
    assert result.exit_code == 1
    assert "line 3 needs a strictly increasing" in result.output
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        ("abc,xyz,1", "line 3 needs finite ln(t/ts) and g values (found ['abc', 'xyz'])"),
        ("-15.2,nan,1", "line 3 needs finite ln(t/ts) and g values (found ['-15.2', 'nan'])"),
        ("-15.2", "line 3 needs finite ln(t/ts) and g values (found ['-15.2'])"),
        (None, "contains no g-function values"),
    ],
    ids=["text", "nan", "short-row", "header-only"],
)
def test_idf_conversion_rejects_invalid_g_function_values(tmp_path: Path, bad_row: str | None, message: str) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    assert run(demo, tmp_path) == 0
    lines = (tmp_path / "Gfunction.csv").read_text().splitlines()
    lines = [lines[0]] if bad_row is None else [*lines[:2], bad_row, *lines[3:]]
    (tmp_path / "Gfunction.csv").write_text("\n".join(lines) + "\n")

    result = CliRunner().invoke(
        run_manager_from_cli, ["--convert", "IDF", str(tmp_path / "SimulationSummary.json"), str(tmp_path / "idf")]
    )

    assert result.exit_code == 1
    assert message in result.output
    assert not (tmp_path / "idf" / "out.idf").exists()


@pytest.mark.parametrize(
    ("demo", "blocked", "message"),
    [
        ("pre_designed_manual.json", "Gfunction.csv", "is a directory"),
        ("find_design_near_square_single_u_tube.json", "Loadings.csv", "is a directory"),
        ("pre_designed_manual.json", None, "is not a directory"),
    ],
    ids=["fixed-field", "sized-field", "output-directory-is-a-file"],
)
def test_unwritable_output_stops_run_before_writing(tmp_path: Path, demo: str, blocked: str | None, message: str):
    output_directory = tmp_path / "results"
    if blocked is None:
        output_directory.write_text("not a directory")
    else:
        (output_directory / blocked).mkdir(parents=True)
        (output_directory / "SimulationSummary.json").write_text("previous")
    runner = CliRunner()

    result = runner.invoke(
        run_manager_from_cli, [str(Path(__file__).parents[2] / "demos" / demo), str(output_directory)]
    )

    assert result.exit_code == 1
    assert message in result.output
    if blocked is None:
        assert output_directory.read_text() == "not a directory"
    else:
        assert {path.name for path in output_directory.iterdir()} == {blocked, "SimulationSummary.json"}
        assert (output_directory / "SimulationSummary.json").read_text() == "previous"


@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="root may write read-only files")
@pytest.mark.parametrize(
    ("demo", "read_only", "message"),
    [
        ("pre_designed_manual.json", "Gfunction.csv", "Gfunction.csv' is read-only"),
        ("find_design_near_square_single_u_tube.json", "Gfunction.csv", "Gfunction.csv' is read-only"),
        pytest.param(
            "find_design_near_square_single_u_tube.json",
            ".",
            "is not writable",
            # Windows does not stop file creation in a read-only directory.
            marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX directory permissions"),
        ),
    ],
    ids=["fixed-field", "sized-field", "read-only-directory"],
)
def test_read_only_output_stops_run_before_writing(tmp_path: Path, demo: str, read_only: str, message: str):
    output_directory = tmp_path / "results"
    output_directory.mkdir()
    (output_directory / "SimulationSummary.json").write_text("previous")
    (output_directory / "Gfunction.csv").write_text("previous")
    locked = output_directory / read_only
    mode = locked.stat().st_mode
    locked.chmod(0o555 if locked.is_dir() else 0o444)
    try:
        result = CliRunner().invoke(
            run_manager_from_cli, [str(Path(__file__).parents[2] / "demos" / demo), str(output_directory)]
        )
    finally:
        locked.chmod(mode)

    assert result.exit_code == 1
    assert message in result.output
    assert {path.name for path in output_directory.iterdir()} == {"SimulationSummary.json", "Gfunction.csv"}
    assert (output_directory / "SimulationSummary.json").read_text() == "previous"
    assert (output_directory / "Gfunction.csv").read_text() == "previous"


@pytest.mark.parametrize("link", ["symlink", "hardlink", "dangling-symlink"])
def test_linked_output_stops_run_before_writing(tmp_path: Path, link: str) -> None:
    # A load file elsewhere, linked from the output directory, must not take the run's results.
    retained = tmp_path / "data" / "retained.csv"
    retained.parent.mkdir()
    if link != "dangling-symlink":
        retained.write_text("load\n1\n")
    output_directory = tmp_path / "results"
    output_directory.mkdir()
    output = output_directory / "Gfunction.csv"
    try:
        if link == "hardlink":
            os.link(retained, output)
        else:
            output.symlink_to(retained)
    except OSError as error:
        pytest.skip(f"Cannot create a {link} here: {error}")

    result = CliRunner().invoke(
        run_manager_from_cli,
        [str(Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"), str(output_directory)],
    )

    assert result.exit_code == 1
    assert f"Output '{output}' is a link to another file" in result.output
    assert [path.name for path in output_directory.iterdir()] == ["Gfunction.csv"]
    if link == "dangling-symlink":
        assert not retained.exists()
    else:
        assert retained.read_text() == "load\n1\n"


def _size_small_double_u_tube_field(output_directory: Path, arrangement: str = "double_u_tube_parallel") -> None:
    data = loads((Path(__file__).parents[2] / "demos" / "find_design_near_square_double_u_tube.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    field["pipe"]["arrangement"] = arrangement
    # Small loads size quickly.
    field["loads"]["heat_transfer_rate_values_w"] = [
        0.01 * value for value in field["loads"]["heat_transfer_rate_values_w"]
    ]
    output_directory.mkdir(parents=True, exist_ok=True)
    input_path = output_directory / "double_u.json"
    input_path.write_text(dumps(data))
    assert run(input_path, output_directory) == 0


@pytest.mark.parametrize(
    ("arrangement", "u_tube_share"), [("double_u_tube_parallel", 0.5), ("double_u_tube_series", 1)]
)
def test_summaries_report_the_reynolds_number_in_each_u_tube(tmp_path: Path, arrangement: str, u_tube_share: float):
    _size_small_double_u_tube_field(tmp_path, arrangement)
    system = loads((tmp_path / "SimulationSummary.json").read_text())["ghe_system"]
    mass_flow = u_tube_share * system["fluid_mass_flow_rate_per_borehole"]["value"]
    diameter = system["pipe_geometry"]["pipe_inner_diameter"]["value"]
    expected = 4 * mass_flow / (np.pi * diameter * system["fluid_viscosity"]["value"])

    assert system["reynolds_number"] == pytest.approx(expected)
    assert re.search(rf"Reynold's Number:\s+{round(expected)}\n", (tmp_path / "SimulationSummary.txt").read_text())


def test_idf_conversion_requires_the_equivalent_u_tube_model(tmp_path: Path) -> None:
    _size_small_double_u_tube_field(tmp_path)
    summary_path = tmp_path / "SimulationSummary.json"
    summary = loads(summary_path.read_text())
    assert summary["idf_system"]["pipe_geometry"] != summary["ghe_system"]["pipe_geometry"]
    # Summaries written before IDF export recorded the equivalent model describe only the physical double U-tube.
    del summary["idf_system"]
    summary_path.write_text(dumps(summary))

    result = CliRunner().invoke(run_manager_from_cli, ["--convert", "IDF", str(summary_path)])

    assert result.exit_code == 1
    assert "Regenerate it from the original input" in result.output
    assert not (tmp_path / "out.idf").exists()


def test_idf_conversion_rejects_directory_target(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    assert run(demo, tmp_path) == 0
    (tmp_path / "idf" / "out.idf").mkdir(parents=True)

    result = CliRunner().invoke(
        run_manager_from_cli, ["--convert", "IDF", str(tmp_path / "SimulationSummary.json"), str(tmp_path / "idf")]
    )

    assert result.exit_code == 1
    assert "out.idf' is a directory" in result.output


@pytest.mark.parametrize("directory", [None, "exports"])
def test_idf_conversion_preserves_its_input(tmp_path: Path, directory: str | None) -> None:
    summary = tmp_path / "SimulationSummary.json"
    summary.write_text("{}")
    args = ["--convert", "IDF", str(summary)]
    destination = tmp_path
    if directory is not None:
        destination = tmp_path / directory
        destination.mkdir()
        args.append(str(destination))
    target = destination / "out.idf"
    target.hardlink_to(summary)
    original = summary.read_bytes()

    result = CliRunner().invoke(run_manager_from_cli, args)

    assert result.exit_code == 1
    assert "would overwrite input file" in result.output
    assert summary.read_bytes() == original


def test_fixed_field_with_one_building_exports_same_g_function(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "pre_designed_manual.json"
    field_only = tmp_path / "field_only"
    assert run(demo, field_only) == 0

    data = loads(demo.read_text())
    data["buildings"] = {
        "building1": {"total_load_source": {"file_path": "unused.csv", "column_number": 0, "value_units": "W"}}
    }
    input_path = tmp_path / "with_building.json"
    input_path.write_text(dumps(data))
    with_building = tmp_path / "with_building"

    assert run(input_path, with_building) == 0
    for filename in ("Gfunction.csv", "SimulationSummary.json"):
        assert (with_building / filename).read_bytes() == (field_only / filename).read_bytes()


def test_standalone_run_preserves_each_fields_outputs(tmp_path: Path) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = loads((demos / "find_design_near_square_single_u_tube.json").read_text())
    sized = data["ground_heat_exchangers"]["ghe1"]
    fixed = loads((demos / "pre_designed_manual.json").read_text())["ground_heat_exchangers"]["ghe1"]
    shorter = {**fixed, "fixed_borefield": {**fixed["fixed_borefield"], "active_borehole_length_m": 90}}
    data["ground_heat_exchangers"] = {"North/Loop": fixed, "North Loop": shorter, "South": sized}
    input_path = tmp_path / "fields.json"
    input_path.write_text(dumps(data))
    output = tmp_path / "results"

    assert run(input_path, output) == 0
    assert {p.name for p in output.iterdir()} == {"1-North_Loop", "2-North_Loop", "3-South"}
    fixed_outputs = {"SimulationSummary.json", "Gfunction.csv"}
    sized_outputs = fixed_outputs | {
        "SimulationSummary.txt",
        "BoreFieldData.csv",
        "Loadings.csv",
        "TimeDependentValues.csv",
    }
    for directory, name, expected in (
        ("1-North_Loop", "North/Loop", fixed_outputs),
        ("2-North_Loop", "North Loop", fixed_outputs),
        ("3-South", "South", sized_outputs),
    ):
        folder = output / directory
        assert {p.name for p in folder.iterdir()} == expected
        with (folder / "Gfunction.csv").open(newline="") as f:
            assert next(csv.reader(f))[0] == f"{name}: Log Time Ratio [-]"

    first = loads((output / "1-North_Loop" / "SimulationSummary.json").read_text())
    second = loads((output / "2-North_Loop" / "SimulationSummary.json").read_text())
    assert first["log_time"] != second["log_time"]
    assert "ghe_system" in loads((output / "3-South" / "SimulationSummary.json").read_text())


@pytest.mark.parametrize(
    ("demo_name", "ghe_name"),
    [
        ("find_design_rectangle_single_u_tube_bldg_loads.json", "ghe1"),
        ("Network_Sizing_3GHE_6HP_BUPCRS.json", "ghe_2"),
    ],
)
def test_rejects_conflicting_sizing_load_sources(tmp_path: Path, demo_name: str, ghe_name: str) -> None:
    data = loads((Path(__file__).parents[2] / "demos" / demo_name).read_text())
    assert not validate_input_data(data)
    data["ground_heat_exchangers"][ghe_name]["loads"] = {
        "file_path": "ground.csv",
        "column_number": 0,
        "value_units": "W",
    }

    (diagnostic,) = validate_input_data(data)
    assert ghe_name in diagnostic.message
    assert "building loads" in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


@pytest.mark.parametrize("ghe_1_continues", [False, True])
def test_district_sizing_honors_continue_if_design_unmet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ghe_1_continues: bool
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "Network_Sizing_3GHE_6HP_RowWise.json")
    # No field can keep the entering fluid temperature within this narrow band.
    for building in data["buildings"].values():
        building["minimum_entering_fluid_temperature_c"] = 15.0
        building["maximum_entering_fluid_temperature_c"] = 20.0
    for name, ghe in data["ground_heat_exchangers"].items():
        ghe["design"]["continue_if_design_unmet"] = ghe_1_continues or name != "ghe_1"
    input_path = tmp_path / "district.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"

    if ghe_1_continues:
        with pytest.warns(RuntimeWarning, match="Reporting the maximum-height design"):
            assert run(input_path, output_directory) == 0
        assert (output_directory / "Search_Summary.csv").is_file()
    else:
        assert run(input_path, output_directory) == 1
        message = capsys.readouterr().err
        assert "District design exceeds a building temperature limit" in message
        assert "because ghe_1 sets design.continue_if_design_unmet to false" in message
        assert not output_directory.exists()


def test_district_sizing_requires_a_building_eft_limit(tmp_path: Path) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "Network_Sizing_3GHE_6HP_RowWise.json")
    for building in data["buildings"].values():
        building.pop("minimum_entering_fluid_temperature_c")
        building.pop("maximum_entering_fluid_temperature_c")

    (diagnostic,) = validate_input_data(data)
    assert "District sizing requires" in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()

    # One limit on one building is enough, and fixed-field district simulations need none.
    next(iter(data["buildings"].values()))["maximum_entering_fluid_temperature_c"] = 35.0
    assert not validate_input_data(data)
    simulation = load_input_file(demos / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
    assert not validate_input_data(simulation)


def _district_without_buildings() -> dict:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json")
    del data["buildings"]
    network = data["network"]
    network["stations"] = [{"component_id": "ghe1"}, {"component_id": "hx1"}]
    segment = network["segments"][0]
    network["segments"] = [
        {**segment, "id": "ghe_to_hx", "from_component_id": "ghe1", "to_component_id": "hx1"},
        {**segment, "id": "hx_to_ghe", "from_component_id": "hx1", "to_component_id": "ghe1"},
    ]
    network["component_pumps"] = {}
    del network["pumps"]["network_pump_building1"]
    return data


def test_district_without_buildings_runs_district_simulation(tmp_path: Path) -> None:
    data = _district_without_buildings()
    assert not validate_input_data(data)
    input_path = tmp_path / "district.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"

    assert run(input_path, output_directory) == 0
    assert {path.name for path in output_directory.iterdir()} == {"district.csv"}
    results = pd.read_csv(output_directory / "district.csv")
    assert "ghe1: Entering Fluid Temperature [C]" in results.columns
    assert len(results) == HOURS_IN_YEAR


def test_district_without_buildings_cannot_size_fields() -> None:
    data = _district_without_buildings()
    demos = Path(__file__).parents[2] / "demos"
    sizing = load_input_file(demos / "find_design_near_square_single_u_tube.json")["ground_heat_exchangers"]["ghe1"]
    field = data["ground_heat_exchangers"]["ghe1"]
    del field["fixed_borefield"]
    field.update(design=sizing["design"], borefield_layout_constraints=sizing["borefield_layout_constraints"])
    data["simulation_control"]["search_method"] = "nelder_mead"

    (diagnostic,) = validate_input_data(data)
    assert "District sizing requires" in diagnostic.message
    field["loads"] = sizing["loads"]
    (diagnostic,) = validate_input_data(data)
    assert "district sizing uses building loads" in diagnostic.message


def test_parametric_study_requires_a_network(tmp_path: Path) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "find_design_near_square_single_u_tube.json")
    study = load_input_file(demos / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json")["parametric_study"]
    data["parametric_study"] = {
        "study_type": "enumerate",
        "ground_heat_exchanger_ids_to_modify": ["ghe1"],
        "grout_thermal_conductivities_w_per_m_k": study["grout_thermal_conductivities_w_per_m_k"],
    }

    (diagnostic,) = validate_input_data(data)
    assert "requires a district network" in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


def test_simulation_only_search_rejects_unsized_district_fields(tmp_path: Path) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "Network_Sizing_3GHE_6HP_RowWise.json")
    data["simulation_control"]["search_method"] = "simulation_only"

    (diagnostic,) = validate_input_data(data)
    assert "'simulation_only' cannot size ghe_1, ghe_2, ghe_3" in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ground_heat_exchanger_ids_to_modify": ["ghe_1", "no_such_ghe"]}, "lists no_such_ghe, which is not"),
        ({"ground_heat_exchanger_ids_to_modify": ["bldg_2_zone_1"]}, "lists bldg_2_zone_1, which is not"),
        ({"updated_topology": [[], [["no_such_station", "ghe_1"]]]}, "option 2: Unknown topology component"),
        ({"updated_topology": [[["ghe_1", "no_such_station"]]]}, "option 1: Unknown preceding topology component"),
        ({"updated_topology": [[["ghe_1", "ghe_3"], ["ghe_3", "ghe_1"]]]}, "option 1: The updated topology contains"),
    ],
    ids=["unknown-ghe", "building-as-ghe", "unknown-station", "unknown-predecessor", "cycle"],
)
def test_parametric_study_ids_are_validated(tmp_path: Path, change: dict, message: str) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json")
    assert not validate_input_data(data)
    data["parametric_study"].update(change)

    (diagnostic,) = validate_input_data(data)
    assert message in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


def test_parametric_pipe_sizes_reject_coaxial_targets() -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json")
    coaxial = load_input_file(demos / "find_design_near_square_coaxial.json")["ground_heat_exchangers"]["ghe1"]["pipe"]
    data["ground_heat_exchangers"]["ghe_2"]["pipe"] = coaxial

    (diagnostic,) = validate_input_data(data)
    assert "varies U-tube diameters, but ghe_2 uses a coaxial pipe" in diagnostic.message
    del data["parametric_study"]["pipe_inner_outer_diameters_m"]
    assert not validate_input_data(data)


# Python reads the floats as nonfinite and keeps the integer exact, but no calculation can use either.
@pytest.mark.parametrize("literal", ["1e400", "-1e400", "NaN", "Infinity", "9" * 400])
@pytest.mark.parametrize("component", ["ground_heat_exchangers", "buildings"])
def test_inline_loads_must_be_finite(tmp_path: Path, literal: str, component: str) -> None:
    demos = Path(__file__).parents[2] / "demos"
    demo = (
        "find_design_near_square_single_u_tube.json"
        if component == "ground_heat_exchangers"
        else ("find_design_rectangle_single_u_tube_bldg_loads.json")
    )
    data = load_input_file(demos / demo)
    if component == "ground_heat_exchangers":
        source, pointer = data["ground_heat_exchangers"]["ghe1"]["loads"], "/ground_heat_exchangers/ghe1/loads"
    else:
        source = data["buildings"]["building1"]["total_load_source"]
        for key in ("file_path", "column_number"):
            source.pop(key)
        source["heat_transfer_rate_values_w"] = [1000.0] * HOURS_IN_YEAR
        pointer = "/buildings/building1/total_load_source"
    source["heat_transfer_rate_values_w"][5] = 987654.321
    text = dumps(data).replace("987654.321", literal)
    input_path = tmp_path / "input.json"
    input_path.write_text(text)

    # The load source's variants report the same value again, after it.
    diagnostic = validate_input_data(loads(text))[0]
    assert diagnostic.pointer == f"{pointer}/heat_transfer_rate_values_w/5"
    assert diagnostic.message.endswith("is not of type 'number'")
    assert "Use a finite number within the range of a double-precision float." in diagnostic.suggestions
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


def _swap(mapping: dict, first: str, second: str) -> None:
    mapping[first], mapping[second] = mapping[second], mapping[first]


@pytest.mark.parametrize(
    ("demo", "change", "message"),
    [
        (
            "find_design_near_square_single_u_tube",
            lambda ghe, _data: _swap(ghe["pipe"], "inner_diameter_m", "outer_diameter_m"),
            "GHE 'ghe1' requires a pipe inner_diameter_m below its outer_diameter_m (found 0.04216 m and 0.03404 m).",
        ),
        (
            "find_design_near_square_coaxial",
            lambda ghe, _data: _swap(ghe["pipe"], "inner_pipe_outer_diameter_m", "outer_pipe_inner_diameter_m"),
            "GHE 'ghe1' requires coaxial pipe diameters that increase from inner_pipe_inner_diameter_m to "
            "outer_pipe_outer_diameter_m",
        ),
        (
            "find_design_near_square_single_u_tube",
            lambda ghe, _data: _swap(
                ghe["design"], "minimum_active_borehole_length_m", "maximum_active_borehole_length_m"
            ),
            "GHE 'ghe1' has a minimum_active_borehole_length_m of 135 m, above its maximum_active_borehole_length_m of "
            "60 m.",
        ),
        (
            "find_design_near_square_single_u_tube",
            lambda ghe, _data: ghe["design"].update(minimum_entering_fluid_temperature_c=35),
            "GHE 'ghe1' design has a minimum_entering_fluid_temperature_c of 35 °C, which must be below its "
            "maximum_entering_fluid_temperature_c of 35 °C.",
        ),
        (
            "Network_Sizing_3GHE_6HP_BUPCRS",
            lambda _ghe, data: data["buildings"]["bldg_1_zone_1"].update(minimum_entering_fluid_temperature_c=40),
            "Building 'bldg_1_zone_1' has a minimum_entering_fluid_temperature_c of 40 °C",
        ),
    ],
    ids=["u-tube-diameters", "coaxial-diameters", "lengths", "ghe-temperatures", "building-temperatures"],
)
def test_validation_requires_ordered_limits_and_diameters(demo: str, change, message: str) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    change(next(iter(data["ground_heat_exchangers"].values())), data)

    (diagnostic,) = validate_input_data(data)

    assert message in diagnostic.message


@pytest.mark.parametrize(
    ("demo", "path"),
    [
        ("find_design_near_square_single_u_tube", ("grout", "thermal_conductivity_w_per_m_k")),
        ("find_design_near_square_single_u_tube", ("pipe", "inner_diameter_m")),
        ("find_design_near_square_single_u_tube", ("borehole", "diameter_m")),
        ("find_design_near_square_single_u_tube", ("design", "maximum_active_borehole_length_m")),
        ("find_design_near_square_coaxial", ("pipe", "inner_pipe_inner_diameter_m")),
        ("pre_designed_manual", ("fixed_borefield", "active_borehole_length_m")),
    ],
)
def test_validation_requires_positive_borehole_quantities(demo: str, path: tuple[str, str]) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    section, key = path
    next(iter(data["ground_heat_exchangers"].values()))[section][key] = 0

    diagnostic = validate_input_data(data)[0]

    # A field in one of several variants is reported on the variant's object, with the bound among the suggestions.
    assert f"/{section}" in diagnostic.pointer
    assert any(
        "0 is less than or equal to the minimum of 0" in text for text in (diagnostic.message, *diagnostic.suggestions)
    )


@pytest.mark.parametrize(
    ("demo", "count", "message"),
    [
        ("find_design_near_square_single_u_tube", 9, None),
        ("find_design_near_square_single_u_tube", 9.5, "9.5 is not of type 'integer'"),
        ("find_design_near_square_single_u_tube", 0, "0 is less than the minimum of 1"),
        ("find_design_rowwise_single_u_tube", 9, "its rowwise layout is sized by borehole spacing"),
    ],
)
def test_validation_checks_maximum_borehole_count(demo: str, count: float, message: str | None) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    data["ground_heat_exchangers"]["ghe1"]["design"]["maximum_borehole_count"] = count

    diagnostics = validate_input_data(data)

    if message is None:
        assert diagnostics == []
    else:
        assert message in diagnostics[0].message


@pytest.mark.parametrize(
    ("demo", "search_method", "maximums", "message"),
    [
        ("find_design_bi_rectangle_constrained_single_u_tube", None, {"maximum_borehole_spacing_x_m": 25}, "set both"),
        ("find_design_bi_rectangle_constrained_single_u_tube", None, {"maximum_borehole_spacing_y_m": 25}, "set both"),
        ("find_design_bi_rectangle_constrained_single_u_tube", None, {}, None),
        *[
            ("Network_Sizing_3GHE_6HP_BUPCRS", method, maximums, "cannot apply a maximum spacing")
            for method in ("global_bupcrs", "global_bupcrs_br", "nelder_mead")
            for maximums in (
                {"maximum_borehole_spacing_x_m": 8, "maximum_borehole_spacing_y_m": 8},
                {"maximum_borehole_spacing_x_m": 8},
            )
        ],
        ("Network_Sizing_3GHE_6HP_BUPCRS", "global_bupcrs", {}, None),
    ],
)
def test_validation_checks_constrained_maximum_spacings(
    demo: str, search_method: str | None, maximums: dict, message: str | None
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    if search_method is not None:
        data["simulation_control"]["search_method"] = search_method
    ghe = next(iter(data["ground_heat_exchangers"].values()))
    layout = ghe["borefield_layout_constraints"]
    for key in ("maximum_borehole_spacing_x_m", "maximum_borehole_spacing_y_m"):
        layout.pop(key, None)
    layout.update(maximums)

    diagnostics = validate_input_data(data)

    if message is None:
        assert diagnostics == []
    else:
        assert message in diagnostics[0].message


@pytest.mark.parametrize("demo", ["find_design_rowwise_single_u_tube", "Network_Sizing_3GHE_6HP_RowWise"])
@pytest.mark.parametrize(
    ("rotations", "message"),
    [
        ({"rotation_step_degrees": 0}, "0 is less than or equal to the minimum of 0"),
        ({"rotation_step_degrees": -5}, "-5 is less than or equal to the minimum of 0"),
        ({"minimum_rotation_degrees": 10, "maximum_rotation_degrees": 10}, "below its maximum_rotation_degrees"),
        ({"minimum_rotation_degrees": 20, "maximum_rotation_degrees": -20}, "below its maximum_rotation_degrees"),
        ({"minimum_rotation_degrees": -20, "maximum_rotation_degrees": 20, "rotation_step_degrees": 0.5}, None),
    ],
)
def test_validation_requires_a_rotation_range_the_search_can_step_through(
    demo: str, rotations: dict, message: str | None
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    for ghe in data["ground_heat_exchangers"].values():
        ghe["borefield_layout_constraints"].update(rotations)

    diagnostics = validate_input_data(data)

    if message is None:
        assert diagnostics == []
    else:
        # A bound inside a layout variant is reported among the variant's suggestions.
        texts = [text for diagnostic in diagnostics for text in (diagnostic.message, *diagnostic.suggestions)]
        assert any(message in text for text in texts), diagnostics


@pytest.mark.parametrize(("efficiency", "valid"), [(0, False), (-0.1, False), (0.01, True), (1, True)])
def test_validation_requires_a_heat_pump_pump_efficiency_above_zero(efficiency: float, valid: bool) -> None:
    data = load_input_file(
        Path(__file__).parents[2] / "demos" / "BALTIMORE_simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json"
    )
    for heat_pump in data["heat_pumps"].values():
        # Building pump power divides by this efficiency every hour.
        heat_pump["pump_efficiency_fraction"] = efficiency

    diagnostics = validate_input_data(data)

    if valid:
        assert diagnostics == []
    else:
        assert diagnostics[0].pointer.endswith("/pump_efficiency_fraction")
        assert "less than or equal to the minimum of 0" in diagnostics[0].message


@pytest.mark.parametrize("pressure_drop", [-25_000, 0])
def test_heat_pump_map_requires_nonnegative_pressure_loss(pressure_drop: float) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "simulate_1_pipe_1_ghe_1_bldg_district.json")
    data["heat_pumps"]["hp1"]["design_pressure_drop_pa"] = pressure_drop
    diagnostics = validate_input_data(data)
    if pressure_drop < 0:
        assert [item.pointer for item in diagnostics] == ["/heat_pumps/hp1/design_pressure_drop_pa"]
    else:
        assert diagnostics == []


def _first_ghe(data: dict) -> dict:
    return next(iter(data["ground_heat_exchangers"].values()))


def _fixed_rectangle(data: dict) -> dict:
    return next(
        ghe["fixed_borefield"]
        for ghe in data["ground_heat_exchangers"].values()
        if ghe.get("fixed_borefield", {}).get("arrangement") == "rectangle"
    )


DISTRICT_HOURLY = "BALTIMORE_simulate_1_pipe_3_ghe_6_bldg_district_HOURLY"


@pytest.mark.parametrize(
    ("demo", "change", "message"),
    [
        (
            "find_design_near_square_single_u_tube",
            lambda data: _first_ghe(data)["design"].update(minimum_active_borehole_length_m=0),
            "less than or equal to the minimum of 0",
        ),
        (
            "find_design_rowwise_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(rotation_step_degrees=1e-30),
            "too small to advance the row rotation",
        ),
        (
            "find_design_near_square_single_u_tube",
            lambda data: _first_ghe(data).update(design_volumetric_flow_rate_per_borehole_l_per_s=0),
            "less than or equal to the minimum of 0",
        ),
        (
            "find_design_near_square_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(borehole_spacing_m=0),
            "less than or equal to the minimum of 0",
        ),
        (
            "find_design_rectangle_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(minimum_borehole_spacing_m=0),
            "less than or equal to the minimum of 0",
        ),
        (
            "find_design_rectangle_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(
                minimum_borehole_spacing_m=9, maximum_borehole_spacing_m=3
            ),
            "minimum_borehole_spacing_m of 9 m, above its maximum_borehole_spacing_m of 3 m",
        ),
        (
            "find_design_rowwise_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(
                minimum_borehole_spacing_m=30, maximum_borehole_spacing_m=20
            ),
            "above its maximum_borehole_spacing_m of 20 m",
        ),
        (
            "find_design_bi_rectangle_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(minimum_borehole_spacing_m=11),
            "above its maximum_borehole_spacing_x_m of 10 m",
        ),
        (
            "find_design_bi_rectangle_constrained_single_u_tube",
            lambda data: _first_ghe(data)["borefield_layout_constraints"].update(maximum_borehole_spacing_y_m=4),
            "above its maximum_borehole_spacing_y_m of 4 m",
        ),
        (DISTRICT_HOURLY, lambda data: _fixed_rectangle(data).update(borehole_count_x=0), "less than the minimum of 1"),
        (
            DISTRICT_HOURLY,
            lambda data: _fixed_rectangle(data).update(borehole_spacing_y_m=0),
            "requires borehole_spacing_y_m of at least the borehole radius",
        ),
        (
            DISTRICT_HOURLY,
            lambda data: next(iter(data["heat_pumps"].values())).update(design_mass_flow_rate_kg_per_s=0),
            "less than or equal to the minimum of 0",
        ),
        (
            DISTRICT_HOURLY,
            lambda data: next(iter(data["heat_pumps"].values())).update(design_mass_flow_rate_kg_per_s=-1),
            "less than or equal to the minimum of 0",
        ),
    ],
)
def test_validation_rejects_zero_sizes_flows_and_inverted_spacings(demo: str, change, message: str) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    change(data)

    diagnostics = validate_input_data(data)

    # A bound inside a layout or borefield variant is reported among the variant's suggestions.
    texts = [text for diagnostic in diagnostics for text in (diagnostic.message, *diagnostic.suggestions)]
    assert any(message in text for text in texts), diagnostics


@pytest.mark.parametrize("load_method", ["hourly", "hybrid"])
@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (
            {"minimum_curve_temperature_c": 30, "maximum_curve_temperature_c": 0},
            "minimum curve temperature of 30 °C, above its maximum curve temperature of 0 °C.",
        ),
        # The omitted minimum defaults to 10 °C below the undisturbed ground temperature.
        ({"maximum_curve_temperature_c": -40}, "An omitted minimum defaults to 10 °C below"),
        ({"minimum_curve_temperature_c": 5, "maximum_curve_temperature_c": 5}, None),
    ],
)
def test_validation_requires_ordered_heat_pump_curve_limits(
    load_method: str, limits: dict, message: str | None
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{DISTRICT_HOURLY}.json")
    data["simulation_control"]["load_method"] = load_method
    heat_pump_id, heat_pump = next(iter(data["heat_pumps"].items()))
    for key in ("minimum_curve_temperature_c", "maximum_curve_temperature_c"):
        heat_pump["heating_performance"].pop(key, None)
    heat_pump["heating_performance"].update(limits)

    diagnostics = validate_input_data(data)

    if message is None:
        assert diagnostics == []
    else:
        assert diagnostics[0].message.startswith(f"Heat pump '{heat_pump_id}' has a heating_performance minimum")
        assert message in diagnostics[0].message


@pytest.mark.parametrize(
    ("demo", "pipe", "message"),
    [
        (
            "find_design_near_square_single_u_tube",
            {"inner_diameter_m": 0.05, "outer_diameter_m": 0.065},
            "a shank_spacing_m of 0.01856 m and two pipes of outer diameter 0.065 m span 0.1486 m, more than its "
            "borehole diameter_m of 0.14 m",
        ),
        # Touching the borehole wall still fits.
        ("find_design_near_square_single_u_tube", {"shank_spacing_m": 0.14 - 2 * 0.04216}, None),
        (
            "find_design_near_square_single_u_tube",
            {"shank_spacing_m": 0.06},
            "a shank_spacing_m of 0.06 m and two pipes of outer diameter 0.04216 m span 0.1443 m, more than its "
            "borehole diameter_m of 0.14 m",
        ),
        (
            "find_design_near_square_double_u_tube",
            {"shank_spacing_m": 0.01},
            "its four pipes of outer diameter 0.04216 m overlap at a shank_spacing_m of 0.01 m, below the 0.01746 m "
            "they need",
        ),
        ("find_design_near_square_double_u_tube", {"shank_spacing_m": 0.0175}, None),
        (
            "find_design_near_square_coaxial",
            {"outer_pipe_inner_diameter_m": 0.13, "outer_pipe_outer_diameter_m": 0.15},
            "its outer_pipe_outer_diameter_m of 0.15 m exceeds its borehole diameter_m of 0.14 m",
        ),
    ],
)
def test_validation_requires_pipes_inside_the_borehole(demo: str, pipe: dict, message: str | None) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    data["ground_heat_exchangers"]["ghe1"]["pipe"].update(pipe)

    diagnostics = validate_input_data(data)

    if message is None:
        assert diagnostics == []
    else:
        assert diagnostics[0].message == f"GHE 'ghe1' pipe does not fit inside its borehole: {message}."


@pytest.mark.parametrize(("largest_outer", "fits"), [(0.06, True), (0.065, False)])
def test_validation_requires_study_pipes_inside_the_borehole(largest_outer: float, fits: bool) -> None:
    data = load_input_file(
        Path(__file__).parents[2] / "demos" / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Combinatorial.json"
    )
    data["parametric_study"]["pipe_inner_outer_diameters_m"] = [
        {"values": [0.03, 0.05], "parameter_range": False},
        {"values": [0.04, largest_outer], "parameter_range": False},
    ]

    diagnostics = validate_input_data(data)

    if fits:
        assert diagnostics == []
    else:
        assert diagnostics[0].message.startswith(
            f"parametric_study.pipe_inner_outer_diameters_m includes an outer diameter of {largest_outer} m, which "
            "does not fit inside the borehole of GHE 'ghe_1': a shank_spacing_m of 0.01856 m"
        )


@pytest.mark.parametrize("years", [10**400, 2**63])
def test_validation_rejects_integers_beyond_64_bits(years: int) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{DISTRICT_HOURLY}.json")
    # Each year becomes 8760 hourly array entries.
    data["simulation_control"]["simulation_years"] = years

    # The duration variants of simulation_control add a summary of their own after this diagnostic.
    diagnostic = validate_input_data(data)[0]

    assert diagnostic.pointer == "/simulation_control/simulation_years"
    assert diagnostic.message.endswith("is not of type 'integer'")
    assert "Use a whole number within the range of a 64-bit integer." in diagnostic.suggestions


def test_validation_accepts_the_largest_64_bit_integer() -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json")
    data["ground_heat_exchangers"]["ghe1"]["design"]["maximum_borehole_count"] = 2**63 - 1

    assert validate_input_data(data) == []


def test_validation_rejects_nonfinite_numbers_in_any_field() -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json")
    data["ground_heat_exchangers"]["ghe1"]["grout"]["thermal_conductivity_w_per_m_k"] = float("inf")

    (diagnostic,) = validate_input_data(data)

    assert diagnostic.pointer == "/ground_heat_exchangers/ghe1/grout/thermal_conductivity_w_per_m_k"
    assert diagnostic.message == "inf is not of type 'number'"


def test_validate_only_reports_an_integer_too_long_to_read(tmp_path: Path) -> None:
    text = (Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json").read_text()
    key = '"heat_transfer_rate_values_w": ['
    start = text.index(key) + len(key)
    input_path = tmp_path / "input.json"
    input_path.write_text(text[:start] + "9" * 5000 + ", " + text[start:])

    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(input_path)])

    assert result.exit_code == 1
    assert f"Cannot read JSON input '{input_path}': Exceeds the limit" in result.output


@pytest.mark.parametrize("value", [2, 2.0])
def test_validation_requires_whole_study_sample_counts(value: float) -> None:
    data = load_input_file(
        Path(__file__).parents[2] / "demos" / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Combinatorial.json"
    )
    data["parametric_study"]["grout_thermal_conductivities_w_per_m_k"]["values"] = [1, 2.8, value]

    diagnostics = validate_input_data(data)

    if isinstance(value, int):
        assert diagnostics == []
    else:
        (diagnostic,) = diagnostics
        assert diagnostic.pointer == "/parametric_study/grout_thermal_conductivities_w_per_m_k"
        assert any("2.0 is not of type 'integer'" in suggestion for suggestion in diagnostic.suggestions)


@pytest.mark.parametrize("value", [0, 0.0])
def test_validate_only_requires_whole_column_numbers(tmp_path: Path, value: float) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "simulate_1_pipe_1_ghe_1_bldg_district.json")
    source = data["buildings"]["building1"]["heating_load_source"]
    source.pop("column_name")
    source["column_number"] = value
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))

    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(input_path)])

    if isinstance(value, int):
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 1
        assert "0.0 is not of type 'integer'" in result.output
        assert "Write whole numbers without a decimal point, such as 2 rather than 2.0." in result.output


@pytest.mark.parametrize(
    ("constant_cop", "remove", "message"),
    [
        (False, (), "requires heat_pump_id in heating_load_source because simulation_control.constant_cop is false"),
        (True, ("heat_pump_cop",), "requires heat_pump_cop or heat_pump_id in heating_load_source"),
    ],
    ids=["map-required", "cop-or-map-required"],
)
def test_district_load_sources_require_a_usable_heat_pump(
    tmp_path: Path, constant_cop: bool, remove: tuple[str, ...], message: str
) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
    assert data["simulation_control"]["constant_cop"]
    data["simulation_control"]["constant_cop"] = constant_cop
    name, building = next(iter(data["buildings"].items()))
    for key in remove:
        del building["heating_load_source"][key]

    (diagnostic,) = validate_input_data(data)
    assert f"Building '{name}' {message}" in diagnostic.message
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()


@pytest.mark.parametrize("modes", [("heating",), ("cooling",), ("heating", "cooling")])
def test_rejects_mixed_building_load_sources(tmp_path: Path, modes: tuple[str, ...]) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_rectangle_single_u_tube_bldg_loads.json"
    data = loads(demo.read_text())
    building = data["buildings"]["building1"]
    for mode in modes:
        building[f"{mode}_load_source"] = building["total_load_source"]
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))

    diagnostics = validate_input_data(data)
    assert {d.pointer for d in diagnostics} == {"/buildings/building1"}
    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(input_path)])
    assert result.exit_code == 1
    assert "Use total_load_source alone" in result.output
    for mode in modes:
        assert f"{mode}_load_source" in result.output
    output_directory = tmp_path / "results"
    assert run(input_path, output_directory) == 1
    assert not output_directory.exists()

    for read_loads in (HeatPumpFixedCOP, get_building_loads):
        with pytest.raises(ValueError, match=rf"building1.*total_load_source.*{modes[0]}_load_source"):
            read_loads("building1", building)

    del building["total_load_source"]
    assert not validate_input_data(data)


def test_district_rejects_mixed_building_load_sources() -> None:
    demo = Path(__file__).parents[2] / "demos" / "simulate_1_pipe_1_ghe_1_bldg_district.json"
    data = loads(demo.read_text())
    building = data["buildings"]["building1"]
    building["total_load_source"] = building["heating_load_source"]

    with pytest.raises(ValueError, match=r"building1.*total_load_source.*heating_load_source"):
        GHEHPSystem(demo, initialization_dict=data)


@pytest.mark.parametrize("mode", ["heating", "cooling"])
@pytest.mark.parametrize("external", [False, True], ids=["inline", "csv"])
def test_validate_only_rejects_negative_separate_loads(tmp_path: Path, mode: str, external: bool) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_rectangle_single_u_tube_bldg_loads.json"
    data = load_input_file(demo)
    values = [0, -2] + [0] * (HOURS_IN_YEAR - 2)
    source: dict = {"heat_pump_cop": 3, "value_units": "W"}
    if external:
        (tmp_path / "load.csv").write_text("\n".join(map(str, values)))
        source.update(file_path="load.csv", column_number=0)
    else:
        source["heat_transfer_rate_values_w"] = values
    data["buildings"]["building1"] = {f"{mode}_load_source": source}
    path = tmp_path / "model.json"
    path.write_text(dumps(data))
    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(path)])
    assert result.exit_code == 1
    assert f"{mode.capitalize()} loads for building 'building1' must be non-negative" in result.output
    assert "position 2" in result.output


@pytest.mark.parametrize("collection", ["buildings", "ground_heat_exchangers"])
def test_validate_only_rejects_unsupported_standalone_building_layout(tmp_path: Path, collection: str) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_rectangle_single_u_tube_bldg_loads.json"
    data = load_input_file(demo)
    data[collection]["second"] = next(iter(data[collection].values()))
    source = tmp_path / "input.json"
    source.write_text(dumps(data))
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "out")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert "exactly one building and one ground heat exchanger" in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("demo", "sizing_inputs"),
    [
        ("find_design_rectangle_single_u_tube", ["borefield_layout_constraints", "design"]),
        ("find_design_rectangle_single_u_tube", ["design"]),
        ("Network_Sizing_3GHE_6HP_RowWise", ["borefield_layout_constraints", "design"]),
    ],
)
def test_ground_heat_exchanger_is_either_fixed_or_sized(tmp_path: Path, demo: str, sizing_inputs: list[str]) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = load_input_file(demos / f"{demo}.json")
    name, ghe = next(iter(data["ground_heat_exchangers"].items()))
    for key in ("borefield_layout_constraints", "design"):
        if key not in sizing_inputs:
            del ghe[key]
    ghe["fixed_borefield"] = load_input_file(demos / "pre_designed_rectangle.json")["ground_heat_exchangers"]["ghe1"][
        "fixed_borefield"
    ]
    for building in data.get("buildings", {}).values():
        for source in building.values():
            if isinstance(source, dict) and "file_path" in source:
                source["file_path"] = str(demos / source["file_path"])
    source = tmp_path / "input.json"
    source.write_text(dumps(data))
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "out")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert f"GHE '{name}' defines fixed_borefield and {' and '.join(sizing_inputs)}." in result.output
    assert not (tmp_path / "out").exists()


RECTANGLE_LAYOUT = {
    "method": "rectangle",
    "length_m": 100,
    "width_m": 100,
    "minimum_borehole_spacing_m": 3,
    "maximum_borehole_spacing_m": 10,
}


@pytest.mark.parametrize(
    ("demo", "search_method", "changes", "message"),
    [
        (
            "RowWise",
            "global_bupcrs",
            {},
            "'global_bupcrs' can size only bi_rectangle_constrained layouts, but ghe_1 uses rowwise, ghe_2 uses",
        ),
        ("RowWise", "global_bupcrs_br", {}, "'global_bupcrs_br' can size only bi_rectangle_constrained layouts"),
        ("RowWise", "nelder_mead", {}, "'nelder_mead' can size only near_square or bi_rectangle_constrained layouts"),
        ("BUPCRS", "global_rowwise", {}, "'global_rowwise' can size only rowwise layouts, but ghe_1 uses bi_rect"),
        ("BUPCRS", "global_bupcrs", {"ghe_2": RECTANGLE_LAYOUT}, "layouts, but ghe_2 uses rectangle. Choose"),
        ("BUPCRS", "nelder_mead", {"ghe_2": RECTANGLE_LAYOUT}, "layouts, but ghe_2 uses rectangle. Choose"),
        (
            "RowWise",
            "global_rowwise",
            {"ghe_2": {"minimum_borehole_spacing_m": 10.0}, "ghe_3": {"maximum_borehole_spacing_m": 6.0}},
            "spacing ranges do not overlap: the largest minimum is 10.0 m and the smallest maximum is 6.0 m.",
        ),
    ],
)
def test_district_search_method_must_size_every_layout(demo, search_method, changes, message) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"Network_Sizing_3GHE_6HP_{demo}.json")
    data["simulation_control"]["search_method"] = search_method
    for name, change in changes.items():
        layout = data["ground_heat_exchangers"][name]["borefield_layout_constraints"]
        if "method" in change:
            layout.clear()
        layout.update(change)

    (diagnostic,) = validate_input_data(data)
    assert message in diagnostic.message


@pytest.mark.parametrize(
    ("demo", "search_method"),
    [
        ("RowWise", "global_rowwise"),
        ("BUPCRS", "global_bupcrs"),
        ("BUPCRS", "global_bupcrs_br"),
        ("BUPCRS", "nelder_mead"),
    ],
)
def test_district_search_method_accepts_matching_layouts(demo: str, search_method: str) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"Network_Sizing_3GHE_6HP_{demo}.json")
    data["simulation_control"]["search_method"] = search_method
    assert validate_input_data(data) == []


@pytest.mark.parametrize("load_method", ["hourly", "hybrid"])
def test_validate_only_requires_a_network_ground_heat_exchanger(tmp_path: Path, load_method: str) -> None:
    demo = Path(__file__).parents[2] / "demos" / "simulate_1_pipe_1_ghe_1_sink_hx_1_bldg_district.json"
    data = load_input_file(demo)
    data["simulation_control"]["load_method"] = load_method
    # A source/sink heat exchanger alone cannot set the loop temperatures.
    network = data["network"]
    del data["ground_heat_exchangers"]["ghe1"]
    network["stations"] = [station for station in network["stations"] if station["component_id"] != "ghe1"]
    network["segments"] = [{**network["segments"][0], "to_component_id": "sink_hx"}, network["segments"][2]]
    source = tmp_path / "input.json"
    source.write_text(dumps(data))
    for args in (["--validate-only", str(source)], [str(source), str(tmp_path / "out")]):
        result = CliRunner().invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert "A network requires at least one ground heat exchanger station." in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("demo", "controls", "missing"),
    [
        ("find_design_bi_rectangle_constrained_single_u_tube_loads_path", None, "simulation_control"),
        ("find_design_bi_rectangle_constrained_single_u_tube_loads_path", {}, "sizing_years"),
        ("simulate_1_pipe_1_ghe_1_bldg_district", None, "simulation_control"),
        ("simulate_1_pipe_1_ghe_1_bldg_district", {}, "simulation_years"),
        ("simulate_1_pipe_1_ghe_1_bldg_district", {"sizing_years": 1}, "simulation_years"),
    ],
)
def test_validate_only_requires_workflow_duration(
    tmp_path: Path, demo: str, controls: dict | None, missing: str
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    if controls is None:
        del data["simulation_control"]
    else:
        data["simulation_control"] = controls
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))

    diagnostic = validate_input_data(data)[0]
    assert diagnostic.message == f"'{missing}' is a required property"
    assert diagnostic.pointer == ("/" if controls is None else "/simulation_control")
    result = CliRunner().invoke(run_manager_from_cli, ["--validate-only", str(input_path)])
    assert result.exit_code == 1
    assert diagnostic.message in result.output


def test_sizing_years_cannot_bypass_required_district_controls() -> None:
    demo = Path(__file__).parents[2] / "demos" / "simulate_1_pipe_1_ghe_1_bldg_district.json"
    data = load_input_file(demo)
    del data["simulation_control"]["load_method"]
    data["simulation_control"]["sizing_years"] = 1

    (diagnostic,) = validate_input_data(data)
    assert diagnostic.pointer == "/simulation_control"


@pytest.mark.parametrize(
    ("sources", "invalid_mode"),
    [
        ({"total": {}}, "total"),
        ({"cooling": {"heat_pump_id": "hp1"}}, "cooling"),
        ({"heating": {"heat_pump_cop": 0}}, "heating"),
        ({"heating": {"heat_pump_cop": 0.99}}, "heating"),
        ({"total": {"heat_pump_cop": 0.5}}, "total"),
        ({"heating": {"heat_pump_cop": 3}, "cooling": {"heat_pump_cop": -1}}, "cooling"),
    ],
    ids=["missing", "map-only", "zero", "subunit-heating", "subunit-combined", "negative-second-mode"],
)
def test_validate_only_requires_standalone_building_cops(tmp_path: Path, sources: dict, invalid_mode: str) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_rectangle_single_u_tube_bldg_loads.json"
    data = loads(demo.read_text())
    csv_source = {"file_path": "loads.csv", "column_number": 0, "value_units": "W"}
    (tmp_path / "loads.csv").write_text("0\n" * HOURS_IN_YEAR)
    building = {f"{mode}_load_source": {**csv_source, **fields} for mode, fields in sources.items()}
    data["buildings"]["building1"] = building
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))

    runner = CliRunner()
    result = runner.invoke(run_manager_from_cli, ["--validate-only", str(input_path)])
    source_key = f"{invalid_mode}_load_source"
    assert result.exit_code == 1
    assert "building1" in result.output
    assert source_key in result.output
    assert "heat_pump_cop" in result.output
    with pytest.raises(ValueError, match=source_key):
        HeatPumpFixedCOP("building1", building)

    building[source_key] = {**csv_source, "heat_pump_cop": 0.5 if invalid_mode == "cooling" else 1}
    input_path.write_text(dumps(data))
    assert runner.invoke(run_manager_from_cli, ["--validate-only", str(input_path)]).exit_code == 0


@pytest.mark.parametrize(
    ("demo", "building_name", "source_key", "field", "invalid"),
    [
        ("simulate_1_pipe_1_ghe_1_bldg_district", "building1", "total_load_source", "heat_pump_id", "missing"),
        ("Network_Sizing_3GHE_6HP_BUPCRS", "bldg_1_zone_2", "heating_load_source", "heat_pump_id", "HP4"),
        (
            "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY",
            "building1_htg_clg",
            "cooling_load_source",
            "heat_pump_cop",
            0,
        ),
        ("simulate_2_pipe_3_ghe_6_bldg_district_HOURLY", "building1_dhw", "heating_load_source", "heat_pump_cop", -1),
        ("simulate_2_pipe_3_ghe_6_bldg_district_HOURLY", "building1_dhw", "heating_load_source", "heat_pump_cop", 0.99),
        ("simulate_1_pipe_1_ghe_1_bldg_district", "building1", "total_load_source", "heat_pump_cop", 0.5),
    ],
)
def test_validate_only_checks_district_heat_pumps(
    tmp_path: Path, demo: str, building_name: str, source_key: str, field: str, invalid: str | float
) -> None:
    data = load_input_file(Path(__file__).parents[2] / "demos" / f"{demo}.json")
    building = data["buildings"][building_name]
    if source_key == "total_load_source":
        building.clear()
        building[source_key] = {"heat_transfer_rate_values_w": [0] * HOURS_IN_YEAR, "value_units": "W"}
    source = building[source_key]
    heat_pumps = data["heat_pumps"]
    if source_key == "total_load_source" or field == "heat_pump_cop":
        del data["heat_pumps"]
    if field == "heat_pump_cop":
        # District buildings use fixed COPs only under constant_cop.
        data["simulation_control"]["constant_cop"] = True
    source[field] = invalid
    input_path = tmp_path / "district.json"
    input_path.write_text(dumps(data))

    (diagnostic,) = validate_input_data(data)
    runner = CliRunner()
    output = tmp_path / "results"
    for args in (["--validate-only", str(input_path)], [str(input_path), str(output)]):
        result = runner.invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert diagnostic.message in result.output
        assert all(str(detail) in diagnostic.message for detail in (building_name, source_key, field, invalid))
        assert "Traceback" not in result.output
    assert not output.exists()

    if field == "heat_pump_id":
        data["heat_pumps"] = heat_pumps
        source[field] = next(iter(heat_pumps))
    else:
        source[field] = 0.5 if source_key == "cooling_load_source" else 1
    input_path.write_text(dumps(data))
    assert runner.invoke(run_manager_from_cli, ["--validate-only", str(input_path)]).exit_code == 0


@pytest.mark.parametrize(
    ("demo_name", "component_type", "source_key", "count"),
    [
        ("find_design_near_square_single_u_tube", "ground_heat_exchangers", "loads", 8000),
        ("find_design_rectangle_single_u_tube_bldg_loads", "buildings", "total_load_source", 8784),
        ("simulate_1_pipe_1_ghe_1_bldg_district", "buildings", "heating_load_source", 8759),
        ("simulate_1_pipe_1_ghe_1_bldg_district", "buildings", "cooling_load_source", 8761),
    ],
)
def test_cli_rejects_wrong_load_csv_length(
    tmp_path: Path, demo_name: str, component_type: str, source_key: str, count: int
) -> None:
    demo = Path(__file__).parents[2] / "demos" / f"{demo_name}.json"
    data = load_input_file(demo)
    name, component = next(iter(data[component_type].items()))
    source = component[source_key]
    for key in ("heat_transfer_rate_values_w", "column_name", "column_number"):
        source.pop(key, None)
    source.update(file_path="hourly.csv", column_name="Power")
    csv_path = tmp_path / "hourly.csv"
    csv_path.write_text("Power\n" + "1\n" * count)
    input_path = tmp_path / "input.json"
    input_path.write_text(dumps(data))
    runner = CliRunner()
    output = tmp_path / "results"
    for args in (["--validate-only", str(input_path)], [str(input_path), str(output)]):
        result = runner.invoke(run_manager_from_cli, args)
        assert result.exit_code == 1
        assert "exactly 8760 hourly values" in result.output
        assert f"found {count}" in result.output
        assert "hourly.csv" in result.output
        assert name in result.output
        assert "Traceback" not in result.output
    assert not output.exists()

    csv_path.write_text("Power\n" + "1\n" * HOURS_IN_YEAR)
    assert runner.invoke(run_manager_from_cli, ["--validate-only", str(input_path)]).exit_code == 0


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


def test_standalone_sizing_stays_within_borehole_length_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = loads((Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json").read_text())
    data["simulation_control"]["sizing_years"] = 1
    data["fluid"].update(fluid_type="propylene_glycol", concentration_percent=40)
    data["soil"]["undisturbed_ground_temperature_c"] = 5.0
    field = _first_ghe(data)
    field["pipe"]["thermal_conductivity_w_per_m_k"] = 1.0
    field["grout"]["thermal_conductivity_w_per_m_k"] = 1.15
    field["borehole"]["diameter_m"] = 0.11
    field["borefield_layout_constraints"]["length_m"] = 10
    field["loads"]["heat_transfer_rate_values_w"] = [10_000.0] * HOURS_IN_YEAR
    # The manager's default 100 m lies outside the design range, so no trial may use it.
    field["design"].update(
        minimum_active_borehole_length_m=150,
        maximum_active_borehole_length_m=180,
        minimum_entering_fluid_temperature_c=-5,
    )
    source = tmp_path / "deep_field.json"
    source.write_text(dumps(data))

    trial_lengths = []
    solve = RadialShortTimeSolver.solve

    def record_length(solver, bhe, *args, **kwargs):
        trial_lengths.append(bhe.borehole.H)
        return solve(solver, bhe, *args, **kwargs)

    monkeypatch.setattr(RadialShortTimeSolver, "solve", record_length)
    result = CliRunner().invoke(run_manager_from_cli, [str(source), str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert min(trial_lengths) == 150
    assert max(trial_lengths) == 180
    system = loads((tmp_path / "SimulationSummary.json").read_text())["ghe_system"]
    assert system["number_of_boreholes"] == 4
    assert system["active_borehole_length"]["value"] == pytest.approx(155.01, abs=0.01)
    assert system["effective_borehole_resistance"]["value"] == pytest.approx(0.161603, abs=1e-6)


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


@pytest.mark.parametrize(
    "pipe_demo",
    [
        "find_design_near_square_coaxial.json",
        "find_design_near_square_double_u_tube.json",
        "find_design_bi_rectangle_double_u_tube_series.json",
    ],
    ids=["coaxial", "double-u-parallel", "double-u-series"],
)
def test_fixed_field_g_function_matches_simulation_pipe_model(tmp_path: Path, pipe_demo: str) -> None:
    demos = Path(__file__).parents[2] / "demos"
    data = loads((demos / "pre_designed_manual.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    field["pipe"] = loads((demos / pipe_demo).read_text())["ground_heat_exchangers"]["ghe1"]["pipe"]
    input_path = tmp_path / "fixed_field.json"
    input_path.write_text(dumps(data))

    assert run(input_path, tmp_path) == 0
    exported = np.loadtxt(tmp_path / "Gfunction.csv", delimiter=",", skiprows=1)

    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    manager.initialize_pre_designed_ghe()
    ghe = manager.current_ghe
    assert ghe is not None
    fluid_g, wall_g = ghe.grab_g_function()
    np.testing.assert_allclose(exported, np.column_stack((fluid_g.x, fluid_g.y, wall_g.y)), equal_nan=False)
    result = CliRunner().invoke(run_manager_from_cli, ["--convert", "IDF", str(tmp_path / "SimulationSummary.json")])
    assert result.exit_code == 0, result.output
    props = loads((tmp_path / "SimulationSummary.json").read_text())["idf_system"]
    equivalent = ghe.bhe.to_single()
    assert props["number_of_boreholes"] == ghe.nbh
    assert props["pipe_geometry"]["pipe_outer_diameter"]["value"] == pytest.approx(2 * equivalent.pipe.r_out)
    assert props["grout_thermal_conductivity"]["value"] == pytest.approx(equivalent.grout.k)


def _run_cold_glycol_field(tmp_path: Path, arrangement: str) -> tuple[Result, Path]:
    data = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    data["fluid"].update(fluid_type="propylene_glycol", concentration_percent=40)
    data["soil"]["undisturbed_ground_temperature_c"] = 5.0
    field = data["ground_heat_exchangers"]["ghe1"]
    field["pipe"].update(arrangement=arrangement, thermal_conductivity_w_per_m_k=1.0)
    field["grout"]["thermal_conductivity_w_per_m_k"] = 4.0
    field["borehole"]["diameter_m"] = 0.11
    field["fixed_borefield"]["active_borehole_length_m"] = 60.0
    source = tmp_path / "cold_glycol.json"
    source.write_text(dumps(data))
    output = tmp_path / "results"
    return CliRunner().invoke(run_manager_from_cli, [str(source), str(output)]), output


def test_fixed_field_rejects_sts_film_above_total_resistance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No physical double-U input reaches this check, so make the film equal Rb*.
    monkeypatch.setattr(DoubleUTube, "_film_resistance", DoubleUTube.calc_effective_borehole_resistance)
    result, output = _run_cold_glycol_field(tmp_path, "double_u_tube_parallel")
    assert result.exit_code == 1, result.output
    assert "DOUBLEUTUBEPARALLEL at 60 m" in result.output
    assert "0 < Rfilm < Rb*" in result.output
    assert not (output / "Gfunction.csv").exists()


@pytest.mark.parametrize(
    ("arrangement", "film", "rb", "idf_grout_k"),
    [
        ("single_u_tube", 0.0815798, 0.1183843, 4.0),
        ("double_u_tube_parallel", 0.0507684, 0.0874950, 1.435531),
        ("double_u_tube_series", 0.0507684, 0.0874950, 1.435531),
    ],
)
def test_cold_glycol_field_writes_finite_g_function(
    tmp_path: Path, arrangement: str, film: float, rb: float, idf_grout_k: float
) -> None:
    # Glycol at 5 C, with the film and Rb* both at the ground temperature. The single-U leg Reynolds number is about
    # 2,150, in BHResist's laminar-turbulent blend, and the double-U legs are laminar. At 20 C the single-U Rb*
    # (0.0427 m.K/W) was below this film. The old two-leg double-U film was twice the four-leg film and exceeded Rb*.
    result, output = _run_cold_glycol_field(tmp_path, arrangement)
    assert result.exit_code == 0, result.output
    exported = np.loadtxt(output / "Gfunction.csv", delimiter=",", skiprows=1)
    assert np.all(np.isfinite(exported))

    data = loads((tmp_path / "cold_glycol.json").read_text())
    field = _first_ghe(data)
    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    bhe = manager.initialize_pre_designed_ghe().bhe
    assert bhe._film_resistance() == pytest.approx(film, abs=1e-7)
    assert bhe.calc_effective_borehole_resistance() == pytest.approx(rb, abs=1e-7)
    # At the 5 C ground temperature the double-U reporting model cannot reach this Rb*, because its leg film alone
    # exceeds it, so the model keeps the 20 C reference used before. The grout conductivity pins that reference.
    summary = loads((output / "SimulationSummary.json").read_text())
    assert summary["idf_system"]["effective_borehole_resistance"]["value"] == pytest.approx(rb, abs=1e-6)
    assert summary["idf_system"]["grout_thermal_conductivity"]["value"] == pytest.approx(idf_grout_k, rel=1e-5)


@pytest.mark.parametrize(("connection", "flow_share"), [("series", 1.0), ("parallel", 0.5)])
@pytest.mark.parametrize("grout_k", [1.0, 6.0], ids=["standard", "unattainable-grout-fit"])
def test_double_u_field_dictionary_reports_physical_and_equivalent_models(
    connection: str, flow_share: float, grout_k: float
) -> None:
    data = loads((Path(__file__).parents[2] / "demos" / "pre_designed_manual.json").read_text())
    field = data["ground_heat_exchangers"]["ghe1"]
    field["pipe"]["arrangement"] = f"double_u_tube_{connection}"
    field["fixed_borefield"]["active_borehole_length_m"] = 100.0
    field["grout"]["thermal_conductivity_w_per_m_k"] = grout_k
    manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
    manager.ghe_setup(field)
    manager.initialize_pre_designed_ghe()
    ghe = manager.current_ghe
    assert ghe is not None

    report = ghe.as_dict()
    physical = report["borehole_heat_exchanger"]
    assert physical["type"] == str(DoubleUTube)
    assert physical["flow_config"] == connection.upper()
    assert physical["pipe"] == ghe.bhe.pipe.as_dict()
    assert physical["grout"] == ghe.bhe.grout.as_dict()
    assert physical["soil"] == ghe.bhe.soil.as_dict()
    borehole_flow = field["design_volumetric_flow_rate_per_borehole_l_per_s"] / 1000 * ghe.bhe.fluid.rho
    pipe_flow = flow_share * borehole_flow
    assert physical["mass_flow_borehole"] == {"value": pytest.approx(borehole_flow), "units": "kg/s"}
    assert physical["mass_flow_pipe"] == {"value": pytest.approx(pipe_flow), "units": "kg/s"}
    reynolds = 4 * pipe_flow / (np.pi * field["pipe"]["inner_diameter_m"] * ghe.bhe.fluid.mu)
    assert physical["reynolds"] == {"value": pytest.approx(reynolds), "units": ""}
    # The type is known even when no equivalent grout conductivity can reproduce the physical resistance.
    assert report["equivalent_borehole_heat_exchanger"] == {"type": str(SingleUTube)}


def test_sizing_writes_no_outputs_when_equivalent_fit_fails(tmp_path: Path) -> None:
    data = loads((Path(__file__).parents[2] / "demos" / "find_design_rectangle_double_u_tube.json").read_text())
    data["simulation_control"]["sizing_years"] = 1
    field = data["ground_heat_exchangers"]["ghe1"]
    # Sizing succeeds, but no equivalent grout conductivity reproduces Rb* at these lengths.
    field["grout"]["thermal_conductivity_w_per_m_k"] = 6.0
    field["design"]["maximum_active_borehole_length_m"] = 100
    source = tmp_path / "unattainable_grout_fit.json"
    source.write_text(dumps(data))
    output = tmp_path / "results"

    result = CliRunner().invoke(run_manager_from_cli, [str(source), str(output)])

    assert result.exit_code == 1, result.output
    assert "Cannot bracket the equivalent grout conductivity" in result.output
    assert not output.exists() or not any(output.iterdir())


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
        with output_files[1].open(newline="") as input_file:
            rows = list(csv.DictReader(input_file))
        method = loads(demo_file_path.read_text())["simulation_control"]["search_method"]
        if method in ("global_bupcrs", "global_bupcrs_br", "global_rowwise"):
            first = rows[0]
            selection = first["Search: Borefield Layout Selection [-]"]
            if method == "global_rowwise":
                assert selection.endswith("m")
                assert float(selection[:-1]) > 0
            else:
                assert "X" in selection
            assert first["Search: Objective Function Value [C]"] == first["Search: Excess Temperature [C]"]
        last_row = rows[-1]
        actual_length = float(last_row["Search: Total Drilling Length [m]"])
        actual_nbh = int(last_row["Search: Total Borehole Count [-]"])
        assert_demo_result_matches_any(actual_length, actual_nbh, expected_results)

    else:
        raise ValueError(f"No relevant output file was found in: {out_dir}")
