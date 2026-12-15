import csv
import json
import re
from pathlib import Path

import numpy as np

from ghedesigner.district_parametric_study import (
    STUDY_INPUT_HEADERS,
    STUDY_OUTPUT_HEADER,
    _format_study_input_values,
)
from ghedesigner.enums import ParametricStudyParameters
from ghedesigner.main import run
from ghedesigner.output import columns as csv_columns
from ghedesigner.output.converters import monthly_temperature_summary
from ghedesigner.output.manager import OutputManager

CANONICAL_HEADER = re.compile(r"^.+: .+ \[[^]]+]$")


def test_output_column_uses_canonical_format() -> None:
    assert csv_columns.output_column("ghe_a", "Heat Transfer Rate", "W/m") == ("ghe_a: Heat Transfer Rate [W/m]")


def test_predesigned_g_function_csv_uses_configured_object_name(tmp_path: Path) -> None:
    OutputManager.just_write_g_function(
        tmp_path,
        np.array([1.0]),
        np.array([2.0]),
        np.array([3.0]),
        object_name="GHE 北",
    )

    with (tmp_path / "Gfunction.csv").open(newline="", encoding="utf-8") as output_file:
        rows = list(csv.reader(output_file))

    assert rows == [
        [
            "GHE 北: Log Time Ratio [-]",
            "GHE 北: G-Function [-]",
            "GHE 北: Borehole-Wall G-Function [-]",
        ],
        ["1.0", "2.0", "3.0"],
    ]


def test_parametric_study_headers_split_pipe_diameters_and_use_canonical_units() -> None:
    assert STUDY_INPUT_HEADERS[ParametricStudyParameters.PIPE_SIZES] == [
        "Parametric Study: Pipe Inner Diameter [m]",
        "Parametric Study: Pipe Outer Diameter [m]",
    ]
    assert "System: Total Energy Consumption [MWh]" in STUDY_OUTPUT_HEADER
    assert "System: Excess Temperature [C]" in STUDY_OUTPUT_HEADER
    assert _format_study_input_values({ParametricStudyParameters.PIPE_SIZES: (0.02, 0.03)}) == ["0.02", "0.03"]


def test_study_topology_csv_round_trips_component_pairs(tmp_path: Path) -> None:
    updates = [None, [], [["A_B", "C"]], [["A", "B_C"]], [['a, "pipe"', "b | c"], ["d", "a_b"]]]
    path = tmp_path / "study.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        for value in updates:
            writer.writerow(_format_study_input_values({ParametricStudyParameters.UPDATED_TOPOLOGY: value}))
    with path.open(newline="") as stream:
        assert [json.loads(cell) for (cell,) in csv.reader(stream)] == updates


def test_district_result_fixture_headers_follow_canonical_format() -> None:
    fixture = Path(__file__).parent / "test_data" / "simulate_1_pipe_1_ghe_1_bldg_district.csv"
    with fixture.open(newline="") as input_file:
        header = next(csv.reader(input_file))

    assert all(CANONICAL_HEADER.fullmatch(column) for column in header)
    assert "building1: Heating Heat Pump Power [W]" in header
    assert "building1: Heating Heat Pump COP [-]" in header
    assert "building1: Heating Heat Pump Required Part Load Ratio [-]" in header
    assert "building1: Cooling Heat Pump Power [W]" in header
    assert "building1: Cooling Heat Pump COP [-]" in header
    assert "building1: Cooling Heat Pump Required Part Load Ratio [-]" in header
    assert "building1: Pump Mass Flow Rate [kg/s]" in header
    assert "building1: Pump Power [W]" in header
    assert "building1: Total Pressure Loss [Pa]" in header
    assert "building1: Source-Side Net Heat Transfer Rate [W]" in header
    assert "ghe1: Network Branch Mass Flow Rate [kg/s]" in header
    assert "ghe1: Total Pressure Loss [Pa]" in header
    assert "ghe1: Pressure Loss [Pa/m]" in header
    assert "ghe1: Pump Mass Flow Rate [kg/s]" in header
    assert "ghe1: Pump Power [W]" in header
    assert "Network: Distribution Pump Mass Flow Rate [kg/s]" in header
    assert "Network: Distribution Pump Power [W]" in header
    assert "Network: Aggregate Building Pump Mass Flow Rate [kg/s]" in header
    assert "Network: Total Building Pump Power [W]" in header
    assert "Network: Total GHE Pump Power [W]" in header
    assert "Network: Total Network Pump Power [W]" in header
    assert "Network: Total Building Net Source Side Heat Transfer Rate [W]" in header
    assert "building1: Mass Flow Rate [kg/s]" not in header
    assert "building1: Circulation Pump Power [W]" not in header
    assert "ghe1: Circulation Pump Power [W]" not in header
    assert "Network: Total GHE Circulation Pump Power [W]" not in header
    assert all("°C" not in column for column in header)


def test_network_total_building_net_source_side_heat_transfer_rate_sums_buildings() -> None:
    fixture = Path(__file__).parent / "test_data" / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.csv"
    with fixture.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))

    building_columns = [column for column in rows[0] if column.endswith(": Source-Side Net Heat Transfer Rate [W]")]
    network_column = "Network: Total Building Net Source Side Heat Transfer Rate [W]"
    assert len(building_columns) == 6
    np.testing.assert_allclose(
        [float(row[network_column]) for row in rows],
        [sum(float(row[column]) for column in building_columns) for row in rows],
        rtol=0.0,
        atol=4e-4,
    )


def test_monthly_temperature_summary_assigns_month_end_samples() -> None:
    # Samples end the steps that finish at these hours: Jan 1, Jan 31 (end), Feb 1, Feb 28 (end), and Dec 31 (end).
    times = [1.0, 744.0, 745.0, 1416.0, 8760.0]
    rows = monthly_temperature_summary(times, [0.1, 0.2, 0.3, 0.4, 0.5], [20.0, 25.0, 15.0, 18.0, 30.0], 10.0)

    assert rows == [[1, 10.2, 25.0, 20.0], [2, 10.4, 18.0, 15.0], [12, 10.5, 30.0, 30.0]]


def test_summaries_match_time_dependent_values(tmp_path: Path) -> None:
    demo = Path(__file__).parents[2] / "demos" / "find_design_near_square_single_u_tube.json"
    assert run(demo, tmp_path) == 0
    years = json.loads(demo.read_text())["simulation_control"]["sizing_years"]
    month_hours = [24 * days for days in (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)] * years
    month_ends = np.cumsum(month_hours)
    with (tmp_path / "TimeDependentValues.csv").open(newline="") as f:
        _, *rows = csv.reader(f)
    expected: dict[int, list[float]] = {}
    for row in rows[1::2]:  # The after-step row of each step.
        hours, wall, eft = float(row[0]), float(row[4]), float(row[5])
        month = int(np.searchsorted(month_ends, hours)) + 1  # Month m covers (end of m - 1, end of m].
        previous = expected.get(month, [month, wall, eft, eft])
        expected[month] = [month, wall, max(previous[2], eft), min(previous[3], eft)]

    summary = json.loads((tmp_path / "SimulationSummary.json").read_text())["simulation_results"]
    data = summary["monthly_temp_summary"]["data"]
    assert [row[0] for row in data] == list(range(1, 12 * years + 1))
    np.testing.assert_allclose(data, list(expected.values()))
    table = (tmp_path / "SimulationSummary.txt").read_text().split("Monthly Temperature Summary")[1]
    text_rows = [line.split() for line in table.splitlines() if line.strip()[:1].isdigit()]
    assert text_rows == [[str(m), f"{wall:.2f}", f"{high:.2f}", f"{low:.2f}"] for m, wall, high, low in data]
