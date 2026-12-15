"""Validate load history, selected district geometries and parametric study reports."""

import io
import json
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from check import (
    CSV_ROUNDING,
    DEMOS,
    ONE_FIELD,
    THREE_FIELDS,
    check_solution,
    four_hour_cycle,
    record_flows,
    single_u_pressure_loss,
)

from ghedesigner.constants import DLA_BINS_PER_LEVEL, HOURS_IN_YEAR, SEC_IN_HR
from ghedesigner.district_parametric_study import SystemParametricStudySupervisor
from ghedesigner.district_system import GHEHPSystem
from ghedesigner.utilities import load_input_file
from ghedesigner.validate import validate_input_data


def check_input(data):
    diagnostics = validate_input_data(data)
    if diagnostics:
        raise ValueError(diagnostics)


def run_and_measure(system, data, simulate, directory):
    with redirect_stdout(io.StringIO()), record_flows(system) as flows:
        simulate(system)
    series = directory / "simulation.csv"
    if system.nbh_selections:
        system.create_output(series, directory / "search.csv", directory / "coordinates.json")
    else:
        system.create_output(series)
    report = pd.read_csv(series)
    metrics = check_solution(directory.name, system, data, flows, report)
    steps, mass, heat, kwh, difference = metrics
    print(
        f"{directory.name}: {steps} steps, {mass:.3g} kg/s, {heat:.3g} W, {kwh:.3f} kWh, {difference:.3g} Wh",
        flush=True,
    )
    return report, kwh, difference


def check_aggregation(root, label):
    horizontal = label == "horizontal"
    mapped = label == "variable_cop"
    demo = THREE_FIELDS + "_horizontal" if horizontal else ONE_FIELD
    path = DEMOS / f"{demo}.json"
    data = load_input_file(path)
    # Remove minimum circulation and force a regularly recurring shutdown.
    data["network"]["mass_flow_control"]["minimum_distribution_mass_flow_rate_kg_per_s"] = 0
    for field in data["ground_heat_exchangers"].values():
        field["circulation_pump"]["minimum_flow_fraction"] = 0
    for building in data["buildings"].values():
        if horizontal:
            for mode in ("heating", "cooling"):
                source = building.get(f"{mode}_load_source")
                if source:
                    column = source.pop("column_name")
                    hours = pd.read_csv(source.pop("file_path"))[column].to_numpy(copy=True)
                    hours[23::24] = 0
                    source["heat_transfer_rate_values_w"] = hours.tolist()
        elif not mapped:
            building.update(four_hour_cycle())
    data["simulation_control"]["constant_cop"] = not mapped
    results = []
    for method in ("hourly", "load_aggregation_hourly"):
        data["simulation_control"]["load_method"] = method
        check_input(data)
        system = GHEHPSystem(path, data)
        report, kwh, _ = run_and_measure(system, data, GHEHPSystem.size_and_simulate, root / f"{label}_{method}")
        for field in system.ground_heat_exchangers:
            if method == "load_aggregation_hourly":
                # At the final solve the most recent completed load is from the penultimate hour.
                np.testing.assert_allclose(
                    sum(field.aggregator.energy_bins), np.sum(field.q_ghe[:-1]) * SEC_IN_HR, rtol=1e-12, atol=1e-5
                )
            if label == "one_field":
                q = np.tile([3000, -4000, -1000, 0], HOURS_IN_YEAR // 4) / (field.nbh * field.height)
                np.testing.assert_allclose(field.q_ghe, q, atol=1e-10, rtol=0)
                ages = np.arange(1, HOURS_IN_YEAR + 1) * SEC_IN_HR
                response = field.g(np.log(ages / field.ts)) * field.two_pi_k_recip
                expected = (
                    field.tg - np.convolve(np.diff(q, prepend=0), response)[: len(q)] - field.bh_effective_resist * q
                )
                # Compare active hours. Idle fields have no circulating mean fluid temperature.
                stop = len(q) if method == "hourly" else DLA_BINS_PER_LEVEL
                active = q[:stop] != 0
                np.testing.assert_allclose(field.t_mean[:stop][active], expected[:stop][active], rtol=0, atol=1e-9)
        results.append((report, kwh))
    (hourly, exact_kwh), (aggregated, agg_kwh) = results
    efts = [f"{name}: Entering Fluid Temperature [C]" for name in data["buildings"]]
    peak = float((hourly[efts] - aggregated[efts]).abs().max().max())
    # The performance-map case feeds temperature back into compressor power and the commanded flow.
    np.testing.assert_allclose(exact_kwh, agg_kwh, rtol=0.001 if mapped else 0, atol=1e-6)
    np.testing.assert_array_less(peak, 0.5)
    print(
        f"  maximum building EFT difference {peak:.6f} C, electricity difference {agg_kwh - exact_kwh:.6f} kWh",
        flush=True,
    )


def design_metrics(system, data, directory):
    coords = json.loads((directory / "coordinates.json").read_text())
    selected = list(coords.values())[-1]
    count = 0
    drilled = 0.0
    for field in system.ground_heat_exchangers:
        sites = selected[field.name]
        np.testing.assert_array_equal(sites, field.borefield_coordinates)
        np.testing.assert_equal(len(sites), field.nbh)
        spec = data["ground_heat_exchangers"][field.name]
        if "fixed_borefield" in spec:
            np.testing.assert_equal(field.height, spec["fixed_borefield"]["active_borehole_length_m"])
        else:
            limits = spec["design"]
            if (
                not limits["minimum_active_borehole_length_m"]
                <= field.height
                <= limits["maximum_active_borehole_length_m"]
            ):
                raise AssertionError(f"{field.name} height {field.height} outside design limits")
        count += len(sites)
        drilled += len(sites) * field.height
    excesses = []
    for building in system.buildings:
        spec = data["buildings"][building.name]
        if "minimum_entering_fluid_temperature_c" in spec:
            excesses.append(spec["minimum_entering_fluid_temperature_c"] - min(building.t_in))
        if "maximum_entering_fluid_temperature_c" in spec:
            excesses.append(max(building.t_in) - spec["maximum_entering_fluid_temperature_c"])
    excess = max(excesses)
    last = pd.read_csv(directory / "search.csv").iloc[-1]
    for name, value in [
        ("Total Borehole Count [-]", count),
        ("Borehole Height [m]", drilled / count),
        ("Total Drilling Length [m]", drilled),
        ("Excess Temperature [C]", excess),
    ]:
        np.testing.assert_allclose(last[f"Search: {name}"], value, atol=CSV_ROUNDING, rtol=0)
    return count, drilled / count, drilled, excess


def replay_selected(system, path, data, directory):
    fresh = GHEHPSystem(path, data)
    for candidate, field in zip(system.ground_heat_exchangers, fresh.ground_heat_exchangers, strict=True):
        if field.ghe_manager.is_sizable:
            field.update_ghe_design_coordinate(candidate.borefield_coordinates)
            field.update_ghe_design_height(candidate.height)
            field.update_ghe_parameters()
    return run_and_measure(fresh, data, GHEHPSystem.solve_system, directory)[0]


def compare_pump_energy(system, path, data, hybrid, directory):
    hourly_input = {**data, "simulation_control": {**data["simulation_control"], "load_method": "hourly"}}
    hourly = replay_selected(system, path, hourly_input, directory)
    for label, report, dt in [("hybrid", hybrid, np.diff(system.time_array)), ("hourly", hourly, np.ones(len(hourly)))]:
        kwh = [
            dt @ report[f"Network: {quantity} Pump Power [W]"] / 1000
            for quantity in ("Total Building", "Total GHE", "Distribution", "Total Network")
        ]
        print(
            f"  {label} building, field, distribution, total pump energy (kWh): " + ", ".join(f"{v:.3f}" for v in kwh)
        )


def check_sizing(root, *, mixed):
    method = "RowWise" if mixed else "BUPCRS"
    path = DEMOS / f"Network_Sizing_3GHE_6HP_{method}.json"
    data = load_input_file(path)
    if mixed:
        data["simulation_control"]["simulation_years"] = 1
        field = data["ground_heat_exchangers"]["ghe_2"]
        del field["design"], field["borefield_layout_constraints"]
        field["fixed_borefield"] = {
            "arrangement": "rectangle",
            "active_borehole_length_m": 100,
            "borehole_count_x": 8,
            "borehole_count_y": 6,
            "borehole_spacing_x_m": 6,
            "borehole_spacing_y_m": 6,
        }
    check_input(data)
    system = GHEHPSystem(path, data)
    directory = root / method
    report, _, _ = run_and_measure(system, data, GHEHPSystem.size_and_simulate, directory)
    count, height, drilled, excess = design_metrics(system, data, directory)
    np.testing.assert_array_less(excess, 0.0)
    # Rebuild the chosen geometry on a fresh system, retaining the original hybrid time grid.
    replay = replay_selected(system, path, data, root / f"{method}_replay")
    pd.testing.assert_frame_equal(report, replay, check_exact=False, atol=2 * CSV_ROUNDING, rtol=0)
    print(f"  fresh replay agrees, {count} holes, {height:.3f} m average, {drilled:.3f} m total, {excess:.6f} C excess")
    if mixed:
        compare_pump_energy(system, path, data, report, root / f"{method}_hourly")


def check_study(root, name):
    path = DEMOS / f"Network_Sizing_Study_3GHE_6HP_BUPCRS_{name}.json"
    data = load_input_file(path)
    check_input(data)
    study = SystemParametricStudySupervisor(path)
    study.generate_study_iterator()
    directory = root / name
    observations = []
    materials = []
    station_orders = []
    energy_errors = []
    simulate = GHEHPSystem.size_and_simulate

    def measure(system):
        case = directory / f"{name}_{len(observations) + 1}"
        _, kwh, difference = run_and_measure(system, study.system_dict, simulate, case)
        observations.append((*design_metrics(system, study.system_dict, case), kwh / 1000))
        energy_errors.append(difference / 1e6)
        fields = [field.ghe_manager for field in system.ground_heat_exchangers]
        materials.append([(field.grout.k, 2 * field.pipe.r_in, 2 * field.pipe.r_out) for field in fields])
        station_orders.append([component.name for component in system.components])

    with patch.object(GHEHPSystem, "size_and_simulate", measure):
        study.get_study_results()
    results_path = directory / "study.csv"
    study.output_study_results(results_path)
    table = pd.read_csv(results_path)
    # Compare the actual parameter combinations in the CSV, including the topology edits.
    inputs = data["parametric_study"]
    groups = (
        np.linspace(*inputs["grout_thermal_conductivities_w_per_m_k"]["values"]),
        list(zip(*(p["values"] for p in inputs["pipe_inner_outer_diameters_m"]), strict=True)),
        inputs["updated_topology"],
    )
    expected = list(zip(*groups, strict=True)) if name == "Enumerated" else list(product(*groups))
    written = list(
        zip(
            table["Parametric Study: Grout Conductivity [W/m-K]"],
            zip(
                table["Parametric Study: Pipe Inner Diameter [m]"],
                table["Parametric Study: Pipe Outer Diameter [m]"],
                strict=True,
            ),
            table["Parametric Study: Updated Topology [-]"].map(json.loads),
            strict=True,
        )
    )
    if sorted(expected) != sorted(written):
        raise AssertionError("Study CSV does not contain the requested parameter combinations")
    original = [station["component_id"] for station in data["network"]["stations"]]
    for (grout, diameters, moves), fields, order in zip(written, materials, station_orders, strict=True):
        for field in fields:
            np.testing.assert_allclose(field, (grout, *diameters), rtol=0, atol=1e-12)
        # Both demo moves insert fields after the same station, in their listed order.
        updated = original.copy()
        for field, anchor in reversed(moves):
            updated.remove(field)
            updated.insert(updated.index(anchor) + 1, field)
        np.testing.assert_array_equal(order, updated)
    actual = table.filter(regex=r"^System: ").to_numpy()
    np.testing.assert_allclose(actual[:, :-1], np.asarray(observations)[:, :-1], rtol=0, atol=0.00500001)
    error = np.abs(actual[:, -1] - np.asarray(observations)[:, -1])
    np.testing.assert_array_less(error, 0.00500001 + np.asarray(energy_errors))
    winner = min(range(len(observations)), key=lambda i: (max(observations[i][3], 0.0), observations[i][2]))
    study.get_best_design(directory)
    case = directory / f"{name}_{winner + 1}"
    for output in ("simulation.csv", "search.csv", "coordinates.json"):
        if (directory / f"minimum_system_{output}").read_bytes() != (case / output).read_bytes():
            raise AssertionError(f"Best design export differs from selected case {winner + 1}: {output}")
    count, height, drilled, excess, mwh = observations[winner]
    print(
        f"  {len(observations)} cases, selected case {winner + 1}: {count} holes, {height:.3f} m average, "
        f"{drilled:.3f} m total, {excess:.6f} C excess, {mwh:.6f} MWh",
        flush=True,
    )
    study.prepare_design_dict(study.iterator[winner])
    compare_pump_energy(
        study.minimum_td_system,
        path,
        study.system_dict,
        pd.read_csv(case / "simulation.csv"),
        directory / "winner_hourly",
    )


def check_diameter_sensitivity():
    """Hold flow, fluid, height and header resistance fixed while changing the U-tube diameter."""
    path = DEMOS / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json"
    data = load_input_file(path)
    spec = data["ground_heat_exchangers"]["ghe_1"]
    pump = spec["circulation_pump"]
    reference_head = pump["reference_pressure_drop_pa"]
    inner, outer = data["parametric_study"]["pipe_inner_outer_diameters_m"]
    header_loss = None
    for diameter, outer_diameter in zip(inner["values"], outer["values"], strict=True):
        spec["pipe"].update(inner_diameter_m=diameter, outer_diameter_m=outer_diameter)
        system = GHEHPSystem(path, data)
        ghe = system.component_by_id["ghe_1"]
        ghe.update_ghe_design_coordinate([(0, 0)])
        ghe.update_ghe_design_height(100.0)
        ghe.update_ghe_parameters()
        flow = ghe.mass_flow_ghe_design
        ghe.t_mean[:] = data["fluid"]["property_evaluation_temperature_c"]
        ghe.m_ghe_array[:] = flow
        bore_loss = single_u_pressure_loss(flow, diameter, ghe.height, system.fluid.rho, system.fluid.mu)
        ghe.calc_pump_power()
        ghe.calc_pressure_loss()
        np.testing.assert_allclose(ghe.pressure_loss, bore_loss, rtol=1e-12)
        if header_loss is None:
            header_loss = reference_head - bore_loss
        fixed_power = ghe.P_ghe_cp[0]
        adjusted = header_loss + bore_loss
        ghe.pump_reference_pressure_drop = adjusted
        ghe.calc_pump_power()
        volume_flow = spec["design_volumetric_flow_rate_per_borehole_l_per_s"] / 1000
        np.testing.assert_allclose(
            [fixed_power, ghe.P_ghe_cp[0]],
            volume_flow * np.array([reference_head, adjusted]) / pump["wire_to_water_efficiency_fraction"],
        )
        print(
            f"  {diameter:.3f} m ID: borehole {bore_loss:.1f} Pa, adjusted head {adjusted:.1f} Pa, "
            f"pump {fixed_power:.3f} W at fixed head, {ghe.P_ghe_cp[0]:.3f} W at adjusted head"
        )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for case in ("one_field", "variable_cop", "horizontal"):
            check_aggregation(folder, case)
        check_sizing(folder, mixed=True)
        check_sizing(folder, mixed=False)
        check_study(folder, "Enumerated")
        check_study(folder, "Combinatorial")
        check_diameter_sensitivity()
