"""Run the flow-balance cases in increasing order of system complexity."""

import io
from collections import deque
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from ghedesigner.constants import HOURS_IN_YEAR, SEC_IN_HR
from ghedesigner.district_system import GHEHPSystem
from ghedesigner.heat_pump_fixed_cop import HeatPumpFixedCOP
from ghedesigner.network import BranchType
from ghedesigner.utilities import load_input_file
from ghedesigner.validate import validate_input_data

DEMOS = Path(__file__).resolve().parents[2] / "demos"
CSV_ROUNDING = 5.1e-5  # The report writes four decimal places.
ONE_FIELD = "simulate_1_pipe_1_ghe_1_bldg_district"
THREE_FIELDS = "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY"


def four_hour_cycle():
    def source(cop, hours):
        return {
            "value_units": "W",
            "heat_pump_cop": cop,
            "heat_transfer_rate_values_w": hours * (HOURS_IN_YEAR // len(hours)),
            "design_pressure_drop_pa": 25_000,
            "pump_efficiency_fraction": 0.5,
        }

    return {
        "heating_load_source": source(4, [4000, 0, 4000, 0]),
        "cooling_load_source": source(3, [0, 3000, 3000, 0]),
    }


def check_building(building, system, data, dt, flow, graph_pump, report):
    settings = data["buildings"][building.name]
    ground_temp = data["soil"]["undisturbed_ground_temperature_c"]
    total_power = np.zeros_like(dt)
    local_pump = np.zeros_like(dt)
    requested_flow = np.zeros_like(dt)
    for mode, load in [("heating", building.htg_vals), ("cooling", building.clg_vals)]:
        np.testing.assert_allclose(report[f"{building.name}: {mode.title()} Load [W]"], load, atol=CSV_ROUNDING, rtol=0)
        # All cases here supply separate modes, either as inline values or by named CSV column.
        source = settings.get(f"{mode}_load_source", {})
        if "file_path" in source:
            hours = pd.read_csv(source["file_path"], usecols=[source["column_name"]])[source["column_name"]]
        else:
            hours = source.get("heat_transfer_rate_values_w", np.zeros(HOURS_IN_YEAR))
        # Split intervals at year boundaries so each repeated year's delivered energy is checked separately.
        for year in range(system.sim_years):
            start = year * HOURS_IN_YEAR
            boundaries = np.clip(system.time_array, start, start + HOURS_IN_YEAR)
            np.testing.assert_allclose(load @ np.diff(boundaries), np.sum(hours), rtol=1e-8, atol=1e-6)
        if system.load_method != "hybrid":
            np.testing.assert_allclose(load, np.tile(hours, system.sim_years), rtol=0, atol=1e-8)

        heating = mode == "heating"
        power = np.zeros_like(dt)
        mode_flow = np.zeros_like(dt)
        hydraulics = source
        if "heat_pump_cop" in source:
            power = load / source["heat_pump_cop"]
            mode_flow = load / (system.fluid.cp * 10)  # Rated 10 K operating temperature difference.
        elif "heat_pump_id" in source:
            hydraulics = data["heat_pumps"][source["heat_pump_id"]]
            performance = hydraulics[f"{mode}_performance"]
            curve = performance["heat_transfer_ratio_curve"]
            temp = building.t_in
            if data["simulation_control"]["constant_cop"]:
                offset = -10 if heating else 15
                temp = settings.get(f"{mode}_cop_evaluation_temperature_c", ground_temp + 0.9 * offset)
            limits = (
                performance.get("minimum_curve_temperature_c", ground_temp - 10),
                performance.get("maximum_curve_temperature_c", ground_temp + 15),
            )
            temp = np.clip(temp, *limits)
            ratio = (
                curve["quadratic_coefficient_per_c_squared"] * temp**2
                + curve["linear_coefficient_per_c"] * temp
                + curve["constant_coefficient"]
            )
            power = load * (1 - ratio if heating else ratio - 1)
            control_temp = np.clip(np.r_[ground_temp, building.t_in[:-1]], *limits)
            curve = performance["capacity_curve"]
            capacity = (
                curve["quadratic_coefficient_w_per_c_squared"] * control_temp**2
                + curve["linear_coefficient_w_per_c"] * control_temp
                + curve["constant_coefficient_w"]
            )
            mode_flow = hydraulics["design_mass_flow_rate_kg_per_s"] * load / capacity
        requested_flow = np.maximum(mode_flow, requested_flow)
        np.testing.assert_allclose(
            building.m_flow_htg if heating else building.m_flow_clg, mode_flow, rtol=0, atol=1e-9
        )
        total_power += power
        np.testing.assert_allclose(
            report[f"{building.name}: {mode.title()} Heat Pump Power [W]"], power, atol=CSV_ROUNDING, rtol=0
        )
        if "design_pressure_drop_pa" in hydraulics:
            selected = building.m_flow_htg >= building.m_flow_clg
            if not heating:
                selected = ~selected
            local_pump[selected] = (
                abs(flow[selected])
                * hydraulics["design_pressure_drop_pa"]
                / (system.fluid.rho * hydraulics["pump_efficiency_fraction"])
            )

    np.testing.assert_allclose(abs(flow), requested_flow, atol=1e-9, rtol=0)
    pump = local_pump if system.network_type == "one_pipe" else graph_pump
    gain = building.clg_vals - building.htg_vals + total_power
    for quantity, values in [
        ("Pump Mass Flow Rate [kg/s]", abs(flow)),
        ("Pump Power [W]", pump),
        ("Total Heat Pump Power [W]", total_power),
        ("Source-Side Net Heat Transfer Rate [W]", -gain),
    ]:
        np.testing.assert_allclose(report[f"{building.name}: {quantity}"], values, rtol=0, atol=CSV_ROUNDING)
    return gain


def check_field(ghe, system, data, flow, report):
    gain = ghe.q_ghe * ghe.nbh * ghe.height
    np.testing.assert_allclose(report[f"{ghe.name}: Heat Transfer Rate [W]"], gain, atol=CSV_ROUNDING, rtol=0)
    if ghe.circulation_pump:
        spec = data["ground_heat_exchangers"][ghe.name]
        design = spec["design_volumetric_flow_rate_per_borehole_l_per_s"] * ghe.nbh * system.fluid.rho / 1000
        settings = spec["circulation_pump"]
        local = np.maximum(abs(flow), design * settings["minimum_flow_fraction"])
        loss = settings["reference_pressure_drop_pa"] * settings["pressure_drop_multiplier"] * (local / design) ** 2
        pump = local * loss / (system.fluid.rho * settings["wire_to_water_efficiency_fraction"])
        for quantity, values in [
            ("Network Branch Mass Flow Rate [kg/s]", flow),
            ("Pump Mass Flow Rate [kg/s]", local),
            ("Local Recirculation Flow Rate [kg/s]", local - abs(flow)),
            ("Pump Power [W]", pump),
        ]:
            np.testing.assert_allclose(report[f"{ghe.name}: {quantity}"], values, atol=CSV_ROUNDING, rtol=0)
    return gain


@contextmanager
def record_flows(system):
    graph = system.network_graph
    branches = list(graph.branches.values())
    # Keep the selected sizing pass when several candidates use the same network.
    flows = {branch.id: deque(maxlen=system.num_timesteps) for branch in branches}
    pump_power = {branch.id: deque(maxlen=system.num_timesteps) for branch in branches if branch.pump_id}
    solve = graph.solve_hydraulics

    def record_hydraulics(**kwargs):
        result = solve(**kwargs)
        for branch in branches:
            flow = result.branch_flows[branch.id]
            flows[branch.id].append(flow)
            if branch.pump_id:
                rise = result.node_pressures[branch.node_b] - result.node_pressures[branch.node_a]
                efficiency = graph.pumps[branch.pump_id].wire_to_water_efficiency
                pump_power[branch.id].append(max(0.0, flow * rise) / (system.fluid.rho * efficiency))
        return result

    with patch.object(graph, "solve_hydraulics", record_hydraulics):
        yield flows, pump_power


def check_solution(label, system, data, flows, pump_power, report):
    graph = system.network_graph
    np.testing.assert_array_equal(np.isfinite(report.select_dtypes("number")).all().all(), True)

    dt = np.diff(system.time_array)
    np.testing.assert_array_less(0, dt)
    np.testing.assert_allclose(dt.sum(), HOURS_IN_YEAR * system.sim_years, atol=1e-8, rtol=0)
    np.testing.assert_allclose(report["Simulation: Elapsed Time [h]"], system.time_array[1:], atol=CSV_ROUNDING, rtol=0)
    mass_residual = {node: np.zeros_like(dt) for node in graph.nodes}
    heat_residual = np.zeros_like(dt)
    worst_heat = 0.0
    electricity = np.zeros_like(dt)
    for branch in graph.branches.values():
        flow = np.asarray(flows[branch.id])
        mass_residual[branch.node_a] -= flow
        mass_residual[branch.node_b] += flow
        inlet = np.where(
            flow < 0, system.network_node_temperatures[branch.node_b], system.network_node_temperatures[branch.node_a]
        )
        outlet = system.network_branch_outlet_temperatures[branch.id]
        gain = abs(flow) * system.fluid.cp * (outlet - inlet)
        heat_residual += gain
        expected_gain = np.zeros_like(dt)
        if branch.branch_type == BranchType.BUILDING:
            building = system.component_by_id[branch.component_id]
            expected_gain = check_building(building, system, data, dt, flow, pump_power[branch.id], report)
            electricity += report[f"{building.name}: Total Heat Pump Power [W]"]
        elif branch.branch_type == BranchType.GROUND_HEAT_EXCHANGER:
            expected_gain = check_field(system.component_by_id[branch.component_id], system, data, flow, report)
        elif branch.branch_type == BranchType.SOURCE_SINK_HEAT_EXCHANGER:
            hx = system.component_by_id[branch.component_id]
            expected_gain = (
                hx.operating
                * hx.effectiveness
                * system.fluid.cp
                * np.minimum(abs(flow), hx.source_flow_rate)
                * (hx.source_temp - inlet)
            )
            np.testing.assert_allclose(
                report[f"{hx.name}: Heat Transfer Rate [W]"], expected_gain, atol=CSV_ROUNDING, rtol=0
            )
        elif system.use_horizontal and branch.thermal_model_id:
            pipe = system.horizontal_by_id[branch.thermal_model_id]
            storage = pipe.C_f_seg * np.diff(pipe.t_mean_seg, axis=1) / (dt * SEC_IN_HR)
            expected_gain = -(pipe.q_seg[:, 1:] * pipe.L_seg + storage).sum(axis=0)
        elif branch.branch_type == BranchType.PUMP:
            np.testing.assert_allclose(
                report["Network: Distribution Pump Power [W]"], pump_power[branch.id], atol=CSV_ROUNDING, rtol=0
            )
        worst_heat = max(worst_heat, float(np.max(np.abs(expected_gain - gain))))
        np.testing.assert_allclose(gain, expected_gain, atol=1e-5, rtol=0, err_msg=f"{label}: {branch.id}")

    worst_mass = max(float(np.max(np.abs(values))) for values in mass_residual.values())
    np.testing.assert_allclose(worst_mass, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(heat_residual, 0, atol=1e-5, rtol=0)
    electricity += report["Network: Total Network Pump Power [W]"]
    pump_columns = [
        f"{component.name}: Pump Power [W]" for component in [*system.buildings, *system.ground_heat_exchangers]
    ]
    pump_columns.append("Network: Distribution Pump Power [W]")
    installed = [column for column in pump_columns if column in report]
    np.testing.assert_allclose(
        report[installed].sum(axis=1),
        report["Network: Total Network Pump Power [W]"],
        atol=(1 + len(installed)) * CSV_ROUNDING,
        rtol=0,
    )
    reported_dt = np.diff(report["Simulation: Elapsed Time [h]"], prepend=0.0)
    np.testing.assert_array_less(0, reported_dt)
    integral = float(np.dot(electricity, reported_dt))
    energy_error = abs(system.get_total_energy_consumption() - integral)
    power_rounding_wh = dt.sum() * (len(system.buildings) + 1) * CSV_ROUNDING
    time_rounding_wh = np.dot(abs(electricity), abs(reported_dt - dt))
    np.testing.assert_allclose(energy_error, 0, atol=power_rounding_wh + time_rounding_wh, rtol=0)
    return len(dt), worst_mass, worst_heat, integral / 1000, energy_error


def validate_case(label, demo, *, fixed_cycle=False, hybrid=False):
    path = DEMOS / f"{demo}.json"
    data = load_input_file(path)
    if fixed_cycle:
        data["buildings"]["building1"].update(four_hour_cycle())
        data["simulation_control"]["constant_cop"] = True
    if hybrid:
        data["simulation_control"]["load_method"] = "hybrid"
    diagnostics = validate_input_data(data)
    if diagnostics:
        raise ValueError(diagnostics)
    system = GHEHPSystem(path, initialization_dict=data)
    with record_flows(system) as (flows, pump_power):
        system.size_and_simulate()
    with TemporaryDirectory() as directory:
        output = Path(directory) / "timeseries.csv"
        system.create_output(output)
        return check_solution(label, system, data, flows, pump_power, pd.read_csv(output))


if __name__ == "__main__":
    cycle = HeatPumpFixedCOP("test", four_hour_cycle()).get_ground_loads()
    np.testing.assert_allclose(cycle, [3000, -4000, -1000, 0] * (HOURS_IN_YEAR // 4))
    print("Standalone load conversion passed.")
    for name, model, options in [
        ("one field, fixed COP", ONE_FIELD, {"fixed_cycle": True}),
        ("one field, variable COP", ONE_FIELD, {}),
        ("one field and a heat exchanger", "simulate_1_pipe_1_ghe_1_hx_1_bldg_district", {}),
        ("three fields, hybrid intervals", THREE_FIELDS, {"hybrid": True}),
        ("three fields, two-pipe", "BALTIMORE_simulate_2_pipe_3_ghe_6_bldg_district_HOURLY", {}),
        ("three fields, horizontal pipes", THREE_FIELDS + "_horizontal", {}),
    ]:
        with redirect_stdout(io.StringIO()):
            values = validate_case(name, model, **options)
        steps, mass, heat, kwh, wh_error = values
        print(f"{name}: {steps} steps, {mass:.3g} kg/s, {heat:.3g} W, {kwh:.3f} kWh, {wh_error:.3g} Wh", flush=True)
