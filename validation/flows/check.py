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
from ghedesigner.network import FLOW_TOLERANCE, BranchType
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


def check_building(building, system, data, dt, flow, tap_rise, report):
    settings = data["buildings"][building.name]
    ground_temp = data["soil"]["undisturbed_ground_temperature_c"]
    total_power = np.zeros_like(dt)
    local_pump = np.zeros_like(dt)
    equipment_loss = np.zeros_like(dt)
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
            selected &= mode_flow > 0
            equipment_loss[selected] = hydraulics["design_pressure_drop_pa"]
            local_pump[selected] = (
                abs(flow[selected])
                * hydraulics["design_pressure_drop_pa"]
                / (system.fluid.rho * hydraulics["pump_efficiency_fraction"])
            )

    np.testing.assert_allclose(abs(flow), requested_flow, atol=1e-9, rtol=0)
    pump = local_pump
    if system.network_type == "two_pipe":
        pump_id = data["network"]["component_pumps"][building.name]
        efficiency = data["network"]["pumps"][pump_id]["wire_to_water_efficiency_fraction"]
        pump = abs(flow) * np.maximum(tap_rise + equipment_loss, 0) / (system.fluid.rho * efficiency)
    gain = building.clg_vals - building.htg_vals + total_power
    for quantity, values in [
        ("Pump Mass Flow Rate [kg/s]", abs(flow)),
        ("Pump Power [W]", pump),
        ("Total Pressure Loss [Pa]", equipment_loss),
        ("Total Heat Pump Power [W]", total_power),
        ("Source-Side Net Heat Transfer Rate [W]", -gain),
    ]:
        np.testing.assert_allclose(report[f"{building.name}: {quantity}"], values, rtol=0, atol=CSV_ROUNDING)
    return gain


def single_u_pressure_loss(flow, diameter, height, density, viscosity):
    """Down-and-back smooth-tube loss using the same transition interval as BHResist."""
    laminar_limit, turbulent_limit = 2000, 4000
    re = 4 * flow / (np.pi * diameter * viscosity)
    # Use Poiseuille directly for laminar flow, including zero.
    laminar = 128 * viscosity * (2 * height) * flow / (np.pi * diameter**4 * density)
    turbulent_factor = (0.79 * np.log(np.maximum(re, laminar_limit)) - 1.64) ** -2
    turbulent = turbulent_factor * (2 * height / diameter) * (4 * flow / (np.pi * diameter**2)) ** 2 / (2 * density)
    weight = 1 / (1 + np.exp(-np.clip((re - 3000) / 200, -5, 5)))
    return np.where(
        re < laminar_limit, laminar, np.where(re > turbulent_limit, turbulent, laminar + weight * (turbulent - laminar))
    )


def check_field(ghe, system, data, flow, report):
    gain = ghe.q_ghe * ghe.nbh * ghe.height
    np.testing.assert_allclose(report[f"{ghe.name}: Heat Transfer Rate [W]"], gain, atol=CSV_ROUNDING, rtol=0)
    spec = data["ground_heat_exchangers"][ghe.name]
    local = abs(flow)
    if ghe.circulation_pump:
        design = spec["design_volumetric_flow_rate_per_borehole_l_per_s"] * ghe.nbh * system.fluid.rho / 1000
        settings = spec["circulation_pump"]
        local = np.maximum(abs(flow), design * settings["minimum_flow_fraction"])
        fraction = local / design if design > 0 else np.zeros_like(local)
        loss = settings["reference_pressure_drop_pa"] * settings["pressure_drop_multiplier"] * fraction**2
        pump = local * loss / (system.fluid.rho * settings["wire_to_water_efficiency_fraction"])
        for quantity, values in [
            ("Network Branch Mass Flow Rate [kg/s]", flow),
            ("Pump Mass Flow Rate [kg/s]", local),
            ("Local Recirculation Flow Rate [kg/s]", local - abs(flow)),
            ("Pump Power [W]", pump),
        ]:
            np.testing.assert_allclose(report[f"{ghe.name}: {quantity}"], values, atol=CSV_ROUNDING, rtol=0)
    if spec["pipe"]["arrangement"] != "single_u_tube":
        raise ValueError("The borehole pressure-loss reference covers single U-tubes.")
    borehole_loss = np.zeros_like(local)
    if ghe.nbh:
        fluid = system.fluid.scp_fluid
        density = np.array([fluid.density(t) for t in ghe.t_mean])
        viscosity = np.array([fluid.mu(t) for t in ghe.t_mean])
        borehole_loss = single_u_pressure_loss(
            local / ghe.nbh, spec["pipe"]["inner_diameter_m"], ghe.height, density, viscosity
        )
    for quantity, values in [
        ("Total Pressure Loss [Pa]", borehole_loss),
        ("Pressure Loss [Pa/m]", borehole_loss / ghe.height if ghe.nbh else borehole_loss),
    ]:
        np.testing.assert_allclose(report[f"{ghe.name}: {quantity}"], values, atol=CSV_ROUNDING, rtol=0)
    return gain


@contextmanager
def record_flows(system):
    graph = system.network_graph
    branches = list(graph.branches.values())
    # Keep the selected sizing pass when several candidates use the same network.
    flows = {branch.id: deque(maxlen=system.num_timesteps) for branch in branches}
    solve = graph.solve_hydraulics

    def record_hydraulics(**kwargs):
        result = solve(**kwargs)
        for branch in branches:
            flows[branch.id].append(result.branch_flows[branch.id])
        return result

    with patch.object(graph, "solve_hydraulics", record_hydraulics):
        yield flows


def check_network_head(system, data, flows, report):
    """Sum signed Darcy and minor losses along the input's ordered pipe runs."""
    laminar_limit = 2300
    network = data["network"]
    one_pipe = network["type"] == "one_pipe"
    cumulative = np.zeros(system.num_timesteps)
    stations = [station["component_id"] for station in network["stations"]]
    path = {stations[0]: cumulative}
    for segment in network["segments"]:
        model = segment.get("thermal_model_id")
        pipe = data["horizontal_piping"][model]["pipe"] if model else segment
        diameter = pipe["inner_diameter_m" if model else "diameter_m"]
        length = segment["length_m"]
        for suffix in ("",) if one_pipe else ("_supply", "_return"):
            flow = np.asarray(flows[segment["id"] + suffix])
            velocity = 4 * flow / (system.fluid.rho * np.pi * diameter**2)
            re = 4 * abs(flow) / (np.pi * diameter * system.fluid.mu)
            roughness = pipe["surface_roughness_m"] / diameter
            friction = (-1.8 * np.log10((roughness / 3.7) ** 1.11 + 6.9 / np.maximum(re, laminar_limit))) ** -2
            dynamic = system.fluid.rho * velocity * abs(velocity) / 2
            major = np.where(
                re < laminar_limit,
                32 * system.fluid.mu * length * velocity / diameter**2,
                friction * length / diameter * dynamic,
            )
            drop = major + segment["minor_loss_coefficient"] * dynamic
            cumulative = cumulative + drop
            if model and system.use_horizontal:
                for column, reference in [
                    ("Total Pressure Loss [Pa]", abs(drop)),
                    ("Pressure Loss [Pa/m]", abs(drop) / length),
                ]:
                    np.testing.assert_allclose(report[f"{model}: {column}"], reference, atol=CSV_ROUNDING, rtol=0)
        path[segment["to_component_id"]] = cumulative

    def device_loss(name, spec):
        settings = spec.get("hydraulics", {})
        branch = system.network_branch_by_component[name]
        flow = np.asarray(flows[branch.id])
        drop = (
            settings.get("reference_pressure_drop_pa", 0)
            * (flow / settings.get("reference_mass_flow_rate_kg_per_s", 1)) ** 2
        )
        return flow, drop

    if one_pipe:
        for name, spec in data.get("source_sink_heat_exchangers", {}).items():
            if name in stations:
                _, drop = device_loss(name, spec)
                cumulative += drop
        pump_id = network["distribution_pump"]["pump_id"]
        efficiency = network["pumps"][pump_id]["wire_to_water_efficiency_fraction"]
        flow = np.asarray(flows[system.distribution_pump_branch.id])
        power = cumulative * flow / (system.fluid.rho * efficiency)
        np.testing.assert_allclose(report["Network: Distribution Pump Power [W]"], power, atol=CSV_ROUNDING, rtol=0)
        return {}

    # For every building, the active field with the greatest required round-trip head governs.
    offsets = []
    for field in system.ground_heat_exchangers:
        flow, drop = device_loss(field.name, data["ground_heat_exchangers"][field.name])
        offsets.append(np.where(flow > FLOW_TOLERANCE, drop - path[field.name], -np.inf))
    offset = np.max(offsets, axis=0)
    return {b.name: path[b.name] + np.where(np.isfinite(offset), offset, 0) for b in system.buildings}


def check_solution(label, system, data, flows, report):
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
    tap_rises = check_network_head(system, data, flows, report)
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
            expected_gain = check_building(building, system, data, dt, flow, tap_rises.get(building.name), report)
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
        worst_heat = max(worst_heat, float(np.max(np.abs(expected_gain - gain))))
        np.testing.assert_allclose(gain, expected_gain, atol=1e-5, rtol=0, err_msg=f"{label}: {branch.id}")

    worst_mass = max(float(np.max(np.abs(values))) for values in mass_residual.values())
    np.testing.assert_allclose(worst_mass, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(heat_residual, 0, atol=1e-5, rtol=0)
    electricity += report["Network: Total Network Pump Power [W]"]
    subtotals = []
    for group, components in [("Building", system.buildings), ("GHE", system.ground_heat_exchangers)]:
        columns = [f"{c.name}: Pump Power [W]" for c in components if f"{c.name}: Pump Power [W]" in report]
        subtotal = f"Network: Total {group} Pump Power [W]"
        np.testing.assert_allclose(
            report[columns].sum(axis=1), report[subtotal], atol=(1 + len(columns)) * CSV_ROUNDING, rtol=0
        )
        subtotals.append(subtotal)
    if "Network: Distribution Pump Power [W]" in report:
        subtotals.append("Network: Distribution Pump Power [W]")
    np.testing.assert_allclose(
        report[subtotals].sum(axis=1),
        report["Network: Total Network Pump Power [W]"],
        atol=(1 + len(subtotals)) * CSV_ROUNDING,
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


def validate_case(label, demo, *, fixed_cycle=False, hybrid=False, exchanger_loss=False):
    path = DEMOS / f"{demo}.json"
    data = load_input_file(path)
    if fixed_cycle:
        data["buildings"]["building1"].update(four_hour_cycle())
        data["simulation_control"]["constant_cop"] = True
    if hybrid:
        data["simulation_control"]["load_method"] = "hybrid"
    if exchanger_loss:
        data["source_sink_heat_exchangers"]["hx1"]["hydraulics"] = {
            "type": "passive",
            "reference_mass_flow_rate_kg_per_s": 1,
            "reference_pressure_drop_pa": 20_000,
        }
        data["network"]["segments"][0]["minor_loss_coefficient"] = 2
    diagnostics = validate_input_data(data)
    if diagnostics:
        raise ValueError(diagnostics)
    system = GHEHPSystem(path, initialization_dict=data)
    with record_flows(system) as flows:
        system.size_and_simulate()
    with TemporaryDirectory() as directory:
        output = Path(directory) / "timeseries.csv"
        system.create_output(output)
        report = pd.read_csv(output)
        results = check_solution(label, system, data, flows, report)
        pump_kwh = np.diff(system.time_array) @ report["Network: Total Network Pump Power [W]"] / 1000
        return results, pump_kwh


if __name__ == "__main__":
    cycle = HeatPumpFixedCOP("test", four_hour_cycle()).get_ground_loads()
    np.testing.assert_allclose(cycle, [3000, -4000, -1000, 0] * (HOURS_IN_YEAR // 4))
    print("Standalone load conversion passed.")
    for name, model, options in [
        ("one field, fixed COP", ONE_FIELD, {"fixed_cycle": True}),
        ("one field, variable COP", ONE_FIELD, {}),
        ("one field and a heat exchanger", "simulate_1_pipe_1_ghe_1_hx_1_bldg_district", {}),
        (
            "one field, exchanger and fitting losses",
            "simulate_1_pipe_1_ghe_1_hx_1_bldg_district",
            {"exchanger_loss": True},
        ),
        ("three fields, hybrid intervals", THREE_FIELDS, {"hybrid": True}),
        ("three fields, two-pipe", "BALTIMORE_simulate_2_pipe_3_ghe_6_bldg_district_HOURLY", {}),
        ("three fields, horizontal pipes", THREE_FIELDS + "_horizontal", {}),
    ]:
        with redirect_stdout(io.StringIO()):
            values, pump_kwh = validate_case(name, model, **options)
        steps, mass, heat, kwh, wh_error = values
        print(
            f"{name}: {steps} steps, {mass:.3g} kg/s, {heat:.3g} W, "
            f"{pump_kwh:.3f} kWh pumping, {kwh:.3f} kWh total, {wh_error:.3g} Wh rounding",
            flush=True,
        )
