from __future__ import annotations

import csv
from collections.abc import Callable
from json import dumps, loads
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from ghedesigner.constants import SIMULATION_CONSTANT_COP_COOLING_OFFSET, SIMULATION_CONSTANT_COP_HEATING_OFFSET
from ghedesigner.enums import SimCompType


# Time functions
# --------------
def eskilson_log_times():
    # Return a list of Eskilson's original 27 dimensionless points in time
    return [
        -8.5,
        -7.8,
        -7.2,
        -6.5,
        -5.9,
        -5.2,
        -4.5,
        -3.963,
        -3.27,
        -2.864,
        -2.577,
        -2.171,
        -1.884,
        -1.191,
        -0.497,
        -0.274,
        -0.051,
        0.196,
        0.419,
        0.642,
        0.873,
        1.112,
        1.335,
        1.679,
        2.028,
        2.275,
        3.003,
    ]


# Spatial functions
# -----------------
def borehole_spacing(borehole, coordinates):
    # Use the distance between the first pair of coordinates as the B-spacing
    x_0, y_0 = coordinates[0]
    if len(coordinates) == 1:
        # Set the spacing to be the borehole radius if there's just one borehole
        return borehole.r_b
    elif len(coordinates) > 1:
        x_1, y_1 = coordinates[1]
        return max(borehole.r_b, sqrt((x_1 - x_0) ** 2 + (y_1 - y_0) ** 2))
    else:
        raise ValueError("The coordinates_domain needs to contain a positive number of (x, y) pairs.")


def length_of_side(n, b):
    return (n - 1) * b


# Design oriented functions
# -------------------------
def sign(x: float) -> int:
    """
    Determine the sign of a value, pronounced "sig-na"
    :param x: the input value
    :type x: float
    :return: a 1 or a -1
    """
    return int(abs(x) / x)


def check_bracket(sign_x_l, sign_x_r) -> bool:
    return sign_x_l < 0 < sign_x_r or sign_x_r < 0 < sign_x_l
    # True if bracketed the root


def solve_root(
    x: float,
    objective_function: Callable[..., Any],
    lower: float | None = None,
    upper: float | None = None,
    abs_tol=1.0e-6,
    rel_tol=1.0e-6,
    max_iter=50,
):
    # Vary flow rate to match the convective resistance

    # Use Brent Quadratic to find the root
    # Define a lower and upper for thermal conductivities
    if lower is None:
        lower = x / 100.0
    if upper is None:
        upper = x * 10.0
    # Check objective function upper and lower bounds to make sure the root is
    # bracketed
    minus = objective_function(lower)
    plus = objective_function(upper)
    # get signs of upper and lower thermal conductivity bounds
    kg_minus_sign = int(minus / abs(minus))
    kg_plus_sign = int(plus / abs(plus))

    # Solve the root if we can, if not, take the higher value
    if kg_plus_sign != kg_minus_sign:
        x = brentq(objective_function, lower, upper, xtol=abs_tol, rtol=rel_tol, maxiter=max_iter)
    elif kg_plus_sign == -1 and kg_minus_sign == -1:
        x = lower
    elif kg_plus_sign == 1 and kg_minus_sign == 1:
        x = upper

    return x


def write_idf_object(data: list) -> str:
    s = ""
    num_leading_pad_spaces = 4
    leading_pad = " " * num_leading_pad_spaces
    num_fields = len(data)

    for idx, (val, comment) in enumerate(data):
        len_val = len(val)
        comment_col_no = 30
        num_mid_pad = comment_col_no - num_leading_pad_spaces - len_val

        num_mid_pad = max(num_mid_pad, 2)

        mid_pad = " " * num_mid_pad

        if idx == 0:
            # writing object header
            s += f"{val},\n"
        elif (idx + 1) == num_fields:
            # writing last field. conclude with semicolon
            s += f"{leading_pad}{val};{mid_pad}!- {comment}\n"
        else:
            s += f"{leading_pad}{val},{mid_pad}!- {comment}\n"

    return s


def write_idf(summary_path: Path) -> None:
    data = loads(summary_path.read_text())

    # assuming the g-function file lives next to the summary file path...
    root_dir = summary_path.parent
    g_function_path = root_dir / "Gfunction.csv"
    g_function_arr = np.genfromtxt(g_function_path, delimiter=",")

    nbh = data["ghe_system"]["number_of_boreholes"]
    fluid_density = data["ghe_system"]["fluid_density"]["value"]
    fluid_mdot = data["ghe_system"]["fluid_mass_flow_rate_per_borehole"]["value"]
    des_vdot = fluid_mdot * nbh / fluid_density

    soil_k = data["ghe_system"]["soil_thermal_conductivity"]["value"]
    soil_rho_cp = data["ghe_system"]["soil_volumetric_heat_capacity"]["value"] * 1000

    system = [
        ("GroundHeatExchanger:System", ""),
        ("GHE System Name", "Name"),
        ("Inlet Node Name", "Inlet Node Name"),
        ("Outlet Node Name", "Outlet Node Name"),
        (f"{des_vdot:0.3e}", "Design Flow Rate {m3/s}"),
        ("Ground Temp Obj Type", "Undisturbed Ground Temperature Model Type"),
        ("Ground Temp Obj Name", "Undisturbed Ground Temperature Model Name"),
        (f"{soil_k:0.3f}", "Ground Thermal Conductivity {W/m-K}"),
        (f"{soil_rho_cp:0.3e}", "Ground Thermal Heat Capacity {J/m3-K}"),
        ("g-functions Obj Name", "GHE:Vertical:ResponseFactors Object Name"),
    ]

    bh_depth = data["ghe_system"]["borehole_buried_depth"]["value"]
    bh_length = data["ghe_system"]["active_borehole_length"]["value"]
    bh_dia = data["ghe_system"]["borehole_diameter"]["value"]
    grout_k = data["ghe_system"]["grout_thermal_conductivity"]["value"]
    grout_rho_cp = data["ghe_system"]["grout_volumetric_heat_capacity"]["value"] * 1000
    pipe_k = data["ghe_system"]["pipe_thermal_conductivity"]["value"]
    pipe_rho_cp = data["ghe_system"]["pipe_volumetric_heat_capacity"]["value"] * 1000
    pipe_outer_dia = data["ghe_system"]["pipe_geometry"]["pipe_outer_diameter"]["value"]
    pipe_inner_dia = data["ghe_system"]["pipe_geometry"]["pipe_inner_diameter"]["value"]
    pipe_thickness = (pipe_outer_dia - pipe_inner_dia) / 2.0
    shank_space = data["ghe_system"]["shank_spacing"]["value"] + pipe_outer_dia

    properties = [
        ("GroundHeatExchanger:Vertical:Properties", ""),
        ("Vert Props Name", "Name"),
        (f"{bh_depth:0.2f}", "Depth of Top of Borehole {m}"),
        (f"{bh_length:0.2f}", "Borehole Length {m}"),
        (f"{bh_dia:0.4f}", "Borehole Diameter {m}"),
        (f"{grout_k:0.2f}", "Grout Thermal Conductivity {W/m-K}"),
        (f"{grout_rho_cp:0.3e}", "Grout Thermal Heat Capacity {J/m3-K}"),
        (f"{pipe_k:0.2f}", "Pipe Thermal Conductivity {W/m-K}"),
        (f"{pipe_rho_cp:0.3e}", "Pipe Thermal Heat Capacity {J/m3-K}"),
        (f"{pipe_outer_dia:0.3e}", "Pipe Outer Diameter {m}"),
        (f"{pipe_thickness:0.3e}", "Pipe Thickness {m}"),
        (f"{shank_space:0.3e}", "U-Tube Distance {m}"),
    ]

    soil_density = 2500
    soil_cp = soil_rho_cp / soil_density
    ugt = data["ghe_system"]["soil_undisturbed_ground_temp"]["value"]

    ground_temps = [
        ("Site:GroundTemperature:Undisturbed:KusudaAchenbach", ""),
        ("GTM Name", "Name"),
        (f"{soil_k:0.2f}", "Soil Thermal Conductivity {W/m-K}"),
        (f"{soil_density:0.2f}", "Soil Density {kg/m3}"),
        (f"{soil_cp:0.2f}", "Soil Specific Heat {J/kg-K}"),
        (f"{ugt}", "Average Soil Surface Temperature {C}"),
        ("0", "Average Amplitude of Surface Temperature {deltaC}"),
        ("0", "Phase Shift of Minimum Surface Temperature {days}"),
    ]

    ref_ratio = (bh_dia / 2.0) / bh_length
    lntts_vals = g_function_arr[1:, 0]
    g_vals = g_function_arr[1:, 1]

    resp_factors = [
        ("GroundHeatExchanger:ResponseFactors", ""),
        ("Response Factors Name", "Name"),
        ("Vert Props Name", "GHE:Vertical:Properties Object Name"),
        (f"{int(nbh)}", "Number of Boreholes"),
        (f"{ref_ratio:0.2e}", "G-Function Reference Ratio {dimensionless}"),
    ]

    for idx in range(len(g_vals)):
        resp_factors.append((f"{lntts_vals[idx]:0.3f}", f"g-Function Ln(T/Ts) Value {idx + 1}"))
        resp_factors.append((f"{g_vals[idx]:0.3f}", f"g-Function g Value {idx + 1}"))

    s = ""
    s += write_idf_object(system)
    s += "\n"
    s += write_idf_object(properties)
    s += "\n"
    s += write_idf_object(ground_temps)
    s += "\n"
    s += write_idf_object(resp_factors)

    idf_path = root_dir / "out.idf"
    idf_path.write_text(s)


def check_arg_bounds(min_val: float, max_val: float, min_val_name: str, max_val_name: str) -> None:
    if min_val > max_val:
        # always throw error here
        raise ValueError(f"{min_val_name} ({min_val}) should be less than or equal to {max_val_name} ({max_val})")


def float_tuple_to_string(float_tuple):
    return "_".join([str(val) for val in float_tuple])


def combine_sts_lts(log_time_lts: list, g_lts: list, log_time_sts: list, g_sts: list) -> interp1d:
    # make sure the short time step doesn't overlap with the long time step
    max_log_time_sts = max(log_time_sts)
    min_log_time_lts = min(log_time_lts)

    if max_log_time_sts < min_log_time_lts:
        log_time = log_time_sts + log_time_lts
        g = g_sts + g_lts
    else:
        # find where to stop in sts
        i = 0
        value = log_time_sts[i]
        while value <= min_log_time_lts:
            i += 1
            value = log_time_sts[i]
        log_time = log_time_sts[0:i] + log_time_lts
        g = g_sts[0:i] + g_lts
    g = interp1d(log_time, g)

    return g


def write_json(write_path: Path, input_dict: dict, indent: int = 2) -> None:
    with write_path.open("w") as f:
        f.write(dumps(input_dict, sort_keys=True, indent=indent, separators=(",", ": ")))


def write_flat_dict_to_csv(write_path: Path, input_dict: dict) -> None:
    with open(write_path, "w") as f:
        writer = csv.writer(f)
        writer.writerow(input_dict.keys())

        for row in zip(*input_dict.values()):
            writer.writerow(row)


def read_csv_column(file_path: str | Path, column: int | str, try_convert_to_numeric=True) -> list:
    """
    Reads a specific column from a CSV file.

    Parameters:
        file_path (str or Path): Path to the CSV file.
        column (str or int): Column name (str) or index (int) to extract.
        try_convert_to_numeric (bool, optional): If True, convert column to numeric. Defaults to True.

    Returns:
        list: A list of values from the specified column.
    """
    values = []

    with open(file_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader)

        # Determine column index
        if isinstance(column, str):
            try:
                col_index = header.index(column)
            except ValueError:
                raise ValueError(f"Column name '{column}' not found in header.")
        elif isinstance(column, int):
            if column < 0 or column >= len(header):
                raise IndexError(f"Column index {column} out of range.")
            col_index = column
        else:
            raise TypeError("Column must be a string (name) or integer (index).")

        for row in reader:
            if len(row) > col_index:
                values.append(row[col_index])
            else:
                values.append("")  # Handle missing/short rows

        def try_convert(val):
            try:
                return float(val)
            except (ValueError, TypeError):
                return val

        if try_convert_to_numeric:
            values = [try_convert(x) for x in values]

    return values


def get_loads(name, comp_type: str, data: dict) -> list[float]:
    if "heat_transfer_rate_values_w" in data:
        return data["heat_transfer_rate_values_w"]
    else:
        if "column_name" in data and "column_number" in data:
            raise ValueError(
                f"Both column_name and column_number cannot be provided for loads in {comp_type}, '{name}'"
            )
        elif "column_name" in data:
            column = data["column_name"]
        elif "column_number" in data:
            column = data["column_number"]
        else:
            raise ValueError(f"column_name or column_number must be provided for loads in {comp_type}, '{name}'")

        return read_csv_column(data["file_path"], column)


def validate_nonnegative_loads(loads, load_type: str, building_name: str) -> np.ndarray:
    """Return building loads as floats after checking that none are negative."""
    values = np.asarray(loads, dtype=float)
    negative_indices = np.flatnonzero(values < 0.0)
    if negative_indices.size:
        first_index = int(negative_indices[0])
        raise ValueError(
            f"{load_type.capitalize()} loads for building '{building_name}' must be non-negative; "
            f"found {negative_indices.size} negative value(s), first at position {first_index + 1} "
            f"({values[first_index]:g} W), minimum {values[negative_indices].min():g} W."
        )
    return values


def get_building_loads(building_name: str, data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Read one year of building loads as non-negative heating and cooling series."""
    if "total_load_source" in data:
        signed = np.asarray(
            get_loads(building_name, SimCompType.HEAT_PUMP.name, data["total_load_source"]), dtype=float
        )
        return np.maximum(signed, 0.0), np.maximum(-signed, 0.0)

    def read_mode(mode: str) -> np.ndarray | None:
        source = data.get(f"{mode}_load_source")
        if source is None:
            return None
        loads = get_loads(building_name, SimCompType.HEAT_PUMP.name, source)
        return validate_nonnegative_loads(loads, mode, building_name)

    heating = read_mode("heating")
    cooling = read_mode("cooling")
    if heating is None:
        if cooling is None:
            raise ValueError(f"Building '{building_name}' has no heating or cooling load.")
        heating = np.zeros_like(cooling)
    if cooling is None:
        cooling = np.zeros_like(heating)
    return heating, cooling


def absolutize_file_paths(json_path: Path, inplace: bool = False) -> dict:
    """
    Read a JSON file, traverse all nested structures, and convert any
    'file_path' entries to absolute paths. Relative paths are resolved
    relative to the JSON file's directory.

    Parameters
    ----------
    json_path : Path
        Path to the input JSON file.
    inplace : bool, optional
        If True, overwrite the input file with updated paths.
        If False, return the updated data only.

    Returns
    -------
    dict
        The updated JSON data.
    """

    json_path = json_path.resolve()
    base_dir = json_path.parent

    data = loads(json_path.read_text())

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == "file_path" and isinstance(value, str):
                    path = Path(value)
                    if not path.is_absolute():
                        obj[key] = str((base_dir / path).resolve())
                else:
                    _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(data)

    if inplace:
        json_path.write_text(dumps(data, indent=2))

    return data


def load_input_file(f_path: Path) -> dict:
    return absolutize_file_paths(f_path, inplace=False)


def bounded_quadratic_value(temperature, quadratic, linear, constant, minimum_temperature, maximum_temperature):
    """Evaluate a quadratic while holding its value constant outside the fitted temperature range."""
    bounded_temperature = np.clip(temperature, minimum_temperature, maximum_temperature)
    return quadratic * bounded_temperature**2 + linear * bounded_temperature + constant


def bounded_quadratic_slope(temperature, quadratic, linear, minimum_temperature, maximum_temperature):
    """Evaluate the bounded quadratic derivative, which is zero outside the fitted range."""
    temperature_array = np.asarray(temperature)
    bounded_temperature = np.clip(temperature_array, minimum_temperature, maximum_temperature)
    curve_slope = 2.0 * quadratic * bounded_temperature + linear
    bounded_slope = np.where(
        (temperature_array < minimum_temperature) | (temperature_array > maximum_temperature),
        0.0,
        curve_slope,
    )
    return float(bounded_slope) if np.isscalar(temperature) else bounded_slope


class HPmodel:
    def __init__(self, hp_id: str, hp_data: dict, ugt):
        self.name = hp_id

        heating_ratio = hp_data["heating_performance"]["heat_transfer_ratio_curve"]
        cooling_ratio = hp_data["cooling_performance"]["heat_transfer_ratio_curve"]
        heating_capacity = hp_data["heating_performance"]["capacity_curve"]
        cooling_capacity = hp_data["cooling_performance"]["capacity_curve"]

        self.a_htg = heating_ratio["quadratic_coefficient_per_c_squared"]
        self.b_htg = heating_ratio["linear_coefficient_per_c"]
        self.c_htg = heating_ratio["constant_coefficient"]

        self.a_clg = cooling_ratio["quadratic_coefficient_per_c_squared"]
        self.b_clg = cooling_ratio["linear_coefficient_per_c"]
        self.c_clg = cooling_ratio["constant_coefficient"]

        self.c1_htg = heating_capacity["quadratic_coefficient_w_per_c_squared"]
        self.c2_htg = heating_capacity["linear_coefficient_w_per_c"]
        self.c3_htg = heating_capacity["constant_coefficient_w"]

        self.c1_clg = cooling_capacity["quadratic_coefficient_w_per_c_squared"]
        self.c2_clg = cooling_capacity["linear_coefficient_w_per_c"]
        self.c3_clg = cooling_capacity["constant_coefficient_w"]

        self.cooling_min_temp = hp_data["cooling_performance"].get(
            "minimum_curve_temperature_c", ugt - SIMULATION_CONSTANT_COP_HEATING_OFFSET
        )
        self.cooling_max_temp = hp_data["cooling_performance"].get(
            "maximum_curve_temperature_c", ugt + SIMULATION_CONSTANT_COP_COOLING_OFFSET
        )

        self.heating_min_temp = hp_data["heating_performance"].get(
            "minimum_curve_temperature_c", ugt - SIMULATION_CONSTANT_COP_HEATING_OFFSET
        )
        self.heating_max_temp = hp_data["heating_performance"].get(
            "maximum_curve_temperature_c", ugt + SIMULATION_CONSTANT_COP_COOLING_OFFSET
        )

        if self.cooling_min_temp > self.cooling_max_temp:
            raise ValueError("Cooling minimum curve temperature cannot exceed its maximum curve temperature.")
        if self.heating_min_temp > self.heating_max_temp:
            raise ValueError("Heating minimum curve temperature cannot exceed its maximum curve temperature.")

        self.m_flow_single_hp = hp_data["design_mass_flow_rate_kg_per_s"]
        self.design_pressure_loss = hp_data["design_pressure_drop_pa"]
        self.pump_efficiency = hp_data["pump_efficiency_fraction"]

    def heating_ratio(self, temperature):
        return bounded_quadratic_value(
            temperature,
            self.a_htg,
            self.b_htg,
            self.c_htg,
            self.heating_min_temp,
            self.heating_max_temp,
        )

    def cooling_ratio(self, temperature):
        return bounded_quadratic_value(
            temperature,
            self.a_clg,
            self.b_clg,
            self.c_clg,
            self.cooling_min_temp,
            self.cooling_max_temp,
        )

    def heating_ratio_slope(self, temperature):
        return bounded_quadratic_slope(
            temperature,
            self.a_htg,
            self.b_htg,
            self.heating_min_temp,
            self.heating_max_temp,
        )

    def cooling_ratio_slope(self, temperature):
        return bounded_quadratic_slope(
            temperature,
            self.a_clg,
            self.b_clg,
            self.cooling_min_temp,
            self.cooling_max_temp,
        )

    def heating_capacity(self, temperature):
        return bounded_quadratic_value(
            temperature,
            self.c1_htg,
            self.c2_htg,
            self.c3_htg,
            self.heating_min_temp,
            self.heating_max_temp,
        )

    def cooling_capacity(self, temperature):
        return bounded_quadratic_value(
            temperature,
            self.c1_clg,
            self.c2_clg,
            self.c3_clg,
            self.cooling_min_temp,
            self.cooling_max_temp,
        )
