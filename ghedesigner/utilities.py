from __future__ import annotations

import csv
from bisect import bisect_left
from collections.abc import Callable, Iterable
from json import dumps, loads
from math import isfinite, sqrt
from os import W_OK, X_OK, access
from os.path import expanduser
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from ghedesigner.constants import (
    HOURS_IN_YEAR,
    SIMULATION_CONSTANT_COP_COOLING_OFFSET,
    SIMULATION_CONSTANT_COP_HEATING_OFFSET,
)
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
    :return: -1, 0, or 1
    """
    return int(np.sign(x))


def check_bracket(sign_x_l, sign_x_r) -> bool:
    return sign_x_l * sign_x_r <= 0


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
    if minus == 0:
        return lower
    if plus == 0:
        return upper
    if sign(minus) != sign(plus):
        return brentq(objective_function, lower, upper, xtol=abs_tol, rtol=rel_tol, maxiter=max_iter)
    return lower if minus < 0 else upper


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


# A JSON list of paths that a CLI run must not overwrite, such as the original JSON behind a GUI run copy. A list
# separated by os.pathsep would split a path whose folder name contains the separator.
PROTECTED_PATHS_ENV = "GHEDESIGNER_PROTECTED_PATHS"


class OutputPathError(ValueError):
    """A planned output cannot be written safely."""


def _check_output_file_location(output_path: Path) -> None:
    if output_path.is_dir():
        raise OutputPathError(
            f"Output '{output_path}' is a directory. Rename or remove it, or choose another directory."
        )
    if output_path.exists():
        if not output_path.is_file():
            raise OutputPathError(f"Output '{output_path}' must be a regular file.")
        if not access(output_path, W_OK):
            raise OutputPathError(
                f"Output '{output_path}' is read-only. Make it writable, or choose another directory."
            )
        return
    # The nearest existing ancestor must be a writable directory for the run to create the output and its folders.
    ancestor = output_path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise OutputPathError(f"Output '{output_path}' cannot be created because '{ancestor}' is not a directory.")
    if not access(ancestor, W_OK | X_OK):
        raise OutputPathError(f"Output '{output_path}' cannot be created because '{ancestor}' is not writable.")


def holds_input_document(path: Path) -> bool:
    """Return whether a JSON file holds a GHEDesigner input document, which no run writes."""
    if path.suffix.casefold() != ".json":
        return False
    try:
        # The GUI opens an input saved with a byte-order mark, so such a file is an input too.
        document = loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise OutputPathError(f"Cannot check whether '{path}' holds an input document: {error}") from error
    except ValueError:
        return False
    return isinstance(document, dict) and "schema_version" in document


def check_output_paths(input_path: Path, output_paths: Iterable[Path], *, protected_paths: Iterable[Path] = ()) -> None:
    """Reject outputs that alias an input or another output, or that cannot be written.

    Checking every output first keeps a run from replacing some files before another fails.
    """
    protected_paths = (input_path, *protected_paths)
    destinations: set[Path] = set()
    file_ids: set[tuple[int, int]] = set()
    for output_path in output_paths:
        _check_output_file_location(output_path)
        destination = output_path.resolve()
        if destination in destinations:
            raise OutputPathError(f"Multiple outputs would write to '{output_path}'.")
        destinations.add(destination)
        try:
            stat = output_path.stat()
        except FileNotFoundError:
            if output_path.is_symlink():
                raise _linked_output_error(output_path) from None
            continue
        file_id = (stat.st_dev, stat.st_ino)
        if file_id in file_ids:
            raise OutputPathError(f"Multiple outputs would write to '{output_path}'.")
        file_ids.add(file_id)
        for source_path in protected_paths:
            try:
                same_file = output_path.samefile(source_path)
            except FileNotFoundError:
                continue
            if same_file:
                raise OutputPathError(f"Output '{output_path}' would overwrite input file '{source_path}'.")
        # The original input may sit in any output folder, such as a field's subfolder, where a GUI run cannot see it.
        if holds_input_document(output_path):
            raise OutputPathError(
                f"Output '{output_path}' would overwrite input file '{output_path.name}', which holds a GHEDesigner "
                "input. Move or rename it, or choose another output directory."
            )
        # Writing through a link would change another file, such as a load CSV the run cannot identify as an input.
        if output_path.is_symlink() or stat.st_nlink > 1:
            raise _linked_output_error(output_path)


def _linked_output_error(output_path: Path) -> OutputPathError:
    return OutputPathError(
        f"Output '{output_path}' is a link to another file, which the run would overwrite. Remove the link, or choose "
        "another directory."
    )


def _numeric_csv_cell(value: str) -> float | str:
    try:
        return float(value)
    except ValueError:
        return value


def _read_g_function_csv(path: Path) -> tuple[list[float], list[float]]:
    """Read the ln(t/ts) and g columns of a g-function CSV, whose quoted header may contain commas."""
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a regular g-function CSV file at '{path}'.")
    lntts_values: list[float] = []
    g_values: list[float] = []
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.reader(csv_file, strict=True)
        first_record = True
        for row in reader:
            if not row:
                continue
            # The historical and current writers use different column labels.
            match [_numeric_csv_cell(cell) for cell in row[:2]]:
                case [str(x), str(y)] if first_record and x.strip() and y.strip():
                    first_record = False
                    continue
                case [float(lntts), float(g)] if isfinite(lntts) and isfinite(g):
                    first_record = False
                case _:
                    raise ValueError(
                        f"'{path}' line {reader.line_num} needs finite ln(t/ts) and g values (found {row[:2]})."
                    )
            if lntts_values and lntts <= lntts_values[-1]:
                raise ValueError(f"'{path}' line {reader.line_num} needs a strictly increasing ln(t/ts) value.")
            lntts_values.append(lntts)
            g_values.append(g)
    if not g_values:
        raise ValueError(f"'{path}' contains no g-function values.")
    return lntts_values, g_values


def _summary_g_function_name(summary_path: Path, data: dict) -> str:
    """Name the g-function CSV written with a summary, such as Gfunction_B.csv for SimulationSummary_B.json."""
    if "g_function_file" in data:
        return Path(data["g_function_file"]).name
    # Older summaries do not record the file; their writer used the summary's suffix.
    prefix = "SimulationSummary"
    suffix = summary_path.stem[len(prefix) :] if summary_path.stem.startswith(prefix) else ""
    return f"Gfunction{suffix}.csv"


def write_idf(summary_path: Path, output_directory: Path | None = None) -> None:
    """Write out.idf to the requested directory or alongside the summary by default.

    The g-function comes from the CSV named in the summary, which sits beside it.
    """
    if output_directory is None:
        output_directory = summary_path.parent
    idf_path = output_directory / "out.idf"
    if summary_path.exists() and not summary_path.is_file():
        raise ValueError(f"Expected a regular JSON summary at '{summary_path}'.")
    data = loads(summary_path.read_text(encoding="utf-8-sig"))
    g_function_path = summary_path.parent / _summary_g_function_name(summary_path, data)
    check_output_paths(summary_path, [idf_path], protected_paths=[g_function_path])

    # Older summaries record only the physical borefield, whose double U-tube or coaxial pipes the IDF cannot describe.
    system_data = data.get("idf_system")
    if system_data is None or "pipe_outer_diameter" not in system_data["pipe_geometry"]:
        raise ValueError("This summary lacks U-tube properties for IDF export. Regenerate it from the original input.")
    lntts_vals, g_vals = _read_g_function_csv(g_function_path)

    nbh = system_data["number_of_boreholes"]
    fluid_density = system_data["fluid_density"]["value"]
    fluid_mdot = system_data["fluid_mass_flow_rate_per_borehole"]["value"]
    des_vdot = fluid_mdot * nbh / fluid_density

    soil_k = system_data["soil_thermal_conductivity"]["value"]
    soil_rho_cp = system_data["soil_volumetric_heat_capacity"]["value"] * 1000

    ground_model_type = "Site:GroundTemperature:Undisturbed:KusudaAchenbach"
    ground_model_name = "GTM Name"
    response_name = "Response Factors Name"
    properties_name = "Vert Props Name"
    system = [
        ("GroundHeatExchanger:System", ""),
        ("GHE System Name", "Name"),
        ("Inlet Node Name", "Inlet Node Name"),
        ("Outlet Node Name", "Outlet Node Name"),
        (f"{des_vdot:0.3e}", "Design Flow Rate {m3/s}"),
        (ground_model_type, "Undisturbed Ground Temperature Model Type"),
        (ground_model_name, "Undisturbed Ground Temperature Model Name"),
        (f"{soil_k:0.3f}", "Ground Thermal Conductivity {W/m-K}"),
        (f"{soil_rho_cp:0.3e}", "Ground Thermal Heat Capacity {J/m3-K}"),
        (response_name, "GHE:Vertical:ResponseFactors Object Name"),
    ]

    bh_depth = system_data["borehole_buried_depth"]["value"]
    bh_length = system_data["active_borehole_length"]["value"]
    bh_dia = system_data["borehole_diameter"]["value"]
    grout_k = system_data["grout_thermal_conductivity"]["value"]
    grout_rho_cp = system_data["grout_volumetric_heat_capacity"]["value"] * 1000
    pipe_k = system_data["pipe_thermal_conductivity"]["value"]
    pipe_rho_cp = system_data["pipe_volumetric_heat_capacity"]["value"] * 1000
    pipe_outer_dia = system_data["pipe_geometry"]["pipe_outer_diameter"]["value"]
    pipe_inner_dia = system_data["pipe_geometry"]["pipe_inner_diameter"]["value"]
    pipe_thickness = (pipe_outer_dia - pipe_inner_dia) / 2.0
    shank_space = system_data["shank_spacing"]["value"] + pipe_outer_dia

    properties = [
        ("GroundHeatExchanger:Vertical:Properties", ""),
        (properties_name, "Name"),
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
    ugt = system_data["soil_undisturbed_ground_temp"]["value"]

    ground_temps = [
        (ground_model_type, ""),
        (ground_model_name, "Name"),
        (f"{soil_k:0.2f}", "Soil Thermal Conductivity {W/m-K}"),
        (f"{soil_density:0.2f}", "Soil Density {kg/m3}"),
        (f"{soil_cp:0.2f}", "Soil Specific Heat {J/kg-K}"),
        (f"{ugt}", "Average Soil Surface Temperature {C}"),
        ("0", "Average Amplitude of Surface Temperature {deltaC}"),
        ("0", "Phase Shift of Minimum Surface Temperature {days}"),
    ]

    ref_ratio = system_data.get("g_function_reference_ratio", (bh_dia / 2.0) / bh_length)

    resp_factors = [
        ("GroundHeatExchanger:ResponseFactors", ""),
        (response_name, "Name"),
        (properties_name, "GHE:Vertical:Properties Object Name"),
        (f"{int(nbh)}", "Number of Boreholes"),
        (f"{ref_ratio:0.2e}", "G-Function Reference Ratio {dimensionless}"),
    ]

    for idx, (log_time, g_value) in enumerate(zip(lntts_vals, g_vals), start=1):
        resp_factors.append((str(log_time), f"g-Function Ln(T/Ts) Value {idx}"))
        resp_factors.append((str(g_value), f"g-Function g Value {idx}"))

    s = ""
    s += write_idf_object(system)
    s += "\n"
    s += write_idf_object(properties)
    s += "\n"
    s += write_idf_object(ground_temps)
    s += "\n"
    s += write_idf_object(resp_factors)

    output_directory.mkdir(parents=True, exist_ok=True)
    idf_path.write_text(s, encoding="utf-8")


def check_arg_bounds(min_val: float, max_val: float, min_val_name: str, max_val_name: str) -> None:
    if min_val > max_val:
        # always throw error here
        raise ValueError(f"{min_val_name} ({min_val}) should be less than or equal to {max_val_name} ({max_val})")


def float_tuple_to_string(float_tuple):
    return "_".join([str(val) for val in float_tuple])


def combine_sts_lts(log_time_lts: list, g_lts: list, log_time_sts: list, g_sts: list) -> interp1d:
    """Use the long-time response from its first sample onward."""
    sts_stop = bisect_left(log_time_sts, min(log_time_lts))
    return interp1d(log_time_sts[:sts_stop] + log_time_lts, g_sts[:sts_stop] + g_lts)


def write_json(write_path: Path, input_dict: dict, indent: int = 2) -> None:
    with write_path.open("w", encoding="utf-8") as f:
        f.write(dumps(input_dict, sort_keys=True, indent=indent, separators=(",", ": ")))


def write_flat_dict_to_csv(write_path: Path, input_dict: dict) -> None:
    with open(write_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(input_dict.keys())

        for row in zip(*input_dict.values()):
            writer.writerow(row)


def read_csv_column(
    file_path: str | Path, column: int | str, try_convert_to_numeric=True, *, skip_empty_lines=False
) -> list:
    """
    Read a CSV column. Named columns require a header. For a numbered column,
    a numeric first value is data and a nonnumeric first value is a header.

    Parameters:
        file_path (str or Path): Path to the CSV file.
        column (str or int): Column name (str) or index (int) to extract.
        try_convert_to_numeric (bool, optional): If True, convert column to numeric. Defaults to True.
        skip_empty_lines (bool, optional): Ignore records with no fields. Defaults to False.

    Returns:
        list: A list of values from the specified column.
    """

    values: list[float | str] = []
    with open(file_path, newline="", encoding="utf-8-sig") as csv_file:
        reader = (row for row in csv.reader(csv_file) if row or not skip_empty_lines)
        first_row = next(reader, None)
        if first_row is None:
            return values

        # Determine column index
        if isinstance(column, str):
            if first_row.count(column) > 1:
                raise ValueError(f"Column name '{column}' occurs more than once. Select it by column_number.")
            try:
                col_index = first_row.index(column)
            except ValueError:
                raise ValueError(f"Column name '{column}' not found in header.")
        elif isinstance(column, int):
            if column < 0 or column >= len(first_row):
                raise IndexError(f"Column index {column} out of range.")
            col_index = column
            first_value = _numeric_csv_cell(first_row[col_index])
            if isinstance(first_value, float):
                values.append(first_value if try_convert_to_numeric else first_row[col_index])
        else:
            raise TypeError("Column must be a string (name) or integer (index).")

        for row in reader:
            value = row[col_index] if len(row) > col_index else ""
            values.append(_numeric_csv_cell(value) if try_convert_to_numeric else value)

    return values


class LoadCsvError(ValueError):
    """An hourly load series could not be read from a CSV column."""


def get_loads(name, comp_type: str, data: dict) -> list[float]:
    if "heat_transfer_rate_values_w" in data:
        values = data["heat_transfer_rate_values_w"]
        for hour, value in enumerate(values, start=1):
            # JSON readers turn literals such as 1e400 or NaN into nonfinite floats that pass the schema.
            if not isfinite(value):
                raise ValueError(
                    f"Inline loads for {comp_type} '{name}' require a finite value at hour {hour} (found {value!r})."
                )
        return values

    if "column_name" in data and "column_number" in data:
        raise ValueError(f"Both column_name and column_number cannot be provided for loads in {comp_type}, '{name}'")
    if "column_name" in data:
        column = data["column_name"]
    elif "column_number" in data:
        column = data["column_number"]
    else:
        raise ValueError(f"column_name or column_number must be provided for loads in {comp_type}, '{name}'")

    path = resolve_load_path(data["file_path"])
    label = f"Load CSV '{path}', column {column!r} for {comp_type} '{name}'"
    try:
        if path.exists() and not path.is_file():
            raise ValueError("Expected a regular load CSV file.")
        values = read_csv_column(path, column, skip_empty_lines=True)
    except (OSError, ValueError, IndexError, csv.Error) as error:
        raise LoadCsvError(f"{label}: {error}") from error
    if len(values) != HOURS_IN_YEAR:
        raise LoadCsvError(f"{label} must contain exactly {HOURS_IN_YEAR} hourly values (found {len(values)}).")
    for hour, value in enumerate(values, start=1):
        if not isinstance(value, float) or not isfinite(value):
            raise LoadCsvError(f"{label} requires a finite numeric load at hour {hour} (found {value!r}).")
    return values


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


def get_combined_load_source(building_name: str, data: dict) -> dict | None:
    """Return the combined source if supplied on its own."""
    if "total_load_source" not in data:
        return None
    for key in ("heating_load_source", "cooling_load_source"):
        if key in data:
            raise ValueError(f"Building '{building_name}' cannot combine total_load_source with {key}.")
    return data["total_load_source"]


def get_building_loads(building_name: str, data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Read one year of building loads as non-negative heating and cooling series."""
    combined_source = get_combined_load_source(building_name, data)
    if combined_source is not None:
        signed = np.asarray(get_loads(building_name, SimCompType.HEAT_PUMP.name, combined_source), dtype=float)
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


def iter_building_load_sources(buildings: dict) -> Iterable[tuple[str, str, dict]]:
    for name, building in buildings.items():
        for key in ("total_load_source", "heating_load_source", "cooling_load_source"):
            if key in building:
                yield name, key, building[key]


def iter_load_csv_sources(data: dict[str, Any], *, include_unused: bool = False) -> Iterable[tuple[str, str, dict]]:
    """Yield load CSV sources used by the workflow, or every reference when protecting input files."""
    fields = data.get("ground_heat_exchangers", {})
    if not include_unused:
        fields = {name: ghe for name, ghe in fields.items() if "fixed_borefield" not in ghe}
    for name, ghe in fields.items():
        if "file_path" in ghe.get("loads", {}):
            yield name, "loads", ghe["loads"]
    # A standalone fixed field exports its g-function without consuming building loads.
    if include_unused or fields or data.get("network") is not None:
        for name, key, source in iter_building_load_sources(data.get("buildings", {})):
            if "file_path" in source:
                yield name, key, source


def resolve_load_path(value: str | Path, base_directory: Path | None = None) -> Path:
    path = Path(expanduser(value))
    if base_directory is not None and not path.is_absolute():
        return (base_directory / path).resolve()
    return path


def absolutize_file_paths(json_path: Path, inplace: bool = False) -> dict:
    """
    Read an input JSON file and convert load CSV references to absolute paths. Relative paths are resolved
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

    data = loads(json_path.read_text(encoding="utf-8-sig"))

    for _, _, source in iter_load_csv_sources(data, include_unused=True):
        source["file_path"] = str(resolve_load_path(source["file_path"], base_dir))

    if inplace:
        json_path.write_text(dumps(data, indent=2), encoding="utf-8")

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


def constant_cop_temperature(ugt: float, offset: float, beta: float = 0.1) -> float:
    """Return the default map evaluation temperature used by the constant-COP district simulation."""
    return (1 - beta) * (ugt + offset) + beta * ugt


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
