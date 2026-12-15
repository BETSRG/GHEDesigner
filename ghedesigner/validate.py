#!/usr/bin/env python3
import argparse
import copy
import json
import logging
import re
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from itertools import islice, pairwise, product
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft7Validator, validators
from jsonschema.exceptions import ValidationError
from scipy.spatial import KDTree

from ghedesigner.constants import (
    DEG_TO_RAD,
    SIMULATION_CONSTANT_COP_COOLING_OFFSET,
    SIMULATION_CONSTANT_COP_HEATING_OFFSET,
)
from ghedesigner.ghe.domains import rectangular_borehole_counts
from ghedesigner.heat_pump_fixed_cop import get_standalone_cop, validate_fixed_cop
from ghedesigner.network import NetworkType, apply_topology_update, validate_network_data
from ghedesigner.utilities import (
    HPmodel,
    constant_cop_temperature,
    get_loads,
    iter_building_load_sources,
    iter_load_csv_sources,
    resolve_load_path,
    validate_nonnegative_loads,
)

LOGGER = logging.getLogger("ghedesigner.gui.validation")
MAX_GUI_SCHEMA_ERRORS = 100
MAX_ONE_OF_SUGGESTIONS = 8
SLOW_VALIDATION_MS = 1_000

# Note: JSON schema does not currently have a good way to handle case-insensitive enums.
#       I think we should enforce case sensitivity. The validation script should clearly alert the user.
#       More details here: https://github.com/json-schema-org/community/discussions/148


def _format_path(path: Sequence[Any]) -> str:
    """Human-readable path like Root → building → building1 → total_load."""
    if not path:
        return "Root"
    return "Root \u2192 " + " \u2192 ".join(map(str, path))


def _format_json_pointer(path: Sequence[Any]) -> str:
    """JSON Pointer-ish (RFC6901-style) path like /building/building1/total_load."""
    if not path:
        return "/"

    # escape ~ and /
    def esc(p: Any) -> str:
        s = str(p)
        return s.replace("~", "~0").replace("/", "~1")

    return "/" + "/".join(esc(p) for p in path)


def _schema_property_names(schema: dict) -> list[str]:
    props = schema.get("properties", {})
    if isinstance(props, dict):
        return sorted(props.keys())
    return []


def _extract_additional_properties_name(message: str) -> str | None:
    # jsonschema messages often look like: "Additional properties are not allowed ('heat_pump_cop' was unexpected)"
    m = re.search(r"\('([^']+)' was unexpected\)", message)
    return m.group(1) if m else None


@dataclass(order=True)
class RankedError:
    # lower is better
    rank: tuple[int, int, int]
    # Do NOT include the ValidationError object in ordering comparisons.
    # When ranks tie, Python would otherwise attempt to compare ValidationError
    # instances and raise: TypeError: '<' not supported between instances of
    # 'ValidationError' and 'ValidationError'.
    error: ValidationError = field(compare=False)


@dataclass(frozen=True)
class InputDiagnostic:
    """A structured input problem suitable for CLI and graphical clients."""

    severity: str
    message: str
    pointer: str
    location: str
    validator: str
    suggestions: tuple[str, ...] = ()
    source: str = "schema"

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "message": self.message,
            "pointer": self.pointer,
            "location": self.location,
            "validator": self.validator,
            "suggestions": list(self.suggestions),
            "source": self.source,
        }


def _rank_error(err: ValidationError) -> RankedError:
    """
    Heuristic ranking:
      - deeper paths first
      - prefer 'additionalProperties'/'required'/'enum'/'type' over composite oneOf noise
      - shorter messages slightly preferred
    """
    validator_weight = {
        "additionalProperties": 0,
        "required": 1,
        "enum": 2,
        "type": 3,
        "const": 4,
        "minimum": 5,
        "maximum": 5,
        "minItems": 6,
        "maxItems": 6,
        "oneOf": 20,
        "anyOf": 21,
        "allOf": 22,
    }
    vw = validator_weight.get(err.validator, 10)
    depth = len(list(err.path))
    msg_len = len(err.message or "")
    # rank tuple: (validator_weight, -depth, msg_len)
    return RankedError(rank=(vw, -depth, msg_len), error=err)


def _best_error(errors: Iterable[ValidationError]) -> ValidationError:
    ranked = sorted(_rank_error(e) for e in errors)
    return ranked[0].error


def _summarize_oneof(err: ValidationError) -> list[str]:
    """
    jsonschema stores per-branch errors in err.context.
    - If context is empty, message is all we have.
    - If multiple branches matched, jsonschema usually says "is valid under each of ..."
      and context may be empty; we can still hint likely ambiguity.
    """
    lines: list[str] = []
    if not err.context:
        # still provide a general hint
        lines.append("This value did not match the required schema shape for this field (oneOf).")
        lines.append(
            "Tip: ensure exactly one of the allowed variants applies; avoid mixing keys from multiple variants."
        )
        return lines

    # A variant whose discriminator, such as a pipe arrangement, does not match is not the one the input meant, so
    # list the others' errors first: they include, for example, a coaxial pipe's diameter bounds.
    mismatched_variants = {sub.relative_schema_path[0] for sub in err.context if sub.validator in ("const", "enum")}
    ordered = sorted(err.context, key=lambda sub: sub.relative_schema_path[0] in mismatched_variants)
    for sub in ordered[:MAX_ONE_OF_SUGGESTIONS]:
        p = _format_path(list(sub.path))
        lines.append(f"Variant {sub.relative_schema_path[0] + 1} failed at {p}: {sub.message}")
    omitted = len(err.context) - MAX_ONE_OF_SUGGESTIONS
    if omitted > 0:
        lines.append(f"{omitted} additional variant errors were omitted.")
    lines.append("Tip: adjust the object so it matches exactly one variant.")
    return lines


# Integer inputs become array sizes and indices, which hold 64-bit integers.
INTEGER_RANGE = range(-(2**63), 2**63)


def _is_integer(_checker: Any, instance: Any) -> bool:
    # Draft 7 counts whole floats such as 2.0 as integers, but sample counts and column numbers must be exact.
    return isinstance(instance, int) and not isinstance(instance, bool) and instance in INTEGER_RANGE


def _is_number(_checker: Any, instance: Any) -> bool:
    # Python reads 1e400 and NaN as nonfinite floats, and integers of any size, none of which the calculations accept.
    if isinstance(instance, bool) or not isinstance(instance, int | float):
        return False
    try:
        return isfinite(instance)
    except OverflowError:
        return False


InputValidator = validators.extend(
    Draft7Validator,
    type_checker=Draft7Validator.TYPE_CHECKER.redefine_many({"integer": _is_integer, "number": _is_number}),
)


def _suggest_fix(err: ValidationError) -> list[str]:
    fix: list[str] = []

    if err.validator == "not" and "description" in err.schema:
        return [err.schema["description"]]

    if err.validator == "required":
        # err.validator_value is typically a list of required keys
        missing = err.message
        fix.append(f"Add the missing required field(s). Details: {missing}")
        return fix

    if err.validator == "additionalProperties":
        bad = _extract_additional_properties_name(err.message)
        allowed = _schema_property_names(err.schema)  # current schema node
        if bad:
            fix.append(f"Remove or rename the unexpected property: '{bad}'.")
        else:
            fix.append("Remove or rename unexpected properties at this location.")
        if allowed:
            fix.append("Allowed properties here are: " + ", ".join(allowed))
        # also detect a common pattern from your schema: branch uses a key not allowed at parent level
        fix.append("If this property is intended, the schema may need to include it in 'properties' at this level.")
        return fix

    if err.validator == "enum":
        allowed = err.validator_value if isinstance(err.validator_value, list) else err.schema.get("enum")
        if allowed:
            fix.append("Use one of the allowed values: " + ", ".join(map(str, allowed)))
            fix.append("Note: enum matching is case-sensitive.")
        return fix

    if err.validator == "type":
        expected = err.validator_value
        fix.append(f"Ensure the value is of type: {expected}")
        if isinstance(err.instance, int | float) and not isinstance(err.instance, bool):
            if expected == "integer" and isinstance(err.instance, float):
                fix.append("Write whole numbers without a decimal point, such as 2 rather than 2.0.")
            elif expected == "integer":
                fix.append("Use a whole number within the range of a 64-bit integer.")
            else:
                fix.append("Use a finite number within the range of a double-precision float.")
        return fix

    if err.validator in ("oneOf", "anyOf"):
        fix.extend(_summarize_oneof(err))
        return fix

    # generic fallback
    if isinstance(err.schema, dict) and "type" in err.schema:
        fix.append(f"Ensure the value is of type: {err.schema['type']}")
    return fix


@cache
def load_input_schema() -> dict[str, Any]:
    """Load the packaged GHEDesigner input schema."""
    schema_path = Path(__file__).parent / "schemas" / "ghedesigner.schema.json"
    return json.loads(schema_path.read_text())


@cache
def _input_validator() -> Draft7Validator:
    return InputValidator(load_input_schema())


def _diagnostic_from_error(error: ValidationError, source: str = "schema") -> InputDiagnostic:
    path = list(error.path)
    return InputDiagnostic(
        severity="error",
        message=error.message,
        pointer=_format_json_pointer(path),
        location=_format_path(path),
        validator=str(error.validator or "semantic"),
        suggestions=tuple(_suggest_fix(error)),
        source=source,
    )


COAXIAL_DIAMETER_KEYS = (
    "inner_pipe_inner_diameter_m",
    "inner_pipe_outer_diameter_m",
    "outer_pipe_inner_diameter_m",
    "outer_pipe_outer_diameter_m",
)


def _validate_heat_pump_curve_limits(data: dict[str, Any]) -> None:
    """Check that each performance curve's temperature limits, including their defaults, are in order."""
    heat_pumps = data.get("heat_pumps", {})
    if not heat_pumps:
        return
    ugt = data["soil"]["undisturbed_ground_temperature_c"]
    for heat_pump_id, heat_pump in heat_pumps.items():
        for mode in ("heating", "cooling"):
            performance = heat_pump[f"{mode}_performance"]
            # These defaults match HPmodel, which every run builds for the maps its buildings use.
            minimum = performance.get("minimum_curve_temperature_c", ugt - SIMULATION_CONSTANT_COP_HEATING_OFFSET)
            maximum = performance.get("maximum_curve_temperature_c", ugt + SIMULATION_CONSTANT_COP_COOLING_OFFSET)
            if minimum <= maximum:
                continue
            defaults = ""
            if not {"minimum_curve_temperature_c", "maximum_curve_temperature_c"} <= performance.keys():
                defaults = (
                    f" An omitted minimum defaults to {SIMULATION_CONSTANT_COP_HEATING_OFFSET:g} °C below the "
                    f"undisturbed ground temperature, and an omitted maximum to "
                    f"{SIMULATION_CONSTANT_COP_COOLING_OFFSET:g} °C above it."
                )
            raise ValueError(
                f"Heat pump '{heat_pump_id}' has a {mode}_performance minimum curve temperature of {minimum:g} °C, "
                f"above its maximum curve temperature of {maximum:g} °C.{defaults}"
            )


def pipe_fit_problem(pipe: dict[str, Any], borehole_diameter: float, outer_diameter: float | None = None) -> str | None:
    """Describe how a pipe fails to fit inside its borehole, or return None if it fits.

    U-tube pipe centers lie at half the outer-wall shank spacing plus a pipe radius from the borehole center, so the
    pipes stay inside the borehole while the shank spacing plus two outer diameters is at most its diameter. The four
    pipes of a double U-tube sit a quarter turn apart, so they overlap below a shank spacing of (sqrt(2) - 1) outer
    diameters. outer_diameter replaces the pipe's own outer diameter, as a parametric study does.
    """
    if pipe["arrangement"] == "coaxial":
        outer = pipe["outer_pipe_outer_diameter_m"]
        if outer > borehole_diameter:
            return (
                f"its outer_pipe_outer_diameter_m of {outer} m exceeds its borehole diameter_m of {borehole_diameter} m"
            )
        return None
    outer = pipe["outer_diameter_m"] if outer_diameter is None else outer_diameter
    spacing = pipe["shank_spacing_m"]
    # Add the radii in the same order used to place the pipe centers and check the outer walls.
    span = (spacing + outer) + outer
    if span > borehole_diameter:
        return (
            f"a shank_spacing_m of {spacing} m and two pipes of outer diameter {outer} m span {span:.4g} m, more than "
            f"its borehole diameter_m of {borehole_diameter} m"
        )
    minimum_spacing = (np.sqrt(2) - 1) * outer
    if pipe["arrangement"].startswith("double_u_tube") and spacing < minimum_spacing:
        return (
            f"its four pipes of outer diameter {outer} m overlap at a shank_spacing_m of {spacing} m, below the "
            f"{minimum_spacing:.4g} m they need"
        )
    return None


def _validate_fixed_borehole_spacing(name: str, field: dict, radius: float) -> None:
    """Match the g-function solver's duplicate check without constructing a rectangular grid."""
    if field["arrangement"] == "rectangle":
        for axis in ("x", "y"):
            spacing = field[f"borehole_spacing_{axis}_m"]
            if field[f"borehole_count_{axis}"] > 1 and spacing < radius:
                raise ValueError(
                    f"GHE '{name}' requires borehole_spacing_{axis}_m of at least the borehole radius "
                    f"({radius:g} m) when that axis has multiple boreholes."
                )
    else:
        coordinates = [(p["x"], p["y"]) for p in field["borehole_coordinates_m"]]
        if len(coordinates) > 1:
            distances, neighbors = KDTree(coordinates).query(coordinates, k=2)
            i = int(distances[:, 1].argmin())
            if distances[i, 1] < radius:
                pair = [coordinates[j] for j in neighbors[i]]
                raise ValueError(
                    f"GHE '{name}' has duplicate boreholes at {pair[0]} and {pair[1]}. "
                    f"The distance between centers must be at least the borehole radius ({radius:g} m)."
                )


def validate_physical_limits(data: dict[str, Any]) -> None:
    """Check the paired limits and pipe diameters whose order the schema cannot compare."""
    _validate_heat_pump_curve_limits(data)
    for name, ghe in data.get("ground_heat_exchangers", {}).items():
        if "fixed_borefield" in ghe:
            _validate_fixed_borehole_spacing(name, ghe["fixed_borefield"], ghe["borehole"]["diameter_m"] / 2)
        pipe = ghe["pipe"]
        if (problem := pipe_fit_problem(pipe, ghe["borehole"]["diameter_m"])) is not None:
            raise ValueError(f"GHE '{name}' pipe does not fit inside its borehole: {problem}.")
        if pipe["arrangement"] == "coaxial":
            diameters = [pipe[key] for key in COAXIAL_DIAMETER_KEYS]
            if any(smaller >= larger for smaller, larger in pairwise(diameters)):
                found = ", ".join(f"{key} {pipe[key]} m" for key in COAXIAL_DIAMETER_KEYS)
                raise ValueError(
                    f"GHE '{name}' requires coaxial pipe diameters that increase from {COAXIAL_DIAMETER_KEYS[0]} to "
                    f"{COAXIAL_DIAMETER_KEYS[-1]} (found {found})."
                )
        elif pipe["inner_diameter_m"] >= pipe["outer_diameter_m"]:
            raise ValueError(
                f"GHE '{name}' requires a pipe inner_diameter_m below its outer_diameter_m (found "
                f"{pipe['inner_diameter_m']} m and {pipe['outer_diameter_m']} m)."
            )
        layout = ghe.get("borefield_layout_constraints", {})
        if (
            layout.get("method") == "rowwise"
            and layout["minimum_rotation_degrees"] >= layout["maximum_rotation_degrees"]
        ):
            raise ValueError(
                f"GHE '{name}' requires a minimum_rotation_degrees below its maximum_rotation_degrees (found "
                f"{layout['minimum_rotation_degrees']} and {layout['maximum_rotation_degrees']} degrees), since the "
                "search tries rotations from the minimum up to, but not including, the maximum."
            )
        if layout.get("method") == "rowwise":
            start = layout["minimum_rotation_degrees"] * DEG_TO_RAD
            stop = layout["maximum_rotation_degrees"] * DEG_TO_RAD
            step = layout["rotation_step_degrees"] * DEG_TO_RAD
            if start + step == start or stop - step == stop:
                raise ValueError(f"GHE '{name}' rotation_step_degrees is too small to advance the row rotation.")
        minimum_spacing = layout.get("minimum_borehole_spacing_m")
        for key in ("maximum_borehole_spacing_m", *MAXIMUM_SPACING_KEYS):
            if minimum_spacing is not None and key in layout and minimum_spacing > layout[key]:
                raise ValueError(
                    f"GHE '{name}' has a minimum_borehole_spacing_m of {minimum_spacing} m, above its {key} of "
                    f"{layout[key]} m."
                )
        method = layout.get("method")
        try:
            if method == "rectangle":
                rectangular_borehole_counts(
                    max(layout["length_m"], layout["width_m"]), minimum_spacing, layout["maximum_borehole_spacing_m"]
                )
            elif method in ("bi_rectangle", "bi_zoned_rectangle"):
                for dimension, maximum in zip(("length_m", "width_m"), MAXIMUM_SPACING_KEYS, strict=True):
                    rectangular_borehole_counts(
                        layout[dimension], minimum_spacing, layout[maximum], 3 if method == "bi_zoned_rectangle" else 2
                    )
        except ValueError as error:
            raise ValueError(f"GHE '{name}': {error}") from error
        given_maximums = [key for key in MAXIMUM_SPACING_KEYS if key in layout]
        # District sizing rejects any maximum spacing, which a later check reports.
        standalone = "network" not in data
        if standalone and layout.get("method") == "bi_rectangle_constrained" and len(given_maximums) == 1:
            (missing,) = set(MAXIMUM_SPACING_KEYS) - set(given_maximums)
            raise ValueError(
                f"GHE '{name}' sets {given_maximums[0]} without {missing}. A bi_rectangle_constrained layout applies "
                "maximum spacings only as a pair, so set both or neither."
            )
        design = ghe.get("design")
        if design is not None:
            # A fixed field may define design alongside fixed_borefield, which a later check reports.
            method = ghe.get("borefield_layout_constraints", {}).get("method")
            if method == "rowwise" and "maximum_borehole_count" in design:
                raise ValueError(
                    f"GHE '{name}' sets design.maximum_borehole_count, but its rowwise layout is sized by borehole "
                    "spacing and cannot apply a count. Remove maximum_borehole_count, or limit the spacing range."
                )
            minimum = design["minimum_active_borehole_length_m"]
            maximum = design["maximum_active_borehole_length_m"]
            if minimum > maximum:
                raise ValueError(
                    f"GHE '{name}' has a minimum_active_borehole_length_m of {minimum} m, above its "
                    f"maximum_active_borehole_length_m of {maximum} m."
                )
            _validate_eft_limit_order(f"GHE '{name}' design", design)
    for name, building in data.get("buildings", {}).items():
        _validate_eft_limit_order(f"Building '{name}'", building)


def _validate_eft_limit_order(label: str, limits: dict[str, Any]) -> None:
    if all(key in limits for key in EFT_LIMIT_KEYS):
        minimum, maximum = (limits[key] for key in EFT_LIMIT_KEYS)
        if minimum >= maximum:
            raise ValueError(
                f"{label} has a minimum_entering_fluid_temperature_c of {minimum} °C, which must be below its "
                f"maximum_entering_fluid_temperature_c of {maximum} °C."
            )


def validate_sizing_load_sources(data: dict[str, Any]) -> None:
    """Check GHE sizing load sources and the heat pump inputs on building loads."""
    buildings = data.get("buildings", {})
    ghes = data["ground_heat_exchangers"]
    if data.get("network") is None:
        if not ghes:
            raise ValueError("A standalone input requires at least one ground heat exchanger.")
        if any(not name.strip() for name in ghes):
            raise ValueError("Ground heat exchanger IDs must contain a non-whitespace character for CSV output.")
        if buildings and (len(ghes) != 1 or len(buildings) != 1):
            raise ValueError("Standalone building loads require exactly one building and one ground heat exchanger.")
    elif not any(station["component_id"] in ghes for station in data["network"]["stations"]):
        # Without a ground heat exchanger, the network's loop temperatures have no reference.
        raise ValueError("A network requires at least one ground heat exchanger station.")
    for name, ghe in ghes.items():
        if "fixed_borefield" in ghe:
            sizing_inputs = [key for key in ("borefield_layout_constraints", "design") if key in ghe]
            if sizing_inputs:
                raise ValueError(
                    f"GHE '{name}' defines fixed_borefield and {' and '.join(sizing_inputs)}. Remove fixed_borefield "
                    "to size the field, or remove the sizing inputs to simulate the fixed field."
                )
            continue
        if data.get("network") is not None:
            if "loads" in ghe:
                raise ValueError(
                    f"Unsized GHE '{name}' defines ground loads, but district sizing uses building loads. Remove loads."
                )
            continue
        if buildings and "loads" in ghe:
            raise ValueError(f"Unsized GHE '{name}' defines ground loads alongside building loads. Choose one source.")
        if not buildings and "loads" not in ghe:
            raise ValueError(f"Unsized GHE '{name}' requires ground loads when no building loads are provided.")
        if len(ghes) == 1 and len(buildings) == 1:
            for building_name, key, source in iter_building_load_sources(buildings):
                get_standalone_cop(building_name, key, source)

    for name, ghe in ghes.items():
        if "heat_transfer_rate_values_w" in ghe.get("loads", {}):
            get_loads(name, "loads", ghe["loads"])
    for building_name, key, source in iter_building_load_sources(buildings):
        if "heat_transfer_rate_values_w" in source:
            get_loads(building_name, key, source)

    if data.get("network") is not None or any("fixed_borefield" not in ghe for ghe in ghes.values()):
        for building_name, key, source in iter_building_load_sources(buildings):
            if "heat_transfer_rate_values_w" in source:
                _validate_mode_loads(building_name, key, source["heat_transfer_rate_values_w"])

    if data.get("network") is not None:
        _validate_district_sizing_limits(data)
        heat_pumps = data.get("heat_pumps", {})
        constant_cop = data.get("simulation_control", {}).get("constant_cop", False)
        hybrid = data.get("simulation_control", {}).get("load_method") == "hybrid"
        if hybrid and not any(station["component_id"] in buildings for station in data["network"]["stations"]):
            raise ValueError(
                "The hybrid load method requires at least one network building, whose loads set its time steps. "
                "Use the hourly load method for a network without buildings."
            )
        for building_name, key, source in iter_building_load_sources(buildings):
            if "heat_pump_id" in source and source["heat_pump_id"] not in heat_pumps:
                raise ValueError(
                    f"Building '{building_name}' references unknown heat_pump_id '{source['heat_pump_id']}' "
                    f"in {key}. Use an ID defined in heat_pumps."
                )
            if "heat_pump_cop" in source:
                validate_fixed_cop(building_name, key, source["heat_pump_cop"])
                # The hybrid method recovers heating loads from ground extraction, which is zero at a COP of 1.
                if hybrid and key != "cooling_load_source" and source["heat_pump_cop"] == 1:
                    raise ValueError(
                        f"Building '{building_name}' requires heat_pump_cop above 1 in {key} with the hybrid load "
                        "method, which recovers heating loads from ground extraction."
                    )
            elif "heat_pump_id" in source:
                _validate_heat_pump_ratios(data, building_name, key, source["heat_pump_id"])
            # District buildings use a fixed COP only under constant_cop; otherwise they need a performance map.
            if "heat_pump_id" in source or (constant_cop and "heat_pump_cop" in source):
                continue
            if constant_cop:
                raise ValueError(f"Building '{building_name}' requires heat_pump_cop or heat_pump_id in {key}.")
            raise ValueError(
                f"Building '{building_name}' requires heat_pump_id in {key} because simulation_control.constant_cop "
                "is false. A fixed heat_pump_cop applies only when constant_cop is true."
            )


def _validate_heat_pump_ratios(data: dict[str, Any], building_name: str, key: str, heat_pump_id: str) -> None:
    """Check the map at every temperature relevant to this building's active operating modes."""
    controls = data["simulation_control"]
    ugt = data["soil"]["undisturbed_ground_temperature_c"]
    hp = HPmodel(heat_pump_id, data["heat_pumps"][heat_pump_id], ugt)
    building = data["buildings"][building_name]
    for mode in ("heating", "cooling"):
        if key not in ("total_load_source", f"{mode}_load_source"):
            continue
        heating = mode == "heating"
        if heating:
            evaluate, low, high = hp.heating_ratio, hp.heating_min_temp, hp.heating_max_temp
            quadratic, linear, offset = hp.a_htg, hp.b_htg, -SIMULATION_CONSTANT_COP_HEATING_OFFSET
        else:
            evaluate, low, high = hp.cooling_ratio, hp.cooling_min_temp, hp.cooling_max_temp
            quadratic, linear, offset = hp.a_clg, hp.b_clg, SIMULATION_CONSTANT_COP_COOLING_OFFSET

        label = f"Building '{building_name}' uses heat pump '{heat_pump_id}', whose {mode} heat transfer ratio"
        temp_key = f"{mode}_cop_evaluation_temperature_c"
        if controls["load_method"] == "hybrid":
            temperature = building.get(temp_key, ugt)
            ratio = evaluate(temperature)
            if not isfinite(ratio) or not (0 < ratio < 1 if heating else ratio > 1):
                raise ValueError(
                    f"{label} is {ratio:.4g} at {temperature} °C. Hybrid load conversion requires a heating ratio "
                    "strictly between 0 and 1 and a cooling ratio above 1."
                )

        if controls["constant_cop"]:
            temperatures = [building.get(temp_key, constant_cop_temperature(ugt, offset))]
        else:
            # The solver clamps temperatures to the fitted interval. A quadratic reaches its extrema at an
            # endpoint or its vertex, so checking these points covers every possible inlet temperature.
            temperatures = [low, high]
            if quadratic != 0:
                vertex = -0.5 * linear / quadratic
                if low < vertex < high:
                    temperatures.append(vertex)
        for temperature in temperatures:
            ratio = evaluate(temperature)
            if not isfinite(ratio) or not (0 <= ratio < 1 if heating else ratio > 1):
                raise ValueError(
                    f"{label} is {ratio:.4g} at {temperature} °C. A finite heating COP of at least 1 requires "
                    "a heating ratio from 0 up to but excluding 1. A positive cooling COP requires a ratio above 1."
                )


def _unsized_network_fields(data: dict[str, Any]) -> list[str]:
    station_ids = [station["component_id"] for station in data["network"]["stations"]]
    ghes = data["ground_heat_exchangers"]
    return [name for name in station_ids if name in ghes and "fixed_borefield" not in ghes[name]]


# The maximum spacings of a bi_rectangle_constrained layout, which standalone sizing applies as a pair.
MAXIMUM_SPACING_KEYS = ("maximum_borehole_spacing_x_m", "maximum_borehole_spacing_y_m")

# The layout methods each district search method can size.
SEARCH_METHOD_LAYOUTS = {
    "global_bupcrs": ("bi_rectangle_constrained",),
    "global_bupcrs_br": ("bi_rectangle_constrained",),
    "global_rowwise": ("rowwise",),
    "nelder_mead": ("near_square", "bi_rectangle_constrained"),
}


def _validate_district_search_layouts(data: dict[str, Any], unsized: list[str]) -> None:
    search_method = data["simulation_control"]["search_method"]
    layouts = SEARCH_METHOD_LAYOUTS.get(search_method)
    if not unsized or layouts is None:
        return
    constraints = {name: data["ground_heat_exchangers"][name]["borefield_layout_constraints"] for name in unsized}
    mismatched = [
        f"{name} uses {layout['method']}" for name, layout in constraints.items() if layout["method"] not in layouts
    ]
    if mismatched:
        raise ValueError(
            f"search_method '{search_method}' can size only {' or '.join(layouts)} layouts, but "
            f"{', '.join(mismatched)}. Choose a matching search_method or layout method."
        )
    # District searches size constrained fields from their minimum spacing alone: global BUPCRS lays one grid over
    # every field, and the other searches need the one-dimensional domain that maximum spacings replace.
    spaced = [name for name, layout in constraints.items() if any(key in layout for key in MAXIMUM_SPACING_KEYS)]
    if spaced:
        raise ValueError(
            f"search_method '{search_method}' spaces bi_rectangle_constrained fields from minimum_borehole_spacing_m "
            f"alone and cannot apply a maximum spacing, but {', '.join(spaced)} set "
            f"{' or '.join(MAXIMUM_SPACING_KEYS)}. Remove the maximum spacings."
        )
    if search_method == "global_rowwise":
        # Row-wise search applies one target spacing to every sized field.
        minimum = max(layout["minimum_borehole_spacing_m"] for layout in constraints.values())
        maximum = min(layout["maximum_borehole_spacing_m"] for layout in constraints.values())
        if minimum > maximum:
            raise ValueError(
                "search_method 'global_rowwise' uses one borehole spacing for every sized field, but their spacing "
                f"ranges do not overlap: the largest minimum is {minimum} m and the smallest maximum is {maximum} m."
            )


def validate_run_configuration(data: dict[str, Any]) -> None:
    """Check that the requested workflow can run the supplied components."""
    if data.get("network") is None:
        if "parametric_study" in data:
            raise ValueError(
                "A parametric study requires a district network. Add a network or remove parametric_study."
            )
        load_method = data.get("simulation_control", {}).get("load_method", "hybrid")
        if load_method != "hybrid" and any(
            "fixed_borefield" not in ghe for ghe in data["ground_heat_exchangers"].values()
        ):
            raise ValueError(
                "Standalone sizing uses the hybrid load method. "
                f"Omit load_method or change '{load_method}' to 'hybrid'."
            )
        return

    # The district system checks these only once it starts, after hybrid runs have processed every load.
    if data.get("source_sink_heat_exchangers") and data["network"]["type"] != NetworkType.ONE_PIPE:
        raise ValueError(
            "Source/sink heat exchangers require a one_pipe network. Set network.type to one_pipe, or remove "
            "source_sink_heat_exchangers."
        )
    if (
        data["simulation_control"].get("horizontal_simulation_considered")
        and data.get("horizontal_piping")
        and not data["soil"].get("ground_temperature_model")
    ):
        raise ValueError(
            "Simulating horizontal piping requires soil.ground_temperature_model. Add it, or set "
            "simulation_control.horizontal_simulation_considered to false."
        )

    unsized = _unsized_network_fields(data)
    if unsized and data["simulation_control"].get("search_method") == "simulation_only":
        raise ValueError(
            f"search_method 'simulation_only' cannot size {', '.join(unsized)}. Choose a sizing search_method "
            "or give each network field a fixed_borefield."
        )
    _validate_district_search_layouts(data, unsized)

    study = data.get("parametric_study")
    if study is not None:
        _validate_parametric_study_ids(data, study)
        _validate_parametric_study_counts(study)
        _validate_parametric_study_values(data, study)


def _validate_parametric_study_ids(data: dict[str, Any], study: dict[str, Any]) -> None:
    station_ids = [station["component_id"] for station in data["network"]["stations"]]
    network_fields = [name for name in station_ids if name in data["ground_heat_exchangers"]]
    unknown = [name for name in study["ground_heat_exchanger_ids_to_modify"] if name not in network_fields]
    if unknown:
        raise ValueError(
            f"parametric_study.ground_heat_exchanger_ids_to_modify lists {', '.join(unknown)}, which "
            f"{'is not a network GHE' if len(unknown) == 1 else 'are not network GHEs'}. "
            f"Network GHEs: {', '.join(network_fields)}."
        )
    if "pipe_inner_outer_diameters_m" in study:
        coaxial = [
            name
            for name in study["ground_heat_exchanger_ids_to_modify"]
            if data["ground_heat_exchangers"][name]["pipe"]["arrangement"] == "coaxial"
        ]
        if coaxial:
            raise ValueError(
                "parametric_study.pipe_inner_outer_diameters_m varies U-tube diameters, but "
                f"{', '.join(coaxial)} {'uses a coaxial pipe' if len(coaxial) == 1 else 'use coaxial pipes'}."
            )
    for index, topology_update in enumerate(study.get("updated_topology", []), start=1):
        try:
            apply_topology_update(copy.deepcopy(data["network"]), topology_update)
        except ValueError as error:
            raise ValueError(f"parametric_study.updated_topology option {index}: {error}") from error


STUDY_VALUE_KEYS = (
    "maximum_entering_fluid_temperature_modifications_c",
    "minimum_entering_fluid_temperature_modifications_c",
    "grout_thermal_conductivities_w_per_m_k",
    "borehole_active_lengths_m",
)


def _study_value_count(entry: dict[str, Any]) -> int:
    """Return how many values a study parameter takes: a list's length, or a range's sample count."""
    return int(entry["values"][2]) if entry["parameter_range"] else len(entry["values"])


def _validate_parametric_study_counts(study: dict[str, Any]) -> None:
    counts = {key: _study_value_count(study[key]) for key in STUDY_VALUE_KEYS if key in study}
    if "pipe_inner_outer_diameters_m" in study:
        inner, outer = (_study_value_count(entry) for entry in study["pipe_inner_outer_diameters_m"])
        if inner != outer:
            raise ValueError(
                "parametric_study.pipe_inner_outer_diameters_m pairs each inner diameter with an outer diameter, but "
                f"it has {inner} inner and {outer} outer diameters."
            )
        counts["pipe_inner_outer_diameters_m"] = inner
    if "updated_topology" in study:
        counts["updated_topology"] = len(study["updated_topology"])
    swept = {key: count for key, count in counts.items() if count != 1}
    if study["study_type"] == "enumerate" and len(set(swept.values())) > 1:
        raise ValueError(
            "An 'enumerate' parametric study steps through its parameters together, so each needs the same number "
            f"of values, or one: {', '.join(f'{key} has {count}' for key, count in swept.items())}."
        )


def _study_samples(entry: dict[str, Any], expand: bool = False) -> list[float]:
    """Return the values of a study parameter that bound its limits.

    A range changes linearly, so its ends bound any linear limit. It is expanded only to pair it with a list.
    """
    values = entry["values"]
    if not entry["parameter_range"]:
        return list(values)
    start, stop, count = values
    if expand:
        return [float(value) for value in np.linspace(start, stop, count)]
    return [start] if count == 1 else [start, stop]


def _paired_study_samples(first: dict[str, Any], second: dict[str, Any]) -> list[tuple[float, float]]:
    """Return the value pairs that bound two study parameters taken together by index."""
    first_count, second_count = _study_value_count(first), _study_value_count(second)
    if first_count == 1 or second_count == 1:
        return list(product(_study_samples(first), _study_samples(second)))
    # The counts are equal. Two ranges change linearly together, so their ends bound every pair.
    if first["parameter_range"] and second["parameter_range"]:
        return list(zip(_study_samples(first), _study_samples(second), strict=True))
    return list(zip(_study_samples(first, expand=True), _study_samples(second, expand=True), strict=True))


def _validate_parametric_study_values(data: dict[str, Any], study: dict[str, Any]) -> None:
    """Check that each study value keeps the input it replaces within that input's limits."""
    ghes = data["ground_heat_exchangers"]
    grout = study.get("grout_thermal_conductivities_w_per_m_k")
    if grout is not None and (lowest := min(_study_samples(grout))) <= 0:
        raise ValueError(
            f"parametric_study.grout_thermal_conductivities_w_per_m_k requires positive values (found {lowest})."
        )
    lengths = study.get("borehole_active_lengths_m")
    if lengths is not None:
        shortest = min(_study_samples(lengths))
        if shortest <= 0:
            raise ValueError(f"parametric_study.borehole_active_lengths_m requires positive values (found {shortest}).")
        for name in study["ground_heat_exchanger_ids_to_modify"]:
            ghe = ghes[name]
            # The study length replaces a sized field's maximum length.
            if "design" in ghe and shortest < (minimum := ghe["design"]["minimum_active_borehole_length_m"]):
                raise ValueError(
                    f"parametric_study.borehole_active_lengths_m includes {shortest} m, which as the maximum active "
                    f"borehole length of GHE '{name}' is below its minimum of {minimum} m."
                )
    pipes = study.get("pipe_inner_outer_diameters_m")
    if pipes is not None:
        for inner, outer in _paired_study_samples(*pipes):
            if not 0 < inner < outer:
                raise ValueError(
                    f"parametric_study.pipe_inner_outer_diameters_m pairs inner diameter {inner} m with outer "
                    f"diameter {outer} m. Each inner diameter must be positive and below its outer diameter."
                )
        # A larger pipe fits less easily, both against the borehole wall and against the other pipes.
        largest = max(_study_samples(pipes[1]))
        for name in study["ground_heat_exchanger_ids_to_modify"]:
            ghe = ghes[name]
            if (problem := pipe_fit_problem(ghe["pipe"], ghe["borehole"]["diameter_m"], largest)) is not None:
                raise ValueError(
                    f"parametric_study.pipe_inner_outer_diameters_m includes an outer diameter of {largest} m, which "
                    f"does not fit inside the borehole of GHE '{name}': {problem}."
                )
    lower_key, upper_key = (f"{limit}_entering_fluid_temperature_modifications_c" for limit in ("minimum", "maximum"))
    if lower_key in study or upper_key in study:
        unchanged = {"values": [0.0], "parameter_range": False}
        lower, upper = study.get(lower_key, unchanged), study.get(upper_key, unchanged)
        changes = (
            list(product(_study_samples(lower), _study_samples(upper)))
            if study["study_type"] == "combination"
            else _paired_study_samples(lower, upper)
        )
        for name, building in data.get("buildings", {}).items():
            if not all(key in building for key in EFT_LIMIT_KEYS):
                continue
            minimum, maximum = (building[key] for key in EFT_LIMIT_KEYS)
            for lower_change, upper_change in changes:
                if minimum + lower_change >= maximum + upper_change:
                    raise ValueError(
                        f"parametric_study changes the entering fluid temperature limits of building '{name}' by "
                        f"{lower_change} °C (minimum) and {upper_change} °C (maximum), which puts its minimum of "
                        f"{minimum} °C at or above its maximum of {maximum} °C."
                    )


EFT_LIMIT_KEYS = ("minimum_entering_fluid_temperature_c", "maximum_entering_fluid_temperature_c")


def _validate_district_sizing_limits(data: dict[str, Any]) -> None:
    """Require a building temperature limit when the district sizes any field."""
    if not _unsized_network_fields(data):
        return
    station_ids = {station["component_id"] for station in data["network"]["stations"]}
    buildings = data.get("buildings", {})
    if not any(key in buildings[name] for name in station_ids & buildings.keys() for key in EFT_LIMIT_KEYS):
        raise ValueError(
            "District sizing requires minimum_entering_fluid_temperature_c or maximum_entering_fluid_temperature_c "
            "on at least one network building. Without a limit, sizing selects the smallest field."
        )


def _validate_mode_loads(name: str, key: str, values: list[float]) -> None:
    if key in ("heating_load_source", "cooling_load_source"):
        validate_nonnegative_loads(values, key.removesuffix("_load_source"), name)


def validate_input_data(instance: dict[str, Any]) -> list[InputDiagnostic]:
    """Validate an in-memory document without opening its referenced load files."""
    started = time.perf_counter()
    errors = list(islice(_input_validator().iter_errors(instance), MAX_GUI_SCHEMA_ERRORS + 1))
    truncated = len(errors) > MAX_GUI_SCHEMA_ERRORS
    errors = errors[:MAX_GUI_SCHEMA_ERRORS]
    if errors:
        diagnostics = [_diagnostic_from_error(item.error) for item in sorted(_rank_error(error) for error in errors)]
        if truncated:
            diagnostics.append(
                InputDiagnostic(
                    severity="error",
                    message=f"Validation stopped after {MAX_GUI_SCHEMA_ERRORS} schema errors.",
                    pointer="/",
                    location="Root",
                    validator="errorLimit",
                    suggestions=("Correct the reported structural errors, then validate again.",),
                )
            )
        LOGGER.debug(
            "schema_validation_complete duration_ms=%.1f diagnostics=%s truncated=%s",
            (time.perf_counter() - started) * 1000,
            len(diagnostics),
            truncated,
        )
        return diagnostics

    try:
        validate_network_data(instance)
        validate_physical_limits(instance)
        validate_sizing_load_sources(instance)
        validate_run_configuration(instance)
    except ValueError as error:
        semantic_error = ValidationError(str(error))
        diagnostics = [_diagnostic_from_error(semantic_error, source="semantic")]
    else:
        diagnostics = []
    duration_ms = (time.perf_counter() - started) * 1000
    log_method = LOGGER.warning if duration_ms >= SLOW_VALIDATION_MS else LOGGER.debug
    log_method(
        "input_validation_complete duration_ms=%.1f diagnostics=%s",
        duration_ms,
        len(diagnostics),
    )
    return diagnostics


def validate_input_file(input_file_path: Path) -> None:
    """
    Validate input file against the schema with clearer, structured error messages.
    """
    try:
        if input_file_path.exists() and not input_file_path.is_file():
            raise ValueError("Expected a regular JSON file.")
        instance = json.loads(input_file_path.read_text(encoding="utf-8-sig"))
    # ValueError also covers integers too long to read, besides malformed JSON and text.
    except (ValueError, OSError) as error:
        message = f"Cannot read JSON input '{input_file_path}': {error}"
        print(message, file=sys.stderr)
        raise ValidationError(message) from error
    schema = load_input_schema()

    validator = InputValidator(schema)
    errors = list(validator.iter_errors(instance))
    if not errors:
        try:
            validate_network_data(instance)
            validate_physical_limits(instance)
            validate_sizing_load_sources(instance)
            validate_run_configuration(instance)
            input_directory = input_file_path.resolve().parent
            for name, key, source in iter_load_csv_sources(instance):
                path = resolve_load_path(source["file_path"], input_directory)
                values = get_loads(name, key, {**source, "file_path": path})
                _validate_mode_loads(name, key, values)
        except ValueError as error:
            errors = [ValidationError(str(error))]
        else:
            return

    err = _best_error(errors)

    # High-signal header
    print("\nValidation Error:", file=sys.stderr)
    path_list = list(err.path)
    print(f"  Location:        {_format_path(path_list)}", file=sys.stderr)
    print(f"  JSON Pointer:    {_format_json_pointer(path_list)}", file=sys.stderr)
    print(f"  Validator:       {err.validator}", file=sys.stderr)
    print(f"  Message:         {err.message}", file=sys.stderr)

    # Context (schema and instance hints)
    if err.validator == "additionalProperties":
        allowed = _schema_property_names(err.schema)
        if allowed:
            print(f"  Allowed keys:    {', '.join(allowed)}", file=sys.stderr)

    # Suggested fix section
    fix_lines = _suggest_fix(err)
    if fix_lines:
        print("\nSuggested Fix:", file=sys.stderr)
        for line in fix_lines:
            print(f"  - {line}", file=sys.stderr)

    # Optional: show a second-best error when the best is oneOf noise
    if err.validator in ("oneOf", "anyOf") and len(errors) > 1:
        alt = _best_error(e for e in errors if e is not err)
        print("\nAdditional Detail:", file=sys.stderr)
        print(f"  Another relevant issue at {_format_path(list(alt.path))}: {alt.message}", file=sys.stderr)

    print("\nFor example inputs, see the demo files.", file=sys.stderr)

    # preserve old behavior
    raise err


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate GHEDesigner input JSON against schema.")
    parser.add_argument("input_json", type=Path, help="Path to input JSON file")
    args = parser.parse_args(argv)

    instance_path = args.input_json.resolve()
    try:
        validate_input_file(instance_path)
    except ValidationError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
