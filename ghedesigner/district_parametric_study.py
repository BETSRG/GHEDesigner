import csv
import json
from copy import deepcopy
from itertools import chain, product
from pathlib import Path
from typing import Any

import numpy as np

from ghedesigner.district_system import DesignUnmetError, GHEHPSystem, design_unmet_fields_message
from ghedesigner.enums import ParametricStudyParameters
from ghedesigner.network import apply_topology_update
from ghedesigner.output import columns as csv_columns
from ghedesigner.utilities import load_input_file

NUMBER_OF_LENGTHS_ALLOWED_IN_ENUMERATED_STUDY = 2
STUDY_OUTPUT_HEADER = [
    csv_columns.output_column(csv_columns.SYSTEM, "Borehole Count", "-"),
    csv_columns.output_column(csv_columns.SYSTEM, "Design Borehole Height", "m"),
    csv_columns.output_column(csv_columns.SYSTEM, "Total Drilling Length", "m"),
    csv_columns.output_column(csv_columns.SYSTEM, "Excess Temperature", "C"),
    csv_columns.output_column(csv_columns.SYSTEM, "Total Energy Consumption", "MWh"),
]

STUDY_INPUT_HEADERS = {
    ParametricStudyParameters.MAX_EFT_MODIFICATION: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Maximum EFT Modification", "C")
    ],
    ParametricStudyParameters.MIN_EFT_MODIFICATION: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Minimum EFT Modification", "C")
    ],
    ParametricStudyParameters.GROUT_CONDUCTIVITIES: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Grout Conductivity", "W/m-K")
    ],
    ParametricStudyParameters.PIPE_SIZES: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Pipe Inner Diameter", "m"),
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Pipe Outer Diameter", "m"),
    ],
    ParametricStudyParameters.BOREHOLE_HEIGHTS: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Borehole Height", "m")
    ],
    ParametricStudyParameters.UPDATED_TOPOLOGY: [
        csv_columns.output_column(csv_columns.PARAMETRIC_STUDY, "Updated Topology", "-")
    ],
}

PARAMETER_INPUT_KEYS = {
    ParametricStudyParameters.MAX_EFT_MODIFICATION: "maximum_entering_fluid_temperature_modifications_c",
    ParametricStudyParameters.MIN_EFT_MODIFICATION: "minimum_entering_fluid_temperature_modifications_c",
    ParametricStudyParameters.GROUT_CONDUCTIVITIES: "grout_thermal_conductivities_w_per_m_k",
    ParametricStudyParameters.PIPE_SIZES: "pipe_inner_outer_diameters_m",
    ParametricStudyParameters.BOREHOLE_HEIGHTS: "borehole_active_lengths_m",
}


def _format_study_input_values(parameters: dict[ParametricStudyParameters, Any]) -> list[str]:
    values: list[str] = []
    for parameter, value in parameters.items():
        if parameter == ParametricStudyParameters.UPDATED_TOPOLOGY:
            values.append(json.dumps(value, separators=(",", ":")))
        elif parameter == ParametricStudyParameters.PIPE_SIZES:
            values.extend("" if diameter is None else str(diameter) for diameter in value)
        else:
            values.append(str(value))
    return values


def best_design_output_paths(output_directory: Path, *, sized: bool) -> list[Path]:
    paths = [output_directory / "minimum_system_simulation.csv"]
    if sized:
        paths.extend(
            [output_directory / "minimum_system_search.csv", output_directory / "minimum_system_coordinates.json"]
        )
    return paths


class SystemParametricStudySupervisor:
    def __init__(self, f_path_json: Path):
        # Get full input file
        json_data = load_input_file(f_path_json)
        self.initial_dict = json_data

        # Get original system data; a network of fixed fields may have no buildings.
        buildings = json_data.get("buildings", {})
        building_keys = list(buildings)
        parametric_dict = self.initial_dict.pop("parametric_study")
        self.system_dict = deepcopy(json_data)
        ghe_keys = parametric_dict["ground_heat_exchanger_ids_to_modify"]
        # Coaxial pipes have no U-tube diameters; their study rows leave the pipe-size cells blank.
        original_pipe = json_data["ground_heat_exchangers"][ghe_keys[0]]["pipe"]
        original_pipe_inner_diameter = original_pipe.get("inner_diameter_m")
        original_pipe_outer_diameter = original_pipe.get("outer_diameter_m")
        original_grout_conductivity = json_data["ground_heat_exchangers"][ghe_keys[0]]["grout"][
            "thermal_conductivity_w_per_m_k"
        ]
        self.original_min_efts = [
            buildings[building_key].get("minimum_entering_fluid_temperature_c") for building_key in building_keys
        ]
        self.original_max_efts = [
            buildings[building_key].get("maximum_entering_fluid_temperature_c") for building_key in building_keys
        ]
        original_borehole_height = (
            json_data["ground_heat_exchangers"][ghe_keys[0]]["fixed_borefield"]["active_borehole_length_m"]
            if "fixed_borefield" in json_data["ground_heat_exchangers"][ghe_keys[0]]
            else json_data["ground_heat_exchangers"][ghe_keys[0]]["design"]["maximum_active_borehole_length_m"]
        )
        self.ghe_keys = ghe_keys
        self.building_keys = building_keys

        # Get parametric study data
        self.study_type = parametric_dict["study_type"]
        self.parameter_ranges: dict[ParametricStudyParameters, Any] = {}
        self.parameters_to_modify: set[ParametricStudyParameters] = set()
        for parameter_key in ParametricStudyParameters:
            input_key = PARAMETER_INPUT_KEYS.get(parameter_key, parameter_key.value)
            if parameter_key == ParametricStudyParameters.UPDATED_TOPOLOGY:
                self.parameter_ranges[parameter_key] = parametric_dict.get(input_key, [[]])
                if input_key in parametric_dict:
                    self.parameters_to_modify.add(parameter_key)
            elif input_key in parametric_dict:
                self.parameters_to_modify.add(parameter_key)
                if parameter_key == ParametricStudyParameters.PIPE_SIZES:
                    self.parameter_ranges[parameter_key] = {
                        "inner_diameter": {
                            "values": parametric_dict[input_key][0]["values"],
                            "parameter_range": parametric_dict[input_key][0]["parameter_range"],
                        },
                        "outer_diameter": {
                            "values": parametric_dict[input_key][1]["values"],
                            "parameter_range": parametric_dict[input_key][1]["parameter_range"],
                        },
                    }
                else:
                    self.parameter_ranges[parameter_key] = {
                        "values": parametric_dict[input_key]["values"],
                        "parameter_range": parametric_dict[input_key]["parameter_range"],
                    }
            else:
                self.parameter_ranges[parameter_key] = {"parameter_range": False}
                if parameter_key in (
                    ParametricStudyParameters.MAX_EFT_MODIFICATION,
                    ParametricStudyParameters.MIN_EFT_MODIFICATION,
                ):
                    self.parameter_ranges[parameter_key]["values"] = [0.0]
                elif parameter_key == ParametricStudyParameters.GROUT_CONDUCTIVITIES:
                    self.parameter_ranges[parameter_key]["values"] = [original_grout_conductivity]
                elif parameter_key == ParametricStudyParameters.PIPE_SIZES:
                    self.parameter_ranges[parameter_key]["inner_diameter"] = {
                        "values": [original_pipe_inner_diameter],
                        "parameter_range": False,
                    }
                    self.parameter_ranges[parameter_key]["outer_diameter"] = {
                        "values": [original_pipe_outer_diameter],
                        "parameter_range": False,
                    }
                elif parameter_key == ParametricStudyParameters.BOREHOLE_HEIGHTS:
                    self.parameter_ranges[parameter_key]["values"] = [original_borehole_height]

        # Finish initialization
        self.iterator: list[dict[ParametricStudyParameters, Any]] = []
        self.system = GHEHPSystem(Path(""), initialization_dict=self.system_dict)
        self.study_input_values: list[list[str]] = []
        self.study_output_values: list[list[str]] = []
        self.minimum_total_drilling = float("inf")
        self.minimum_td_system: GHEHPSystem | None = None

    def generate_study_iterator(self):
        parameter_arrays = {}
        for parameter, p_entry in self.parameter_ranges.items():
            if parameter == ParametricStudyParameters.UPDATED_TOPOLOGY:
                parameter_arrays[parameter] = p_entry
            elif parameter == ParametricStudyParameters.PIPE_SIZES:
                p_range = p_entry["inner_diameter"]["values"]
                is_range = p_entry["inner_diameter"]["parameter_range"]
                inner_diameter_list = np.linspace(*p_range) if is_range else p_range

                p_range = p_entry["outer_diameter"]["values"]
                is_range = p_entry["outer_diameter"]["parameter_range"]
                outer_diameter_list = np.linspace(*p_range) if is_range else p_range

                if len(inner_diameter_list) != len(outer_diameter_list):
                    raise ValueError("Pipe inner- and outer-diameter study lists must have the same length.")
                parameter_arrays[parameter] = list(zip(inner_diameter_list, outer_diameter_list))
            else:
                p_range = p_entry["values"]
                is_range = p_entry["parameter_range"]
                parameter_arrays[parameter] = np.linspace(*p_range) if is_range else p_range

        if self.study_type == "combination":
            parameter_keys = parameter_arrays.keys()
            parameter_values = parameter_arrays.values()
            self.iterator = [dict(zip(parameter_keys, combination)) for combination in product(*parameter_values)]
        elif self.study_type == "enumerate":
            parametric_study_lengths = {}
            unique_parametric_study_lengths = set()
            max_length = 0
            for parameter, p_array in parameter_arrays.items():
                p_length = len(list(p_array))
                parametric_study_lengths[parameter] = p_length
                unique_parametric_study_lengths.add(p_length)
                max_length = max_length if p_length < max_length else p_length
            if len(unique_parametric_study_lengths) > NUMBER_OF_LENGTHS_ALLOWED_IN_ENUMERATED_STUDY or (
                len(unique_parametric_study_lengths) == NUMBER_OF_LENGTHS_ALLOWED_IN_ENUMERATED_STUDY
                and 1 not in unique_parametric_study_lengths
            ):
                raise ValueError(
                    "With the 'enumerate' parametric study type,"
                    " all parameter ranges must have the same number of entries (or only one entry)."
                )
            self.iterator = []
            for i in range(max_length):
                self.iterator.append(
                    {
                        parameter: parameter_arrays[parameter][i % parametric_study_lengths[parameter]]
                        for parameter in parameter_arrays
                    }
                )
        else:
            raise ValueError(f"Unrecognized study type: {self.study_type}")

    def design_single_system(self):
        self.system = GHEHPSystem(Path(""), initialization_dict=self.system_dict)
        # The study applies continue_if_design_unmet once it has compared every design.
        self.system.apply_continue_if_design_unmet = False
        self.system.size_and_simulate()

    def get_study_results(self, rounding_decimals=2):
        self.study_input_values.clear()
        self.study_output_values.clear()
        self.minimum_total_drilling = float("inf")
        self.minimum_td_system = None
        best_rank = (float("inf"), float("inf"))
        min_td_system = None
        for parameters in self.iterator:
            self.prepare_design_dict(parameters)
            self.design_single_system()
            nbh, td, height = self.system.get_nbh_and_td()
            excess = self.system.calculate_building_excess()
            energy = self.system.get_total_energy_consumption() * 1e-6
            if not all(np.isfinite(value) for value in (nbh, td, height, excess, energy)):
                raise DesignUnmetError(
                    f"Parametric study case {len(self.study_output_values) + 1} produced nonfinite results."
                )
            output_vals = [
                str(nbh),
                str(round(height, rounding_decimals)),
                str(round(td, rounding_decimals)),
                str(round(excess, rounding_decimals)),
                str(round(energy, rounding_decimals)),
            ]
            self.study_input_values.append(_format_study_input_values(parameters))
            self.study_output_values.append(output_vals)
            rank = (max(0.0, excess), td)
            if rank < best_rank:
                best_rank = rank
                min_td_system = self.system
        if min_td_system is None:
            raise DesignUnmetError("The parametric study produced no designs.")
        if best_rank[0] > 0:
            stopping_fields = min_td_system.fields_stopping_when_design_unmet()
            if stopping_fields:
                raise DesignUnmetError(
                    "No parametric study design meets the building temperature limits; the smallest excess is "
                    f"{best_rank[0]:.3g} °C. "
                    + design_unmet_fields_message(stopping_fields, "the design with the smallest excess")
                )
        self.minimum_total_drilling = best_rank[1]
        self.minimum_td_system = min_td_system

    def prepare_design_dict(self, design_parameters):
        design_dict = deepcopy(self.initial_dict)
        for parameter in design_parameters:
            if parameter not in self.parameters_to_modify:
                continue
            match parameter:
                case ParametricStudyParameters.MIN_EFT_MODIFICATION | ParametricStudyParameters.MAX_EFT_MODIFICATION:
                    limit = (
                        "minimum_entering_fluid_temperature_c"
                        if parameter == ParametricStudyParameters.MIN_EFT_MODIFICATION
                        else "maximum_entering_fluid_temperature_c"
                    )
                    for building_key in self.building_keys:
                        building = design_dict["buildings"][building_key]
                        if limit in building:
                            building[limit] += design_parameters[parameter]
                case ParametricStudyParameters.GROUT_CONDUCTIVITIES:
                    for ghe_key in self.ghe_keys:
                        design_dict["ground_heat_exchangers"][ghe_key]["grout"]["thermal_conductivity_w_per_m_k"] = (
                            design_parameters[ParametricStudyParameters.GROUT_CONDUCTIVITIES]
                        )
                case ParametricStudyParameters.PIPE_SIZES:
                    for ghe_key in self.ghe_keys:
                        design_dict["ground_heat_exchangers"][ghe_key]["pipe"]["inner_diameter_m"] = design_parameters[
                            ParametricStudyParameters.PIPE_SIZES
                        ][0]
                        design_dict["ground_heat_exchangers"][ghe_key]["pipe"]["outer_diameter_m"] = design_parameters[
                            ParametricStudyParameters.PIPE_SIZES
                        ][1]
                case ParametricStudyParameters.BOREHOLE_HEIGHTS:
                    for ghe_key in self.ghe_keys:
                        ghe_data = design_dict["ground_heat_exchangers"][ghe_key]
                        new_height = design_parameters[ParametricStudyParameters.BOREHOLE_HEIGHTS]
                        if "fixed_borefield" in ghe_data:
                            ghe_data["fixed_borefield"]["active_borehole_length_m"] = new_height
                        else:
                            ghe_data["design"]["maximum_active_borehole_length_m"] = new_height
                case ParametricStudyParameters.UPDATED_TOPOLOGY:
                    topology_updates = design_parameters[ParametricStudyParameters.UPDATED_TOPOLOGY]
                    if len(topology_updates) == 0:
                        continue
                    apply_topology_update(design_dict["network"], topology_updates)
                case _:
                    raise ValueError("Invalid keyword given to 'prepare_design_dict'.")
        self.system_dict = design_dict

    def get_best_design(self, output_directory: Path):
        system = self.minimum_td_system
        if system is None:
            raise DesignUnmetError("The parametric study has no completed design to export.")
        system.create_output(*best_design_output_paths(output_directory, sized=bool(system.nbh_selections)))

    def output_study_results(self, output_path: Path):
        input_parameter_header = list(
            chain.from_iterable(STUDY_INPUT_HEADERS[parameter] for parameter in self.parameter_ranges)
        )
        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True)
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            csv_writer = csv.writer(output_file)
            csv_writer.writerow(chain(input_parameter_header, STUDY_OUTPUT_HEADER))
            csv_writer.writerows([row[0] + row[1] for row in zip(self.study_input_values, self.study_output_values)])
