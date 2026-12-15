#!/usr/bin/env python
import re
import sys
from pathlib import Path
from typing import Any

import click
from jsonschema.exceptions import ValidationError

from ghedesigner.constants import INPUT_VERSION, MONTHS_IN_YEAR, VERSION
from ghedesigner.district_parametric_study import SystemParametricStudySupervisor
from ghedesigner.district_system import DesignUnmetError, GHEHPSystem
from ghedesigner.enums import TimestepType
from ghedesigner.ghe.manager import GroundHeatExchanger
from ghedesigner.heat_pump_fixed_cop import HeatPumpFixedCOP
from ghedesigner.output.json_serializer import JsonSerializer
from ghedesigner.output.manager import OutputManager
from ghedesigner.utilities import (
    LoadCsvError,
    load_input_file,
    write_idf,
)
from ghedesigner.validate import validate_input_file


def run(input_file_path: Path, output_directory: Path) -> int:
    """
    Worker function to run simulation.

    :param input_file_path: path to input file. Input file must exist.
    :param output_directory: path to write output files. Output directory must be a valid path.
    """

    # validate inputs against the schema before doing anything
    try:
        validate_input_file(input_file_path)
    except ValidationError:
        return 1

    try:
        return _run_validated_input(input_file_path, output_directory)
    except (LoadCsvError, DesignUnmetError) as error:
        print(error, file=sys.stderr)
        return 1


def _run_validated_input(input_file_path: Path, output_directory: Path) -> int:
    # read all inputs into a dict
    full_inputs = load_input_file(input_file_path)

    input_file_version: int = full_inputs["schema_version"]
    if input_file_version != INPUT_VERSION:
        print(f"Bad input file version; supported version is: {INPUT_VERSION}")
        return 1

    ghe_names, building_names = _run_components(full_inputs)
    if "network" not in full_inputs:
        for ghe_name, ghe_output_directory in _field_output_directories(ghe_names, output_directory).items():
            ghe_dict = full_inputs["ground_heat_exchangers"][ghe_name]

            ghe = GroundHeatExchanger.init_from_dictionary(
                ghe_dict,
                full_inputs["fluid"],
                soil_inputs=full_inputs["soil"],
            )
            if "fixed_borefield" in ghe_dict:
                ghe.ghe_setup(ghe_dict)
                field = ghe.initialize_pre_designed_ghe()
                fluid_g, wall_g = field.grab_g_function(field.b_spacing / field.bhe.borehole.H)
                OutputManager.just_write_g_function(
                    ghe_output_directory,
                    fluid_g.x,
                    fluid_g.y,
                    wall_g.y,
                    ghe_name,
                    idf_system=JsonSerializer.system_properties(field, equivalent=True),
                )
                continue

            ghe_dict["name"] = ghe_name
            ghe_loads = None
            if building_names:
                building_name = building_names[0]
                heat_pump = HeatPumpFixedCOP(building_name, full_inputs["buildings"][building_name])
                ghe_loads = heat_pump.get_ground_loads()
            end_month = full_inputs["simulation_control"]["sizing_years"] * MONTHS_IN_YEAR
            search, search_time, _ = ghe.design_and_size_ghe(end_month, loads_override=ghe_loads, ghe_dict=ghe_dict)
            results = OutputManager(
                "GHEDesigner Run from CLI", "Notes", "Author", "Iteration Name", object_name=ghe_name
            )
            results.set_design_data(search, search_time, load_method=TimestepType.HYBRID)
            results.write_all_output_files(output_directory=ghe_output_directory)
    elif "parametric_study" in full_inputs:
        studier = SystemParametricStudySupervisor(input_file_path)
        studier.generate_study_iterator()
        studier.get_study_results()
        studier.get_best_design(output_directory)
        studier.output_study_results(output_directory / f"{input_file_path.stem}.csv")
    else:
        system = GHEHPSystem(input_file_path)
        system.size_and_simulate()
        if len(system.nbh_selections) != 0:
            system.create_output(
                output_directory / f"{input_file_path.stem}.csv",
                output_path_2=output_directory / "Search_Summary.csv",
                output_path_coordinates=output_directory / "coordinates.json",
            )
        else:
            system.create_output(output_directory / f"{input_file_path.stem}.csv")
    return 0


def _run_components(full_inputs: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return the names of the GHEs and buildings a run uses."""
    ghes = full_inputs["ground_heat_exchangers"]
    buildings = full_inputs.get("buildings", {})
    network_data = full_inputs.get("network")
    if network_data is None:
        return list(ghes), list(buildings)
    station_ids = [station["component_id"] for station in network_data["stations"]]
    return [name for name in station_ids if name in ghes], [name for name in station_ids if name in buildings]


def _field_output_directories(ghe_names: list[str], output_directory: Path) -> dict[str, Path]:
    """Return the directory of each standalone GHE's results."""
    if len(ghe_names) == 1:
        return {ghe_names[0]: output_directory}
    # The index distinguishes names that map to the same directory on a case-insensitive filesystem.
    labels = [re.sub(r"[^\w-]+", "_", ghe_name[:48]) for ghe_name in ghe_names]
    return {
        ghe_name: output_directory / f"{index}-{label}"
        for index, (ghe_name, label) in enumerate(zip(ghe_names, labels, strict=True), start=1)
    }


@click.command(name="GHEDesignerCommandLine")
@click.argument("input-path", type=click.Path(exists=True), required=True)
@click.argument("output-directory", type=click.Path(path_type=Path), required=False)
@click.version_option(VERSION)
@click.option("--validate-only", default=False, is_flag=True, show_default=False, help="Validate input file and exit.")
@click.option("-c", "--convert", help="Convert output to specified format. Options supported: 'IDF'.")
def run_manager_from_cli(input_path, output_directory, validate_only, convert):
    # Note that since this is wrapped in click, it should use the exit(code) instead of return.
    # Click will absorb the return code and not return it.
    # If we use exit(code), it will return the code properly.
    input_path = Path(input_path).resolve()

    if validate_only:
        try:
            validate_input_file(input_path)
            print("Valid input file.")
            sys.exit(0)
        except ValidationError:
            sys.exit(1)

    if convert:
        if convert == "IDF":
            try:
                write_idf(input_path)
                print("Output converted to IDF objects.")
                sys.exit(0)
            except Exception as e:  # noqa: BLE001
                print(f"Conversion to IDF error: {e}")
                sys.exit(1)

        else:
            print(f"Unsupported conversion format type: {convert}", file=sys.stderr)
            sys.exit(1)

    if output_directory is None:
        print("Output directory path must be passed as an argument, aborting", file=sys.stderr)
        sys.exit(1)

    output_path = output_directory.resolve()

    try:
        return_code = run(input_path, output_path)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    sys.exit(return_code)


if __name__ == "__main__":
    exit_code = run_manager_from_cli()
    sys.exit(exit_code)
