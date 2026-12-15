import json
from ast import literal_eval
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from jsonschema import Draft7Validator

from ghedesigner.district_parametric_study import SystemParametricStudySupervisor, _format_study_input_values
from ghedesigner.district_system import DesignUnmetError
from ghedesigner.enums import ParametricStudyParameters
from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import load_input_file
from ghedesigner.validate import validate_input_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMOS_DIRECTORY = PROJECT_ROOT / "demos"
SCHEMA_FILE = PROJECT_ROOT / "ghedesigner" / "schemas" / "ghedesigner.schema.json"


class TestParametricStudy(GHEBaseTest):
    def setUp(self) -> None:
        super().setUp()
        # Reference Values
        reference_data_file = self.test_data_directory / "parametric_study_reference_values.csv"
        self.reference_values = pd.read_csv(reference_data_file)

        # Load Combinatorial File
        combinatorial_file = DEMOS_DIRECTORY / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Combinatorial.json"

        # Load Enumerated File
        enumerated_file = DEMOS_DIRECTORY / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json"

        # Establish Properties
        self.combinatorial_supervisor = SystemParametricStudySupervisor(combinatorial_file)
        self.enumerated_supervisor = SystemParametricStudySupervisor(enumerated_file)

    def test_iterator_methods(self):
        reference_values = self.reference_values
        self.combinatorial_supervisor.generate_study_iterator()
        self.enumerated_supervisor.generate_study_iterator()

        for i, entry in enumerate(self.combinatorial_supervisor.iterator):
            self.assertEqual(str(entry), reference_values["test_iterator_methods_combinatorial"][i])

        for i, entry in enumerate(self.enumerated_supervisor.iterator):
            self.assertEqual(str(entry), reference_values["test_iterator_methods_enumerated"][i])

    def test_study_methods(self):
        reference_values = self.reference_values
        self.combinatorial_supervisor.generate_study_iterator()
        self.enumerated_supervisor.generate_study_iterator()
        self.combinatorial_supervisor.get_study_results()
        self.enumerated_supervisor.get_study_results()

        for i, entry in enumerate(self.combinatorial_supervisor.study_output_values):
            self.assert_study_output_matches(entry, reference_values["test_study_methods_combinatorial"][i])

        for i, entry in enumerate(self.enumerated_supervisor.study_output_values):
            self.assert_study_output_matches(entry, reference_values["test_study_methods_enumerated"][i])

        self.assertAlmostEqual(
            self.combinatorial_supervisor.minimum_total_drilling,
            float(reference_values["test_minimum_drilling_combinatorial"][0]),
            delta=0.001,
        )
        self.assertAlmostEqual(
            self.enumerated_supervisor.minimum_total_drilling,
            float(reference_values["test_minimum_drilling_enumerated"][0]),
            delta=0.001,
        )

    def assert_study_output_matches(self, actual, expected_text):
        expected = literal_eval(expected_text)

        # Preserve exact sizing checks while allowing the small solver-dependent
        # energy drift observed across the supported Linux/Python matrix.
        self.assertEqual(actual[:-1], expected[:-1])
        self.assertAlmostEqual(float(actual[-1]), float(expected[-1]), delta=0.025)

    def test_study_output_allows_platform_energy_drift(self):
        self.assert_study_output_matches(
            ["142", "88.96", "12633.01", "-0.01", "568.98"],
            "['142', '88.96', '12633.01', '-0.01', '569.0']",
        )


class TestParametricStudyInputs(TestCase):
    @staticmethod
    def input_data(parametric_study=None):
        study = {
            "study_type": "combination",
            "ground_heat_exchanger_ids_to_modify": ["g1"],
            **(parametric_study or {}),
        }
        for key, value in study.items():
            if key in {"study_type", "ground_heat_exchanger_ids_to_modify", "updated_topology"}:
                continue
            entries = value if key == "pipe_inner_outer_diameters_m" else [value]
            for entry in entries:
                if isinstance(entry, dict) and "values" in entry:
                    entry.setdefault("parameter_range", False)
        return {
            "buildings": {
                "A": {
                    "minimum_entering_fluid_temperature_c": 5.0,
                    "maximum_entering_fluid_temperature_c": 30.0,
                }
            },
            "ground_heat_exchangers": {
                "g1": {
                    "grout": {"thermal_conductivity_w_per_m_k": 1.0},
                    "pipe": {"inner_diameter_m": 0.03, "outer_diameter_m": 0.04},
                    "design": {"maximum_active_borehole_length_m": 100.0},
                }
            },
            "network": {
                "type": "one_pipe",
                "stations": [{"component_id": "A"}, {"component_id": "g1"}],
                "segments": [
                    {"id": "segment_1", "from_component_id": "A", "to_component_id": "g1", "length_m": 1.0},
                    {"id": "segment_2", "from_component_id": "g1", "to_component_id": "A", "length_m": 1.0},
                ],
            },
            "parametric_study": study,
        }

    @staticmethod
    def create_supervisor(input_data):
        with (
            patch(
                "ghedesigner.district_parametric_study.load_input_file",
                return_value=deepcopy(input_data),
            ),
            patch("ghedesigner.district_parametric_study.GHEHPSystem"),
        ):
            return SystemParametricStudySupervisor(Path("unused.json"))

    def test_plural_eft_input_keys_are_applied(self):
        input_data = self.input_data(
            {
                "minimum_entering_fluid_temperature_modifications_c": {"values": [-1.0]},
                "maximum_entering_fluid_temperature_modifications_c": {"values": [2.0]},
            }
        )
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[0])

        self.assertEqual(supervisor.system_dict["buildings"]["A"]["minimum_entering_fluid_temperature_c"], 4.0)
        self.assertEqual(supervisor.system_dict["buildings"]["A"]["maximum_entering_fluid_temperature_c"], 32.0)

    @staticmethod
    def study_designs(excesses, stopping_fields=()):
        designs = []
        for td, excess in zip([100, 300, 200], excesses):
            design = Mock()
            design.get_nbh_and_td.return_value = (10, td, td / 10)
            design.calculate_building_excess.return_value = excess
            design.get_total_energy_consumption.return_value = 0.0
            design.fields_stopping_when_design_unmet.return_value = list(stopping_fields)
            designs.append(design)
        return designs

    def test_study_requires_a_completed_finite_design(self):
        supervisor = self.create_supervisor(self.input_data())
        with pytest.raises(DesignUnmetError, match="produced no designs"):
            supervisor.get_study_results()
        supervisor.iterator = [{}]
        designs = self.study_designs([float("nan")])
        with (
            patch("ghedesigner.district_parametric_study.GHEHPSystem", side_effect=designs),
            pytest.raises(DesignUnmetError, match="case 1 produced nonfinite results"),
        ):
            supervisor.get_study_results()
        with pytest.raises(DesignUnmetError, match="no completed design"):
            supervisor.get_best_design(Path())

    def test_study_selects_feasible_design_before_minimizing_drilling(self):
        for excesses, stopping_fields in [([0.001, -1.0, 0.0], ["g1"]), ([2.0, 1.0, 1.0], [])]:
            with self.subTest(excesses=excesses):
                supervisor = self.create_supervisor(self.input_data())
                supervisor.iterator = [{}, {}, {}]
                designs = self.study_designs(excesses, stopping_fields)
                with patch("ghedesigner.district_parametric_study.GHEHPSystem", side_effect=designs):
                    supervisor.get_study_results()
                self.assertEqual(supervisor.minimum_total_drilling, 200)
                self.assertIs(supervisor.minimum_td_system, designs[2])
                self.assertTrue(all(design.apply_continue_if_design_unmet is False for design in designs))

    def test_study_stops_when_no_design_meets_limits_and_a_field_does_not_continue(self):
        supervisor = self.create_supervisor(self.input_data())
        supervisor.iterator = [{}, {}, {}]
        designs = self.study_designs([2.0, 1.0, 1.0], ["g1"])
        with (
            patch("ghedesigner.district_parametric_study.GHEHPSystem", side_effect=designs),
            pytest.raises(DesignUnmetError, match=r"smallest excess is 1 °C\. .* because g1 sets"),
        ):
            supervisor.get_study_results()

    def test_study_offsets_apply_only_to_existing_building_limits(self):
        minimum = "minimum_entering_fluid_temperature_c"
        maximum = "maximum_entering_fluid_temperature_c"
        data = self.input_data(
            {
                "study_type": "enumerate",
                "minimum_entering_fluid_temperature_modifications_c": {"values": [-1.0, 2.0]},
                "maximum_entering_fluid_temperature_modifications_c": {"values": [3.0, -1.0]},
            }
        )
        data["buildings"] = {"A": {minimum: 0.0}, "B": {maximum: 30.0}, "C": {}}
        supervisor = self.create_supervisor(data)
        supervisor.generate_study_iterator()
        for case, expected in zip(supervisor.iterator, [(-1.0, 33.0), (2.0, 29.0)], strict=True):
            supervisor.prepare_design_dict(case)
            assert supervisor.system_dict["buildings"] == {
                "A": {minimum: expected[0]},
                "B": {maximum: expected[1]},
                "C": {},
            }

    def test_omitted_ghe_parameters_preserve_each_ghe(self):
        input_data = self.input_data()
        input_data["ground_heat_exchangers"]["g2"] = {
            "grout": {"thermal_conductivity_w_per_m_k": 2.0},
            "pipe": {"inner_diameter_m": 0.05, "outer_diameter_m": 0.06},
            "design": {"maximum_active_borehole_length_m": 120.0},
        }
        input_data["parametric_study"]["ground_heat_exchanger_ids_to_modify"] = ["g1", "g2"]
        input_data["network"]["stations"].append({"component_id": "g2"})
        input_data["network"]["segments"] = [
            {"id": "segment_1", "from_component_id": "A", "to_component_id": "g1", "length_m": 1.0},
            {"id": "segment_2", "from_component_id": "g1", "to_component_id": "g2", "length_m": 1.0},
            {"id": "segment_3", "from_component_id": "g2", "to_component_id": "A", "length_m": 1.0},
        ]
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[0])

        g2 = supervisor.system_dict["ground_heat_exchangers"]["g2"]
        self.assertEqual(g2["grout"]["thermal_conductivity_w_per_m_k"], 2.0)
        self.assertEqual(g2["pipe"], {"inner_diameter_m": 0.05, "outer_diameter_m": 0.06})
        self.assertEqual(g2["design"]["maximum_active_borehole_length_m"], 120.0)

    def test_ranged_pipe_sizes_generate_paired_values(self):
        input_data = self.input_data(
            {
                "pipe_inner_outer_diameters_m": [
                    {"values": [0.03, 0.05, 3], "parameter_range": True},
                    {"values": [0.04, 0.06, 3], "parameter_range": True},
                ]
            }
        )
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()

        pipe_sizes = [entry[ParametricStudyParameters.PIPE_SIZES] for entry in supervisor.iterator]
        self.assertEqual(pipe_sizes, [(0.03, 0.04), (0.04, 0.05), (0.05, 0.06)])

    def test_mismatched_pipe_size_lists_are_rejected(self):
        input_data = self.input_data(
            {
                "pipe_inner_outer_diameters_m": [
                    {"values": [0.03, 0.04]},
                    {"values": [0.04]},
                ]
            }
        )
        supervisor = self.create_supervisor(input_data)

        with pytest.raises(ValueError, match="must have the same length"):
            supervisor.generate_study_iterator()

    def test_validation_checks_study_value_counts(self):
        def pipes(inner, outer):
            return [{"values": inner, "parameter_range": False}, {"values": outer, "parameter_range": False}]

        enumerated = (
            "grout_thermal_conductivities_w_per_m_k has 3, pipe_inner_outer_diameters_m has 2, updated_topology"
        )
        cases = [
            ("combination", {"pipe_inner_outer_diameters_m": pipes([0.03, 0.04], [0.04, 0.05, 0.06])}, "2 inner and 3"),
            (
                "combination",
                {
                    "pipe_inner_outer_diameters_m": [
                        {"values": [0.03, 0.04, 2], "parameter_range": True},
                        {"values": [0.04, 0.05, 0.06], "parameter_range": False},
                    ]
                },
                "it has 2 inner and 3 outer diameters.",
            ),
            (
                "enumerate",
                {"grout_thermal_conductivities_w_per_m_k": {"values": [1, 2, 3], "parameter_range": False}},
                enumerated,
            ),
            (
                "enumerate",
                {"grout_thermal_conductivities_w_per_m_k": {"values": [1, 3, 3], "parameter_range": True}},
                enumerated,
            ),
            ("enumerate", {"grout_thermal_conductivities_w_per_m_k": {"values": [2], "parameter_range": False}}, None),
            (
                "enumerate",
                {"grout_thermal_conductivities_w_per_m_k": {"values": [1, 2, 1], "parameter_range": True}},
                None,
            ),
            ("enumerate", {}, None),
            (
                "combination",
                {"grout_thermal_conductivities_w_per_m_k": {"values": [1, 2, 3], "parameter_range": False}},
                None,
            ),
        ]
        for study_type, changes, message in cases:
            with self.subTest(study_type=study_type, changes=changes):
                data = load_input_file(DEMOS_DIRECTORY / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json")
                data["parametric_study"].update(study_type=study_type, **changes)

                diagnostics = validate_input_data(data)

                if message is None:
                    self.assertEqual(diagnostics, [])
                else:
                    self.assertEqual(len(diagnostics), 1)
                    self.assertIn(message, diagnostics[0].message)

    def test_validation_checks_study_values_against_input_limits(self):
        def values(items, parameter_range=False):
            return {"values": items, "parameter_range": parameter_range}

        def pipes(inner, outer):
            return [inner, outer]

        lower = "minimum_entering_fluid_temperature_modifications_c"
        upper = "maximum_entering_fluid_temperature_modifications_c"
        # The demo's buildings allow 6 to 33.5 °C, and its fields 60 to 100 m.
        cases = [
            ("combination", {"grout_thermal_conductivities_w_per_m_k": values([0, 2, 3], True)}, "(found 0)."),
            ("combination", {"grout_thermal_conductivities_w_per_m_k": values([1.0, -0.5])}, "(found -0.5)."),
            ("combination", {"borehole_active_lengths_m": values([0, 100, 3], True)}, "positive values (found 0)."),
            (
                "combination",
                {"borehole_active_lengths_m": values([50, 100])},
                "includes 50 m, which as the maximum active borehole length of GHE 'ghe_1' is below its minimum of 60",
            ),
            ("combination", {"borehole_active_lengths_m": values([60, 100])}, None),
            (
                "combination",
                {"pipe_inner_outer_diameters_m": pipes(values([0.04, 0.05]), values([0.03, 0.04]))},
                "pairs inner diameter 0.04 m with outer diameter 0.03 m.",
            ),
            (
                "combination",
                {"pipe_inner_outer_diameters_m": pipes(values([0.03, 0.05, 3], True), values([0.04, 0.045, 3], True))},
                "pairs inner diameter 0.05 m with outer diameter 0.045 m.",
            ),
            (
                "combination",
                {"pipe_inner_outer_diameters_m": pipes(values([0.03, 0.05, 3], True), values([0.04, 0.035, 0.06]))},
                "with outer diameter 0.035 m.",
            ),
            (
                "combination",
                {"pipe_inner_outer_diameters_m": pipes(values([0.03, 0.04, 3], True), values([0.04, 0.05, 3], True))},
                None,
            ),
            (
                "combination",
                {lower: values([0, 30])},
                "by 30 °C (minimum) and 0.0 °C (maximum), which puts its minimum of 6.0 °C at or above its maximum",
            ),
            ("combination", {lower: values([0, 30]), upper: values([0, 30])}, "by 30 °C (minimum) and 0 °C"),
            # An enumerated study raises both limits together.
            ("enumerate", {lower: values([0, 30]), upper: values([0, 30])}, None),
            ("enumerate", {lower: values([0, 30, 2], True), upper: values([0, 30, 2], True)}, None),
            ("enumerate", {lower: values([0, 30, 2], True), upper: values([30, 0, 2], True)}, "by 30 °C (minimum)"),
        ]
        for study_type, changes, message in cases:
            with self.subTest(study_type=study_type, changes=changes):
                data = load_input_file(DEMOS_DIRECTORY / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Enumerated.json")
                data["parametric_study"].update(study_type=study_type, **changes)

                diagnostics = validate_input_data(data)

                if message is None:
                    self.assertEqual(diagnostics, [])
                else:
                    self.assertEqual(len(diagnostics), 1)
                    self.assertIn(message, diagnostics[0].message)

    def test_borehole_height_updates_predesigned_ghe(self):
        input_data = self.input_data({"borehole_active_lengths_m": {"values": [80.0]}})
        ghe_data = input_data["ground_heat_exchangers"]["g1"]
        ghe_data["fixed_borefield"] = {"active_borehole_length_m": 100.0}
        del ghe_data["design"]
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[0])

        self.assertEqual(
            supervisor.system_dict["ground_heat_exchangers"]["g1"]["fixed_borefield"]["active_borehole_length_m"],
            80.0,
        )

    def test_dependent_topology_moves_use_updated_positions(self):
        input_data = self.input_data({"updated_topology": [[["C", "A"], ["D", "C"]]]})
        input_data["buildings"] = {
            name: {
                "minimum_entering_fluid_temperature_c": 5.0,
                "maximum_entering_fluid_temperature_c": 30.0,
            }
            for name in ("A", "B", "C", "D")
        }
        input_data["network"]["stations"] = [{"component_id": name} for name in ("A", "B", "C", "D")]
        input_data["network"]["segments"] = [
            {
                "id": f"segment_{index + 1}",
                "from_component_id": name,
                "to_component_id": list("ABCD")[(index + 1) % 4],
                "length_m": 1.0,
            }
            for index, name in enumerate("ABCD")
        ]
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[0])

        network = supervisor.system_dict["network"]
        self.assertEqual([station["component_id"] for station in network["stations"]], list("ACDB"))
        self.assertEqual(
            [(segment["from_component_id"], segment["to_component_id"]) for segment in network["segments"]],
            [("A", "C"), ("C", "D"), ("D", "B"), ("B", "A")],
        )

    def test_duplicate_topology_moves_are_rejected(self):
        input_data = self.input_data({"updated_topology": [[["A", "g1"], ["A", "g1"]]]})
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()

        with pytest.raises(ValueError, match="only be moved once"):
            supervisor.prepare_design_dict(supervisor.iterator[0])

    def test_coaxial_fields_support_non_pipe_studies(self):
        input_data = self.input_data({"grout_thermal_conductivities_w_per_m_k": {"values": [1.5, 2.5]}})
        input_data["ground_heat_exchangers"]["g1"]["pipe"] = {
            "arrangement": "coaxial",
            "inner_pipe_inner_diameter_m": 0.0442,
            "inner_pipe_outer_diameter_m": 0.05,
            "outer_pipe_inner_diameter_m": 0.0974,
            "outer_pipe_outer_diameter_m": 0.11,
        }
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[1])

        field = supervisor.system_dict["ground_heat_exchangers"]["g1"]
        self.assertEqual(field["grout"]["thermal_conductivity_w_per_m_k"], 2.5)
        self.assertEqual(field["pipe"], input_data["ground_heat_exchangers"]["g1"]["pipe"])
        pipe_sizes = {
            ParametricStudyParameters.PIPE_SIZES: supervisor.iterator[1][ParametricStudyParameters.PIPE_SIZES]
        }
        self.assertEqual(_format_study_input_values(pipe_sizes), ["", ""])

    def test_study_of_a_network_without_buildings(self):
        input_data = self.input_data(
            {
                "grout_thermal_conductivities_w_per_m_k": {"values": [1.5, 2.5]},
                "maximum_entering_fluid_temperature_modifications_c": {"values": [2.0]},
            }
        )
        del input_data["buildings"]
        supervisor = self.create_supervisor(input_data)
        supervisor.generate_study_iterator()
        supervisor.prepare_design_dict(supervisor.iterator[1])

        self.assertEqual(supervisor.building_keys, [])
        field = supervisor.system_dict["ground_heat_exchangers"]["g1"]
        self.assertEqual(field["grout"]["thermal_conductivity_w_per_m_k"], 2.5)

    def test_baseline_topology_is_recorded_as_an_empty_list(self):
        topology = ParametricStudyParameters.UPDATED_TOPOLOGY
        for study in ({}, {"updated_topology": [[], [["A", "g1"]]]}):
            with self.subTest(study=study):
                supervisor = self.create_supervisor(self.input_data(study))
                supervisor.generate_study_iterator()

                cells = [_format_study_input_values({topology: row[topology]}) for row in supervisor.iterator]
                self.assertEqual(cells[0], ["[]"])

    def test_schema_rejects_non_array_pipe_sizes(self):
        schema = json.loads(SCHEMA_FILE.read_text())
        input_data = json.loads(
            (DEMOS_DIRECTORY / "Network_Sizing_Study_3GHE_6HP_BUPCRS_Combinatorial.json").read_text()
        )
        input_data["parametric_study"]["pipe_inner_outer_diameters_m"] = "bad"

        self.assertFalse(Draft7Validator(schema).is_valid(input_data))
