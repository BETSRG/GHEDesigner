import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from jsonschema.exceptions import ValidationError
from pandas.testing import assert_frame_equal

from ghedesigner.constants import HOURS_IN_YEAR, SIMULATION_OPERATING_TEMPERATURE_DIFFERENCE, TWO_PI
from ghedesigner.district_system import (
    GHX,
    CoupledHorizontalPipe,
    DesignUnmetError,
    DynamicAggregator,
    GHEHPSystem,
    IsolatedHorizontalPipe,
    SourceSinkHeatExchanger,
    timestep_params_generator,
)
from ghedesigner.enums import BHType, CentralLoopType, DesignGeomType, SimCompType
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver, STSResponse
from ghedesigner.ghe.ground_loads import HybridLoad
from ghedesigner.ghe.horizontal_pipe_heat_exchange import calc_pipe_wall_resistance
from ghedesigner.ghe.hp_hybrid_loads_processor import ProcessLoads, Zone, enforce_minimum_timestep
from ghedesigner.ghe.manager import GroundHeatExchanger
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Soil
from ghedesigner.network import BranchType, NetworkType
from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import load_input_file
from ghedesigner.validate import validate_input_data, validate_input_file


class TestDistrictSys(GHEBaseTest):
    def test_source_sink_hx_uses_previous_timestep_inlet_temperature(self):
        heat_exchanger = SourceSinkHeatExchanger(
            "sink_hx",
            {
                "effectiveness_fraction": 0.8,
                "source_temperature_c": 15.0,
                "source_mass_flow_rate_kg_per_s": 1.0,
                "cut_in_temperature_c": 25.0,
                "cut_out_temperature_c": 20.0,
            },
            tg=20.0,
            num_timesteps=2,
        )
        heat_exchanger.cp = 4180.0
        heat_exchanger.matrix_size = 2
        heat_exchanger.row_index = 0
        heat_exchanger.downstream_index = 1

        heat_exchanger.generate_matrix(0.0, 1.0, 0.0, 0.0, 0.0, 1, CentralLoopType.ONEPIPE, "hourly")
        assert not heat_exchanger.operating[0]

        # The first solve raises the inlet above the sink's cut-in temperature.
        heat_exchanger.update_post_solve(np.array([30.0, 30.0]), 1)
        heat_exchanger.generate_matrix(0.0, 1.0, 0.0, 0.0, 0.0, 2, CentralLoopType.ONEPIPE, "hourly")

        # Regression test for https://github.com/BETSRG/GHEDesigner/issues/174.
        assert heat_exchanger.control_t_in[1] == pytest.approx(30.0)
        assert heat_exchanger.operating[1]

    @staticmethod
    def make_history_test_ghx(*, constant_time_step: bool) -> GHX:
        ghx = object.__new__(GHX)
        fixture = cast(Any, ghx)
        fixture.load_method = "hourly"
        fixture.dq = np.zeros(3, dtype=float)
        fixture.q_ghe = np.array([1.0, 0.0, 0.0])
        fixture.two_pi_k_recip = 1.0
        fixture.constant_time_step = constant_time_step
        fixture.total_values_ghe = np.zeros(4, dtype=float)
        fixture.history_terms = np.zeros(5, dtype=float)
        fixture.ghe_manager = SimpleNamespace(soil=SimpleNamespace(ugt=0.0))
        fixture.ts = 3600.0
        fixture.g = np.exp
        return ghx

    def test_constant_timestep_ghe_history_uses_full_elapsed_time(self):
        ghx = self.make_history_test_ghx(constant_time_step=True)
        ghx.gfunction_evals = np.array([3.0, 2.0, 1.0])
        ghx.step_gfunction_evals = np.ones(3, dtype=float)

        history_term = ghx.calc_history_term(2)

        assert history_term == pytest.approx(-1.0)

    def test_variable_timestep_ghe_history_uses_current_interval(self):
        ghx = self.make_history_test_ghx(constant_time_step=False)
        ghx.time_array = np.array([0.0, 1.0, 3.0, 6.0])
        ghx.gfunction_evals = np.array([6.0, 5.0, 3.0])
        ghx.step_gfunction_evals = np.array([1.0, 2.0, 3.0])

        history_term = ghx.calc_history_term(2)

        assert history_term == pytest.approx(-1.0)

    def test_loadagg_ghe_history_uses_elapsed_response_age(self):
        ghx = self.make_history_test_ghx(constant_time_step=True)
        ghx.load_method = "load_aggregation_hourly"
        ghx.time_array = np.array([0.0, 1.0, 2.0, 3.0])
        ghx.aggregator = DynamicAggregator(3.0 * 3600.0)
        ghx.g_agg = ghx.g(np.log(ghx.aggregator.response_ages / ghx.ts))
        ghx.step_gfunction_evals = np.ones(3, dtype=float)

        history_term = ghx.calc_history_term(2)

        assert ghx.aggregator.response_ages[0] == pytest.approx(2.0 * 3600.0)
        assert history_term == pytest.approx(-1.0)

    def test_district_layout_ignores_later_edits_to_caller_coordinates(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        ghx = system.ground_heat_exchangers[0]
        layout = [[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]]
        coordinates = copy.deepcopy(layout)
        ghx.update_ghe_design_coordinate(coordinates)
        ghx.update_ghe_parameters()
        system.append_new_coordinates("first")
        height = ghx.ghe_manager.pre_designed_height
        g_before = ghx.g(1.0)

        for point in coordinates:
            point[0] *= 2
            point[1] *= 2

        assert ghx.borefield_coordinates == ghx.ghe_manager.pre_designed_locations == layout
        # A same-height update reuses the field, and a new height rebuilds it from the stored layout.
        ghx.update_ghe_design_height(height)
        ghx.update_ghe_parameters()
        assert ghx.g(1.0) == g_before
        ghx.update_ghe_design_height(height - 1.0)
        ghx.update_ghe_parameters()
        assert ghx.ghe_manager.current_ghe.b_spacing == pytest.approx(5.0)
        assert ghx.borefield_coordinates == layout

        # The recorded history keeps the layout of its iteration.
        ghx.borefield_coordinates[1][0] = 7.0
        assert system.coordinate_locations[0] == {"name": "first", ghx.name: layout}

    def test_double_u_field_response_follows_design_height(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(path)
        field = data["ground_heat_exchangers"]["ghe1"]
        field["pipe"]["arrangement"] = "double_u_tube_parallel"
        with patch.object(
            RadialShortTimeSolver, "solve", autospec=True, side_effect=RadialShortTimeSolver.solve
        ) as solve:
            system = GHEHPSystem(path, data)
            trial = system.ground_heat_exchangers[0]
            system.size_and_simulate()
            solve.assert_called_once()
            assert trial.borefield_coordinates == trial.ghe_manager.pre_designed_locations
            initial_resistance = trial.bh_effective_resist

            solve.reset_mock()
            for _ in range(2):
                trial.update_ghe_design_height(60.0)
                trial.update_ghe_parameters()
            solve.assert_called_once()

        field["fixed_borefield"]["active_borehole_length_m"] = 60.0
        fresh = GHEHPSystem(path, data).ground_heat_exchangers[0]
        # The first hourly step uses the double U-tube's short-time response.
        assert trial.bh_effective_resist != pytest.approx(initial_resistance)
        assert trial.bh_effective_resist == pytest.approx(fresh.bh_effective_resist)
        np.testing.assert_array_equal(trial.step_gfunction_evals, fresh.step_gfunction_evals)
        np.testing.assert_array_equal(trial.c_n, fresh.c_n)

    def test_district_height_update_repairs_stale_curve_or_manager_height(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        ghx = GHEHPSystem(path).ground_heat_exchangers[0]
        manager = ghx.ghe_manager
        field = manager.current_ghe
        assert field is not None
        assert set(field.gFunction.g_lts) == {100.0}

        # The physical height and manager may already agree while the long-time curve is stale.
        field.bhe.borehole.H = manager.pre_designed_height = 60.0
        ghx.update_ghe_design_height(60.0)
        ghx.update_ghe_parameters()
        assert set(manager.current_ghe.gFunction.g_lts) == {60.0}
        assert ghx.height == 60.0

        manager.pre_designed_height = 100.0
        ghx.update_ghe_design_height(60.0)
        assert manager.pre_designed_height == 60.0

    def test_field_load_history_survives_shutdown_and_restarts_for_each_design(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        for method in ("hourly", "load_aggregation_hourly"):
            with self.subTest(method=method):
                data = load_input_file(path)
                data["simulation_control"].update(load_method=method, constant_cop=True)
                data["network"]["mass_flow_control"]["minimum_distribution_mass_flow_rate_kg_per_s"] = 0.0
                del data["ground_heat_exchangers"]["ghe1"]["circulation_pump"]
                system = GHEHPSystem(path, data)
                system.num_timesteps = 5
                building = system.buildings[0]
                building.htg_vals[:5] = [4000, 0, 4000, 0, 4000]
                building.clg_vals[:5] = [0, 3000, 3000, 0, 0]
                field = system.ground_heat_exchangers[0]
                for _ in range(2):
                    system.solve_system()
                    assert field.m_ghe_array[3] == field.q_ghe[3] == 0
                    q = building.loads[:5] / (field.nbh * field.height)
                    np.testing.assert_allclose(field.q_ghe[:5], q, atol=1e-9)
                    response = field.g(np.log(3600 * np.arange(5, 0, -1) / field.ts)) * field.two_pi_k_recip
                    first_mean = field.tg - q[0] * (response[-1] + field.bh_effective_resist)
                    assert field.t_mean[0] == pytest.approx(first_mean, abs=1e-9)
                    mean = field.tg - np.diff(q, prepend=0) @ response - q[-1] * field.bh_effective_resist
                    assert field.t_mean[4] == pytest.approx(mean, abs=1e-9)
                    # A previous full-length candidate can leave nonzero loads in the final slot.
                    field.q_ghe[-1] = 100.0

    def test_sizing_trials_restart_heat_exchanger_controls_and_heat_pump_flow(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json"
        data = load_input_file(path)
        ground = data["soil"]["undisturbed_ground_temperature_c"]
        data["source_sink_heat_exchangers"]["hx1"].update(
            cut_in_temperature_c=ground - 0.01, cut_out_temperature_c=ground + 0.01
        )
        system = GHEHPSystem(path, data)
        system.num_timesteps = 2
        system.solve_system()
        exchanger = system.heat_exchangers[0]
        building = system.buildings[0]
        assert list(exchanger.operating[:2]) == [False, True]
        flow = building.m_flow[:2].copy()
        system.solve_system()
        assert exchanger.control_t_in[0] == ground
        assert list(exchanger.operating[:2]) == [False, True]
        np.testing.assert_allclose(building.m_flow[:2], flow, rtol=0, atol=1e-12)

    def test_stagnant_horizontal_segments_balance_ground_heat_with_storage(self):
        path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_LOADAGGHOURLY_horizontal.json"
        data = load_input_file(path)
        data["network"]["mass_flow_control"]["minimum_distribution_mass_flow_rate_kg_per_s"] = 0.0
        system = GHEHPSystem(path, data)
        system.num_timesteps = 2
        for building in system.buildings:
            building.htg_vals[:2] = [4000, 0]
            building.clg_vals[:2] = 0
        system.solve_system()
        assert system.m_flow_loop[0] > 0
        assert system.m_flow_loop[1] == 0
        for pipe in system.horizontal_by_id.values():
            storage = pipe.C_f_seg * (pipe.t_mean_seg[:, 2] - pipe.t_mean_seg[:, 1]) / 3600
            ground = pipe.q_seg[:, 2] * pipe.L_seg
            assert np.any(np.abs(ground) > 1e-6)
            np.testing.assert_allclose(ground + storage, 0.0, atol=1e-8)

    def assert_simulation_output_matches_baseline(self, system: GHEHPSystem, baseline_name: str):
        baseline_path = self.test_data_directory / baseline_name
        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / baseline_name
            system.create_output(output_path)
            actual = pd.read_csv(output_path)

        expected = pd.read_csv(baseline_path)
        assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=0.0, atol=1e-2)

    @staticmethod
    def write_isolated_horizontal_input(source_path: Path, output_path: Path, data: dict | None = None) -> None:
        data = load_input_file(source_path) if data is None else data
        coupled_models = {model_id for model_id, model in data["horizontal_piping"].items() if "coupled_to_id" in model}
        for segment in data["network"]["segments"]:
            thermal_model_id = segment.get("thermal_model_id")
            if thermal_model_id in coupled_models:
                pipe = data["horizontal_piping"][thermal_model_id]["pipe"]
                segment["diameter_m"] = pipe["inner_diameter_m"]
                segment["surface_roughness_m"] = pipe["surface_roughness_m"]
                segment.pop("thermal_model_id")
        for model_id in coupled_models:
            data["horizontal_piping"].pop(model_id)
        for building in data["buildings"].values():
            for load in building.values():
                if isinstance(load, dict) and "file_path" in load:
                    load["file_path"] = str((source_path.parent / load["file_path"]).resolve())
        output_path.write_text(json.dumps(data))

    def test_simulate_1_pipe_3_ghe_6_bldg_district(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json"
        system = GHEHPSystem(f_path_json)
        system.size_and_simulate()
        self.assert_simulation_output_matches_baseline(system, "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.csv")

    def test_simulate_1_pipe_3_ghe_6_bldg_district_horizontal(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        system = GHEHPSystem(f_path_json)
        supply = system.horizontal_by_id["horiz_supply_line"]
        return_pipe = system.horizontal_by_id["horiz_return_line"]

        assert isinstance(supply, CoupledHorizontalPipe)
        assert supply.coupled_pipe is return_pipe
        assert return_pipe.coupled_pipe is supply

    def test_simulate_1_pipe_3_ghe_6_bldg_district_horizontal_loadagg(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_LOADAGGHOURLY_horizontal.json"
        system = GHEHPSystem(f_path_json)

        assert isinstance(system.horizontal_by_id["horiz_supply_line"], CoupledHorizontalPipe)

    def test_horizontal_loadagg_uses_subhourly_timestep(self):
        time_array = np.linspace(0.0, 1.0, 20, endpoint=False)
        pipe = Pipe.init_single_u_tube(
            inner_diameter=0.1524,
            outer_diameter=0.1624,
            shank_spacing=0.0,
            roughness=1e-6,
            conductivity=0.4,
            rho_cp=1542000,
        )
        soil = Soil(k=2.0, rho_cp=2343520, ugt=15.0)
        fluid = Fluid(fluid_name="WATER", percent=0, temperature=70)

        def q_prime_interp(tau):
            return np.asarray(tau, dtype=float)

        horiz_pipe = IsolatedHorizontalPipe(
            name="subhourly_pipe",
            length=10.0,
            num_segments=1,
            pipe=pipe,
            soil=soil,
            fluid=fluid,
            num_timesteps=time_array.size,
            time_array=time_array,
            q_prime_interp=q_prime_interp,
            beta=0.344,
            ugt_avg=15.0,
            ugt_amp1=0.0,
            ugt_phase1=0.0,
            ugt_amp2=0.0,
            ugt_phase2=0.0,
            depth=1.0,
            time_step_params=timestep_params_generator(time_array),
            load_method="load_aggregation_hourly",
        )

        aggregator = horiz_pipe.aggregators[0]
        assert aggregator.base_dt_sec == pytest.approx(180.0)
        assert horiz_pipe.y_agg_evals[0] == pytest.approx(
            horiz_pipe.two_pi_k * 2.0 * aggregator.base_dt_sec / horiz_pipe.t_p
        )
        aggregator.shift_and_add(2.0, 180.0, 1)
        assert aggregator.energy_bins[0] == pytest.approx(360.0)

    def test_horizontal_pipe_response_uses_configured_conductivity(self):
        source_path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        modified_data = load_input_file(source_path)
        pipe_name = "building1_building2_line"
        modified_data["horizontal_piping"][pipe_name]["pipe"]["thermal_conductivity_w_per_m_k"] = 0.01

        with TemporaryDirectory() as tmp_dir:
            standard_path = Path(tmp_dir) / "standard_isolated_horizontal.json"
            modified_path = Path(tmp_dir) / "low_conductivity_horizontal.json"
            self.write_isolated_horizontal_input(source_path, standard_path)
            self.write_isolated_horizontal_input(source_path, modified_path, modified_data)
            standard_system = GHEHPSystem(standard_path)
            low_conductivity_system = GHEHPSystem(modified_path)

        standard_pipe = next(comp for comp in standard_system.components if comp.name == pipe_name)
        low_conductivity_pipe = next(comp for comp in low_conductivity_system.components if comp.name == pipe_name)

        standard_wall_resistance = calc_pipe_wall_resistance(
            Pipe.init_single_u_tube(
                inner_diameter=0.1016,
                outer_diameter=0.1116,
                shank_spacing=0.0,
                roughness=1e-6,
                conductivity=0.4,
                rho_cp=1542000,
            )
        )
        assert standard_pipe.beta == pytest.approx(TWO_PI * 2.0 * standard_wall_resistance)
        assert low_conductivity_pipe.beta == pytest.approx(40.0 * standard_pipe.beta)
        assert standard_pipe.q_prime_interp(0.0) == pytest.approx(1.0 / 0.344)
        assert low_conductivity_pipe.q_prime_interp(0.0) == pytest.approx(1.0 / 12.0)

    def test_horizontal_ground_temperature_model_is_nested_under_soil(self):
        source_path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = load_input_file(source_path)
        with TemporaryDirectory() as tmp_dir:
            isolated_path = Path(tmp_dir) / "isolated_horizontal.json"
            self.write_isolated_horizontal_input(source_path, isolated_path, data)
            system = GHEHPSystem(isolated_path)
        horizontal_pipes = [
            component
            for component in system.components
            if component.comp_type in (SimCompType.ISOLATED_HORIZONTAL_PIPE, SimCompType.COUPLED_HORIZONTAL_PIPE)
        ]

        assert "ground_temperature_model" not in data
        assert "annual_average" not in data["soil"]["ground_temperature_model"]
        assert horizontal_pipes
        assert all(
            pipe.ugt_avg == pytest.approx(data["soil"]["undisturbed_ground_temperature_c"]) for pipe in horizontal_pipes
        )
        assert all(
            pipe.soil.k == pytest.approx(data["soil"]["thermal_conductivity_w_per_m_k"]) for pipe in horizontal_pipes
        )
        assert all(
            pipe.soil.rho_cp == pytest.approx(data["soil"]["volumetric_heat_capacity_j_per_m3_k"])
            for pipe in horizontal_pipes
        )

    def test_horizontal_component_soil_is_rejected(self):
        source_path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = load_input_file(source_path)
        first_pipe = next(iter(data["horizontal_piping"].values()))
        first_pipe["soil"] = {
            "thermal_conductivity_w_per_m_k": data["soil"]["thermal_conductivity_w_per_m_k"],
            "volumetric_heat_capacity_j_per_m3_k": data["soil"]["volumetric_heat_capacity_j_per_m3_k"],
        }

        with TemporaryDirectory() as tmp_dir:
            legacy_path = Path(tmp_dir) / "component_soil.json"
            legacy_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(legacy_path)

    def test_root_ground_temperature_model_is_rejected(self):
        source_path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = load_input_file(source_path)
        ground_temperature_model = data["soil"].pop("ground_temperature_model")
        ground_temperature_model["annual_average"] = data["soil"]["undisturbed_ground_temperature_c"]
        data["ground_temperature_model"] = ground_temperature_model

        with TemporaryDirectory() as tmp_dir:
            legacy_path = Path(tmp_dir) / "root_ground_temperature_model.json"
            legacy_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(legacy_path)

    def test_disabled_horizontal_simulation_does_not_require_ground_temperature_model(self):
        source_path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = load_input_file(source_path)
        data["simulation_control"]["horizontal_simulation_considered"] = False
        del data["soil"]["ground_temperature_model"]

        with TemporaryDirectory() as tmp_dir:
            disabled_path = Path(tmp_dir) / "horizontal_disabled.json"
            disabled_path.write_text(json.dumps(data))
            validate_input_file(disabled_path)
            system = GHEHPSystem(disabled_path)

        horizontal_types = (SimCompType.ISOLATED_HORIZONTAL_PIPE, SimCompType.COUPLED_HORIZONTAL_PIPE)
        assert all(component.comp_type not in horizontal_types for component in system.components)
        expected_component_names = [station["component_id"] for station in data["network"]["stations"]]
        assert [component.name for component in system.components] == expected_component_names

        system.num_timesteps = 2
        system.solve_system_standard()
        assert all(np.all(np.isfinite(component.t_in[:2])) for component in system.components)

    def test_coupled_loadagg_uses_neighbor_ground_temperature(self):
        time_array = np.array([0.0, 1.0, 2.0])
        pipe = Pipe.init_single_u_tube(
            inner_diameter=0.1524,
            outer_diameter=0.1624,
            shank_spacing=0.0,
            roughness=1e-6,
            conductivity=0.4,
            rho_cp=1542000,
        )
        soil = Soil(k=2.0, rho_cp=2343520, ugt=15.0)
        fluid = Fluid(fluid_name="WATER", percent=0, temperature=70)

        def q_prime_interp(tau):
            return np.asarray(tau, dtype=float)

        def make_pipe(name, ugt_avg):
            return CoupledHorizontalPipe(
                name=name,
                length=10.0,
                num_segments=1,
                pipe=pipe,
                soil=soil,
                fluid=fluid,
                num_timesteps=time_array.size,
                time_array=time_array,
                q_prime_even_interp=q_prime_interp,
                q_prime_odd_interp=q_prime_interp,
                beta=0.344,
                ugt_avg=ugt_avg,
                ugt_amp1=0.0,
                ugt_phase1=0.0,
                ugt_amp2=0.0,
                ugt_phase2=0.0,
                depth=1.0,
                time_step_params=timestep_params_generator(time_array),
                load_method="load_aggregation_hourly",
            )

        pipe_a = make_pipe("pipe_a", 10.0)
        pipe_b = make_pipe("pipe_b", 20.0)
        assert pipe_a.y_self_agg_evals[0] == pytest.approx(
            pipe_a.two_pi_k * 2.0 * pipe_a.aggregators[0].base_dt_sec / pipe_a.t_p
        )
        assert pipe_a.y_cross_agg_evals[0] == pytest.approx(0.0)
        pipe_a.coupled_pipe = pipe_b
        pipe_b.coupled_pipe = pipe_a
        pipe_a.t_mean_seg[0, 1] = 15.0
        pipe_b.t_mean_seg[0, 1] = 30.0

        pipe_a.compute_history_terms(2)

        assert pipe_a.aggregators[0].energy_bins[0] == pytest.approx(5.0 * 3600.0)
        assert pipe_b.aggregators[0].energy_bins[0] == pytest.approx(10.0 * 3600.0)

    def test_hybrid_fixed_cop_loads_do_not_require_heat_pump_names(self):
        processor = ProcessLoads()
        processor.read_hp_load_from_json(
            {
                "buildings": {
                    "building": {
                        "heating_load_source": {
                            "heat_transfer_rate_values_w": [1.0, 2.0],
                            "heat_pump_cop": 3.5,
                        },
                        "cooling_load_source": {
                            "heat_transfer_rate_values_w": [3.0, 4.0],
                            "heat_pump_cop": 4.5,
                        },
                    }
                }
            }
        )

        zone = processor.zones[0]
        np.testing.assert_array_equal(zone.q_htg_1yr, [1.0, 2.0])
        np.testing.assert_array_equal(zone.q_clg_1yr, [3.0, 4.0])
        assert zone.COP_htg == pytest.approx(3.5)
        assert zone.COP_clg == pytest.approx(4.5)

    def test_hybrid_building_loads_must_be_nonnegative(self):
        for load_type in ("heating", "cooling"):
            with self.subTest(load_type=load_type):
                processor = ProcessLoads()
                building_data = {
                    "heating_load_source": {
                        "heat_transfer_rate_values_w": [1.0, 2.0],
                        "heat_pump_cop": 3.5,
                    },
                    "cooling_load_source": {
                        "heat_transfer_rate_values_w": [3.0, 4.0],
                        "heat_pump_cop": 4.5,
                    },
                }
                building_data[f"{load_type}_load_source"]["heat_transfer_rate_values_w"][1] = -2.0

                with pytest.raises(
                    ValueError,
                    match=rf"{load_type.capitalize()} loads for building 'building' must be non-negative",
                ):
                    processor.read_hp_load_from_json({"buildings": {"building": building_data}})

    def test_hybrid_grid_has_one_hour_minimum_timestep(self):
        grid = enforce_minimum_timestep([0.2, 0.8, 1.2, 1.9, 2.4, 3.0])

        assert grid[0] == 0.0
        assert grid[-1] == 3.0
        assert np.all(np.diff(grid) >= 1.0)

    def test_hybrid_grid_resampling_conserves_energy(self):
        source_time = np.array([0.5, 1.5, 3.0])
        source_load = np.array([2.0, 4.0, 6.0])
        target_time = np.array([0.0, 1.0, 2.0, 3.0])

        mapped_load = Zone.average_loads_on_time_grid(source_time, source_load, target_time)

        np.testing.assert_allclose(mapped_load, [0.0, 3.0, 5.0, 6.0])
        source_energy = np.dot(source_load, np.diff(np.insert(source_time, 0, 0.0)))
        mapped_energy = np.dot(mapped_load[1:], np.diff(target_time))
        assert mapped_energy == pytest.approx(source_energy)

    def test_vertical_soil_is_required_at_top_level(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(source_path)
        ghe_data = next(iter(data["ground_heat_exchangers"].values()))
        ghe_data["soil"] = data.pop("soil")

        with TemporaryDirectory() as tmp_dir:
            legacy_path = Path(tmp_dir) / "nested_soil.json"
            legacy_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(legacy_path)

    def test_legacy_flow_type_is_rejected(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(source_path)
        next(iter(data["ground_heat_exchangers"].values()))["flow_type"] = "BOREHOLE"

        with TemporaryDirectory() as tmp_dir:
            invalid_path = Path(tmp_dir) / "legacy_flow_type.json"
            invalid_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(invalid_path)

    def test_passive_component_hydraulics_requires_a_complete_reference_point(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json")
        component = next(iter(data["source_sink_heat_exchangers"].values()))
        component["hydraulics"] = {"type": "passive"}
        assert validate_input_data(data) == []
        reference = {"reference_pressure_drop_pa": 25000, "reference_mass_flow_rate_kg_per_s": 1}
        for key, value in reference.items():
            component["hydraulics"] = {"type": "passive", key: value}
            (diagnostic,) = validate_input_data(data)
            assert diagnostic.validator == "dependencies"
        component["hydraulics"].update(reference)
        assert validate_input_data(data) == []

    def test_compact_one_pipe_network_requires_ghe_internal_circulation_pump(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        assert system.ground_heat_exchangers[0].circulation_pump is not None

    def test_building_flow_and_pump_power_use_active_mode_parameters(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]
        building.heating_m_flow_single_hp = 0.2
        building.cooling_m_flow_single_hp = 0.6
        building.hp_htg.design_pressure_loss = 10_000.0
        building.hp_htg.pump_efficiency = 0.5
        building.hp_clg.design_pressure_loss = 30_000.0
        building.hp_clg.pump_efficiency = 0.75
        building.htg_vals[:3] = [500.0, 0.0, 500.0]
        building.clg_vals[:3] = [0.0, 250.0, 250.0]

        with (
            patch.object(building.hp_htg, "heating_capacity", return_value=1000.0),
            patch.object(building.hp_clg, "cooling_capacity", return_value=1000.0),
        ):
            for index in range(3):
                building.calc_mass_flow_rate(20.0, index)

        np.testing.assert_allclose(building.m_flow_htg[:3], [0.1, 0.0, 0.1])
        np.testing.assert_allclose(building.m_flow_clg[:3], [0.0, 0.15, 0.15])
        np.testing.assert_allclose(building.m_flow[:3], [0.1, 0.15, 0.15])
        np.testing.assert_allclose(building.required_plr_hp_htg[:3], [0.5, 0.0, 0.5])
        np.testing.assert_allclose(building.required_plr_hp_clg[:3], [0.0, 0.25, 0.25])

        building.calc_energy()
        np.testing.assert_allclose(building.pressure_loss[:3], [10_000.0, 30_000.0, 30_000.0])
        expected_power = np.array(
            [
                building.m_flow[0] * 10_000.0 / (building.fluid.rho * 0.5),
                building.m_flow[1] * 30_000.0 / (building.fluid.rho * 0.75),
                building.m_flow[2] * 30_000.0 / (building.fluid.rho * 0.75),
            ]
        )
        np.testing.assert_allclose(building.power_circ_pump[:3], expected_power)

        building.network_type = NetworkType.TWO_PIPE
        building.calc_energy()
        np.testing.assert_array_equal(building.power_circ_pump, 0.0)
        np.testing.assert_allclose(building.pressure_loss[:3], [10_000.0, 30_000.0, 30_000.0])

    def _fixed_cop_pump_input_data(self) -> dict:
        data = load_input_file(self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
        building_data = data["buildings"]["building1_htg_clg"]
        building_data["heating_load_source"].update(
            {"design_pressure_drop_pa": 10_000.0, "pump_efficiency_fraction": 0.5}
        )
        building_data["cooling_load_source"].update(
            {"design_pressure_drop_pa": 30_000.0, "pump_efficiency_fraction": 0.75}
        )
        return data

    def test_fixed_cop_building_pump_power_uses_load_source_hydraulics(self):
        with TemporaryDirectory() as tmp_dir:
            f_path_json = Path(tmp_dir) / "fixed_cop_pump_inputs.json"
            f_path_json.write_text(json.dumps(self._fixed_cop_pump_input_data()))
            system = GHEHPSystem(f_path_json)

        building = next(b for b in system.buildings if b.name == "building1_htg_clg")
        assert building.heating_fixed_cop is not None
        assert building.cooling_fixed_cop is not None
        building.m_flow_htg[:3] = [0.1, 0.0, 0.1]
        building.m_flow_clg[:3] = [0.0, 0.15, 0.15]
        building.m_flow[:3] = [0.1, 0.15, 0.15]

        building.calc_energy()
        np.testing.assert_allclose(building.pressure_loss[:3], [10_000.0, 30_000.0, 30_000.0])
        expected_power = np.array(
            [
                0.1 * 10_000.0 / (building.fluid.rho * 0.5),
                0.15 * 30_000.0 / (building.fluid.rho * 0.75),
                0.15 * 30_000.0 / (building.fluid.rho * 0.75),
            ]
        )
        np.testing.assert_allclose(building.power_circ_pump[:3], expected_power)

        unconfigured = next(b for b in system.buildings if b.name != "building1_htg_clg")
        unconfigured.m_flow_htg[:3] = 0.1
        unconfigured.m_flow[:3] = 0.1
        unconfigured.calc_energy()
        np.testing.assert_array_equal(unconfigured.pressure_loss, 0.0)
        np.testing.assert_array_equal(unconfigured.power_circ_pump, 0.0)

        building.network_type = NetworkType.TWO_PIPE
        building.calc_energy()
        np.testing.assert_array_equal(building.power_circ_pump, 0.0)
        np.testing.assert_allclose(building.pressure_loss[:3], [10_000.0, 30_000.0, 30_000.0])

    def test_combined_load_drives_fixed_cop_building_pump(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(path)
        data["simulation_control"]["constant_cop"] = True
        signed_load = np.tile([10_000.0, -5_000.0, 0.0], HOURS_IN_YEAR // 3)
        data["buildings"]["building1"] = {
            "total_load_source": {
                "heat_transfer_rate_values_w": signed_load.tolist(),
                "value_units": "W",
                "heat_pump_cop": 4.0,
                "design_pressure_drop_pa": 25_000.0,
                "pump_efficiency_fraction": 0.5,
            }
        }
        system = GHEHPSystem(path, initialization_dict=data)
        system.size_and_simulate()
        building = system.buildings[0]
        building.calc_energy()
        expected_flow = np.abs(signed_load) / (system.fluid.cp * SIMULATION_OPERATING_TEMPERATURE_DIFFERENCE)
        np.testing.assert_array_equal(building.q_net, signed_load)
        np.testing.assert_allclose(building.m_flow, expected_flow)
        np.testing.assert_allclose(building.power_circ_pump, expected_flow * 25_000.0 / (system.fluid.rho * 0.5))
        np.testing.assert_allclose(building.power_hp_tot, np.abs(signed_load) / 4.0)

        processor = ProcessLoads()
        processor.read_hp_load_from_json(data)
        zone = processor.zones[0]
        np.testing.assert_array_equal(zone.q_htg_1yr, np.maximum(signed_load, 0.0))
        np.testing.assert_array_equal(zone.q_clg_1yr, np.maximum(-signed_load, 0.0))
        assert zone.COP_htg == zone.COP_clg == 4.0

    def test_fixed_cop_building_pump_energy_is_included_with_hybrid_timesteps(self):
        def simulate_hybrid(data: dict) -> GHEHPSystem:
            data["simulation_control"]["load_method"] = "hybrid"
            data["simulation_control"]["simulation_years"] = 2
            with TemporaryDirectory() as tmp_dir:
                f_path_json = Path(tmp_dir) / "fixed_cop_hybrid.json"
                f_path_json.write_text(json.dumps(data))
                system = GHEHPSystem(f_path_json)
                system.size_and_simulate()
            return system

        configured = simulate_hybrid(self._fixed_cop_pump_input_data())
        unconfigured = simulate_hybrid(
            load_input_file(self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
        )
        configured_energy = configured.get_total_energy_consumption()
        unconfigured_energy = unconfigured.get_total_energy_consumption()

        building = next(b for b in configured.buildings if b.name == "building1_htg_clg")
        building_pump_energy = np.sum(building.power_circ_pump * np.diff(configured.time_array))
        assert building_pump_energy > 0.0
        assert np.all(building.pressure_loss[building.m_flow > 0.0] > 0.0)
        for other in configured.buildings:
            if other is not building:
                np.testing.assert_array_equal(other.power_circ_pump, 0.0)
        assert configured_energy - unconfigured_energy == pytest.approx(building_pump_energy)

    def test_fixed_cop_load_source_pump_inputs_are_validated(self):
        with TemporaryDirectory() as tmp_dir:
            valid_path = Path(tmp_dir) / "valid_fixed_cop_pump_inputs.json"
            valid_path.write_text(json.dumps(self._fixed_cop_pump_input_data()))
            validate_input_file(valid_path)

        invalid_updates = {
            "pressure_drop_without_efficiency": lambda source: source.pop("pump_efficiency_fraction"),
            "efficiency_without_pressure_drop": lambda source: source.pop("design_pressure_drop_pa"),
            "zero_efficiency": lambda source: source.update({"pump_efficiency_fraction": 0.0}),
            "negative_pressure_drop": lambda source: source.update({"design_pressure_drop_pa": -1.0}),
        }
        for name, update in invalid_updates.items():
            with self.subTest(name=name):
                data = self._fixed_cop_pump_input_data()
                update(data["buildings"]["building1_htg_clg"]["heating_load_source"])
                with TemporaryDirectory() as tmp_dir:
                    invalid_path = Path(tmp_dir) / f"{name}.json"
                    invalid_path.write_text(json.dumps(data))
                    with pytest.raises(ValidationError):
                        validate_input_file(invalid_path)

        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        load_source = next(iter(data["buildings"].values()))["heating_load_source"]
        assert "heat_pump_id" in load_source
        load_source.update({"design_pressure_drop_pa": 10_000.0, "pump_efficiency_fraction": 0.5})
        with TemporaryDirectory() as tmp_dir:
            invalid_path = Path(tmp_dir) / "heat_pump_map_with_pump_inputs.json"
            invalid_path.write_text(json.dumps(data))
            with pytest.raises(ValidationError):
                validate_input_file(invalid_path)

    def test_heat_pump_required_part_load_ratio_reports_capacity_exceedance(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]
        building.htg_vals[0] = 1500.0
        building.clg_vals[0] = 1250.0

        with (
            patch.object(building.hp_htg, "heating_capacity", return_value=1000.0),
            patch.object(building.hp_clg, "cooling_capacity", return_value=500.0),
        ):
            building.calc_mass_flow_rate(20.0, 0)

        assert building.required_plr_hp_htg[0] == pytest.approx(1.5)
        assert building.required_plr_hp_clg[0] == pytest.approx(2.5)

    def test_ghe_circulation_pump_uses_per_borehole_design_flow(self):
        ghx = cast(Any, object.__new__(GHX))
        ghx.ID = "test_ghe"
        ghx.flow_rate_per_borehole = 0.5
        ghx.fluid = SimpleNamespace(rho=1000.0)
        ghx.nbh = 10
        ghx.circulation_pump = {}
        ghx.pump_reference_pressure_drop = 10_000.0
        ghx.pump_efficiency = 0.5
        ghx.pump_pressure_drop_multiplier = 1.2
        ghx.minimum_flow_fraction = 0.05
        ghx.m_ghe_array = np.array([0.0, 2.5, 5.0, 10.0, 2.5])
        ghx.pump_mass_flow = np.zeros(5)
        ghx.P_ghe_cp = np.zeros(5)
        ghx.local_recirculation_flow = np.zeros(5)

        ghx.calc_pump_power()

        assert ghx.mass_flow_ghe_design == pytest.approx(5.0)
        np.testing.assert_allclose(ghx.pump_mass_flow, [0.25, 2.5, 5.0, 10.0, 2.5])
        expected_pressure_drop = 1.2 * 10_000.0 * (ghx.pump_mass_flow / 5.0) ** 2
        np.testing.assert_allclose(ghx.P_ghe_cp, ghx.pump_mass_flow * expected_pressure_drop / 500.0)
        assert ghx.update_effective_mass_flow(0.0, 0) == pytest.approx(0.25)
        assert ghx.local_recirculation_flow[0] == pytest.approx(0.25)
        with pytest.raises(ValueError, match="reverse flow"):
            ghx.update_effective_mass_flow(-0.1, 1)

    def test_ghe_pressure_loss_uses_one_complete_parallel_borehole_path(self):
        ghx = cast(Any, object.__new__(GHX))
        ghx.num_timesteps = 2
        ghx.nbh = 10
        ghx.height = 100.0
        calc_pressure_loss = Mock(side_effect=lambda mass_flow, _: mass_flow * 1000.0)
        ghx.ghe_manager = SimpleNamespace(
            current_ghe=SimpleNamespace(bhe=SimpleNamespace(calc_pressure_loss=calc_pressure_loss))
        )
        ghx.circulation_pump = None
        ghx.m_ghe_array = np.array([5.0, 10.0])
        ghx.pump_mass_flow = np.zeros(2)
        ghx.t_mean = np.array([12.0, 18.0])
        ghx.pressure_loss = np.zeros(2)
        ghx.pressure_loss_per_length = np.zeros(2)

        ghx.calc_pressure_loss()

        np.testing.assert_allclose(ghx.pressure_loss, [500.0, 1000.0])
        np.testing.assert_allclose(ghx.pressure_loss_per_length, [5.0, 10.0])
        assert [call.args for call in calc_pressure_loss.call_args_list] == [(0.5, 12.0), (1.0, 18.0)]

        ghx.circulation_pump = {}
        ghx.pump_mass_flow[:] = [0.0, 4.0]
        ghx.t_mean[0] = np.nan
        calc_pressure_loss.reset_mock()
        ghx.calc_pressure_loss()
        np.testing.assert_allclose(ghx.pressure_loss, [0.0, 400.0])
        np.testing.assert_allclose(ghx.pressure_loss_per_length, [0.0, 4.0])
        calc_pressure_loss.assert_called_once_with(0.4, 18.0)

    def test_one_pipe_ghe_branch_flow_is_capped_at_design_flow(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]
        ghe = system.ground_heat_exchangers[0]
        building_branch = system.network_branch_by_component[building.ID]
        ghe_branch = system.network_branch_by_component[ghe.ID]
        ghe_bypass = next(
            branch
            for branch in system.network_graph.branches.values()
            if branch.branch_type == BranchType.BYPASS
            and branch.node_a == ghe_branch.node_a
            and branch.node_b == ghe_branch.node_b
        )

        prescribed_flows, distribution_flow = system._mass_flow_driven_prescriptions({building_branch.id: 10.0})

        assert distribution_flow == pytest.approx(15.0)
        assert prescribed_flows[ghe_branch.id] == pytest.approx(ghe.mass_flow_ghe_design)
        assert prescribed_flows[ghe_bypass.id] == pytest.approx(distribution_flow - ghe.mass_flow_ghe_design)

    def test_one_pipe_ghe_branch_flow_follows_distribution_below_design_flow(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]
        ghe = system.ground_heat_exchangers[0]
        building_branch = system.network_branch_by_component[building.ID]
        ghe_branch = system.network_branch_by_component[ghe.ID]
        ghe_bypass = next(
            branch
            for branch in system.network_graph.branches.values()
            if branch.branch_type == BranchType.BYPASS
            and branch.node_a == ghe_branch.node_a
            and branch.node_b == ghe_branch.node_b
        )
        building_flow = ghe.mass_flow_ghe_design / 3.0

        prescribed_flows, distribution_flow = system._mass_flow_driven_prescriptions(
            {building_branch.id: building_flow}
        )

        assert distribution_flow == pytest.approx(1.5 * building_flow)
        assert prescribed_flows[ghe_branch.id] == pytest.approx(distribution_flow)
        assert prescribed_flows[ghe_bypass.id] == pytest.approx(0.0)

    def test_canonical_one_pipe_network_supports_source_sink_heat_exchangers(self):
        source_sink_path = self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json"
        validate_input_file(source_sink_path)
        system = GHEHPSystem(source_sink_path)
        heat_exchanger = system.heat_exchangers[0]
        heat_exchanger.cut_in_temp = 25.0
        heat_exchanger.cut_out_temp = 30.0

        system.size_and_simulate()

        loop_capacity_rate = system.m_flow_loop[0] * system.fluid.cp
        source_capacity_rate = heat_exchanger.source_flow_rate * system.fluid.cp
        effectiveness_capacity_rate = heat_exchanger.effectiveness * min(source_capacity_rate, loop_capacity_rate)
        expected_outlet = heat_exchanger.t_in[0] + effectiveness_capacity_rate / loop_capacity_rate * (
            heat_exchanger.source_temp - heat_exchanger.t_in[0]
        )

        assert heat_exchanger.name == "hx1"
        assert heat_exchanger.operating[0]
        assert heat_exchanger.t_out[0] == pytest.approx(expected_outlet)

    def test_canonical_thermal_matrix_sizes_are_instance_local(self):
        one_pipe = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        two_pipe = GHEHPSystem(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")

        assert one_pipe.network_matrix_size > 0
        assert two_pipe.network_matrix_size > one_pipe.network_matrix_size
        assert one_pipe.network_node_temp_index is not two_pipe.network_node_temp_index

    def test_ghe_pump_output_columns_follow_configuration(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(source_path)
        data["ground_heat_exchangers"]["ghe1"]["circulation_pump"] = {
            "reference_pressure_drop_pa": 50_000.0,
            "wire_to_water_efficiency_fraction": 0.5,
            "pressure_drop_multiplier": 1.0,
            "minimum_flow_fraction": 0.05,
        }
        with TemporaryDirectory() as tmp_dir:
            configured_input = Path(tmp_dir) / "configured.json"
            configured_input.write_text(json.dumps(data))
            configured = GHEHPSystem(configured_input)
            configured.solve_system_standard()
            distribution_branch = configured.distribution_pump_branch
            assert distribution_branch is not None
            np.testing.assert_allclose(
                configured.network_pump_mass_flow_history[distribution_branch.id],
                configured.m_flow_loop,
            )

        unconfigured = GHEHPSystem(source_path)
        unconfigured.ground_heat_exchangers[0].circulation_pump = None
        unconfigured.solve_system_standard()

        with TemporaryDirectory() as tmp_dir:
            configured_path = Path(tmp_dir) / "configured.csv"
            unconfigured_path = Path(tmp_dir) / "unconfigured.csv"
            configured.create_output(configured_path)
            unconfigured.create_output(unconfigured_path)
            configured_output = pd.read_csv(configured_path)
            unconfigured_output = pd.read_csv(unconfigured_path)
            configured_columns = set(configured_output.columns)
            unconfigured_columns = set(unconfigured_output.columns)

        assert "ghe1: Pump Mass Flow Rate [kg/s]" in configured_columns
        assert "ghe1: Local Recirculation Flow Rate [kg/s]" in configured_columns
        assert "ghe1: Pump Power [W]" in configured_columns
        assert "building1: Pump Mass Flow Rate [kg/s]" in configured_columns
        assert "building1: Pump Power [W]" in configured_columns
        assert "Network: Distribution Pump Mass Flow Rate [kg/s]" in configured_columns
        assert "Network: Distribution Pump Power [W]" in configured_columns
        assert "Network: Aggregate Building Pump Mass Flow Rate [kg/s]" in configured_columns
        assert "Network: Total Building Pump Power [W]" in configured_columns
        assert "Network: Total GHE Pump Power [W]" in configured_columns
        assert "Network: Total Network Pump Power [W]" in configured_columns
        assert "ghe1: Network Branch Mass Flow Rate [kg/s]" in configured_columns
        assert "ghe1: Network Branch Mass Flow Rate [kg/s]" in unconfigured_columns
        assert "ghe1: Mass Flow Rate [kg/s]" not in configured_columns | unconfigured_columns
        assert "Network: Mass Flow Rate [kg/s]" not in configured_columns | unconfigured_columns
        assert "building1: Mass Flow Rate [kg/s]" not in configured_columns | unconfigured_columns
        assert "building1: Circulation Pump Power [W]" not in configured_columns | unconfigured_columns
        assert "ghe1: Circulation Pump Power [W]" not in configured_columns | unconfigured_columns
        assert "Network: Total GHE Circulation Pump Power [W]" not in configured_columns | unconfigured_columns
        assert "ghe1: Mixed-Loop Exiting Fluid Temperature [C]" not in configured_columns | unconfigured_columns
        assert "ghe1: Pump Mass Flow Rate [kg/s]" not in unconfigured_columns
        assert "ghe1: Local Recirculation Flow Rate [kg/s]" not in unconfigured_columns
        assert "ghe1: Pump Power [W]" not in unconfigured_columns
        np.testing.assert_allclose(
            configured_output["Network: Aggregate Building Pump Mass Flow Rate [kg/s]"],
            configured_output["building1: Pump Mass Flow Rate [kg/s]"],
        )
        np.testing.assert_allclose(
            configured_output["Network: Total GHE Pump Power [W]"],
            configured_output["ghe1: Pump Power [W]"],
        )
        np.testing.assert_allclose(
            configured_output["Network: Total Network Pump Power [W]"],
            configured_output["Network: Total Building Pump Power [W]"]
            + configured_output["Network: Total GHE Pump Power [W]"]
            + configured_output["Network: Distribution Pump Power [W]"],
            rtol=0.0,
            atol=2e-4,
        )

    def test_two_pipe_pump_output_uses_physical_component_histories(self):
        system = GHEHPSystem(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")
        expected_flow = np.zeros(system.num_timesteps, dtype=float)
        expected_power = np.zeros(system.num_timesteps, dtype=float)
        for index, building in enumerate(system.buildings, start=1):
            building.m_flow.fill(float(index))
            branch = system.network_branch_by_component[building.ID]
            system.network_pump_mass_flow_history[branch.id].fill(float(index))
            system.network_pump_power_history[branch.id].fill(float(index * 10))
            expected_flow += float(index)
            expected_power += float(index * 10)

        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "two_pipe.csv"
            system.create_output(output_path)
            output = pd.read_csv(output_path)

        assert "Network: Distribution Pump Mass Flow Rate [kg/s]" not in output
        assert "Network: Distribution Pump Power [W]" not in output
        for index, building in enumerate(system.buildings, start=1):
            np.testing.assert_allclose(output[f"{building.name}: Pump Mass Flow Rate [kg/s]"], float(index))
            np.testing.assert_allclose(output[f"{building.name}: Pump Power [W]"], float(index * 10))
        np.testing.assert_allclose(output["Network: Aggregate Building Pump Mass Flow Rate [kg/s]"], expected_flow)
        np.testing.assert_allclose(output["Network: Total Building Pump Power [W]"], expected_power)
        np.testing.assert_allclose(output["Network: Total GHE Pump Power [W]"], 0.0)
        np.testing.assert_allclose(output["Network: Total Network Pump Power [W]"], expected_power)

    def test_two_pipe_pump_power_covers_equipment_supply_and_return_losses(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(path)
        network = data["network"]
        network["type"] = "two_pipe"
        network["segments"].pop()
        network["pumps"].pop(network.pop("distribution_pump")["pump_id"])
        network.pop("mass_flow_control")
        data["ground_heat_exchangers"]["ghe1"].pop("circulation_pump")
        data["heat_pumps"]["hp1"]["pump_efficiency_fraction"] = 0.75
        data["heat_pumps"]["cooling_hp"] = {**data["heat_pumps"]["hp1"], "design_pressure_drop_pa": 15_000}
        data["buildings"]["building1"]["cooling_load_source"] = {
            "value_units": "W",
            "heat_pump_id": "cooling_hp",
            "heat_transfer_rate_values_w": [10_000, 0] * (HOURS_IN_YEAR // 2),
        }

        system = GHEHPSystem(path, initialization_dict=data)
        system.size_and_simulate()
        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "two_pipe.csv"
            system.create_output(output_path)
            output = pd.read_csv(output_path)

        building = system.buildings[0]
        flow = building.m_flow
        heating = (building.m_flow_htg >= building.m_flow_clg) & (flow > 0)
        cooling = building.m_flow_clg > building.m_flow_htg
        assert heating.any()
        assert cooling.any()
        equipment_loss = heating * 25_000 + cooling * 15_000
        supply = system.network_graph.branches["network_segment_1_supply"]
        # Both pipes have the same geometry and carry the full building flow.
        pipe_loss = np.array([supply.passive_pressure_drop(m, system.fluid.rho, system.fluid.mu) for m in flow])
        efficiency = network["pumps"][network["component_pumps"]["building1"]]["wire_to_water_efficiency_fraction"]
        expected = flow * (2.0 * pipe_loss + equipment_loss) / (system.fluid.rho * efficiency)
        np.testing.assert_allclose(output["building1: Total Pressure Loss [Pa]"], equipment_loss)
        np.testing.assert_allclose(output["building1: Pump Power [W]"], expected, atol=5e-5)
        np.testing.assert_allclose(output["Network: Total Network Pump Power [W]"], expected, atol=5e-5)
        np.testing.assert_allclose(system.pump_power_loop, expected)

    def test_hybrid_district_reuses_only_the_fixed_reference_field(self):
        path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json"
        data = load_input_file(path)
        data["simulation_control"]["load_method"] = "hybrid"
        fields = data["ground_heat_exchangers"]
        fields["ghe1"]["pipe"]["arrangement"] = "double_u_tube_parallel"
        data["ground_heat_exchangers"] = dict(reversed(list(fields.items())))

        with (
            patch.object(
                RadialShortTimeSolver, "solve", autospec=True, side_effect=RadialShortTimeSolver.solve
            ) as solve,
            patch("ghedesigner.ghe.hp_hybrid_loads_processor.HybridLoad", wraps=HybridLoad) as loads,
        ):
            system = GHEHPSystem(path, data)
            system.size_and_simulate()

        assert solve.call_count == len(fields)
        district_fields = {ghx.ID: ghx.ghe_manager.current_ghe for ghx in system.ground_heat_exchangers}
        reference = district_fields["ghe1"]
        assert loads.call_count == 2 * system.num_buildings
        for call in loads.call_args_list:
            assert call.kwargs["bhe"] is reference.bhe
            assert call.kwargs["sts_response"] is reference.sts_response
        for name, field in district_fields.items():
            assert field.v_flow_borehole == pytest.approx(
                fields[name]["design_volumetric_flow_rate_per_borehole_l_per_s"]
            )
            if name != "ghe1":
                assert field.sts_response is not reference.sts_response

    def test_hybrid_reference_reads_current_sts_before_simulation(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
        data["simulation_control"]["load_method"] = "hybrid"
        field = data["ground_heat_exchangers"]["ghe1"]
        field["fixed_borefield"]["active_borehole_length_m"] = 135.0
        manager = GroundHeatExchanger.init_from_dictionary(field, data["fluid"], data["soil"])
        manager.ghe_setup(field)
        trial = manager.initialize_pre_designed_ghe()
        original = trial.sts_response

        def hybrid_times(reference):
            processor = ProcessLoads()
            processor.read_data_from_json_file(data)
            processor.read_hp_load_from_json(data)
            loads = processor.run_hybrid_pipeline(reference)
            return next(iter(loads.values()))["time"]

        # The processor reads sts_response directly, before grab_g_function runs.
        trial.bhe.borehole.H = 60.0
        with patch.object(trial.bhe, "compute_sts_response", wraps=trial.bhe.compute_sts_response) as solve:
            times = hybrid_times(trial)
            current = trial.sts_response
            assert current is not original
            assert trial.sts_response is current
            solve.assert_called_once()
        with pytest.raises(AttributeError):
            trial.sts_response = original

        manager.pre_designed_height = 60.0
        fresh = manager.initialize_pre_designed_ghe()
        assert current.t_s == fresh.sts_response.t_s
        np.testing.assert_array_equal(current.g, fresh.sts_response.g)
        np.testing.assert_array_equal(current.g_bhw, fresh.sts_response.g_bhw)
        np.testing.assert_array_equal(times, hybrid_times(fresh))

    def test_hybrid_reference_properties_follow_topology_not_ghe_key_order(self):
        source_path = self.demos_path / "Network_Sizing_3GHE_6HP_BUPCRS.json"
        original_data = load_input_file(source_path)
        original_data["ground_heat_exchangers"]["ghe_1"]["design_volumetric_flow_rate_per_borehole_l_per_s"] = 0.4
        original_data["ground_heat_exchangers"]["ghe_2"]["design_volumetric_flow_rate_per_borehole_l_per_s"] = 0.8
        reordered_data = json.loads(json.dumps(original_data))
        reordered_data["ground_heat_exchangers"] = dict(
            reversed(list(reordered_data["ground_heat_exchangers"].items()))
        )

        original_processor = ProcessLoads()
        reordered_processor = ProcessLoads()
        original_processor.read_data_from_json_file(original_data)
        reordered_processor.read_data_from_json_file(reordered_data)

        assert original_processor.mass_flow_rate == pytest.approx(0.4)
        assert reordered_processor.mass_flow_rate == pytest.approx(0.4)
        assert original_processor.soil.ugt == pytest.approx(original_data["soil"]["undisturbed_ground_temperature_c"])
        assert reordered_processor.soil.ugt == pytest.approx(original_data["soil"]["undisturbed_ground_temperature_c"])

    def test_hybrid_reference_preserves_fluid_temperature_and_concentration(self):
        data = load_input_file(self.demos_path / "Network_Sizing_3GHE_6HP_BUPCRS.json")

        processor = ProcessLoads()
        processor.read_data_from_json_file(data)

        assert processor.fluid.temperature == pytest.approx(data["fluid"]["property_evaluation_temperature_c"])
        assert processor.fluid.concentration_percent == pytest.approx(data["fluid"]["concentration_percent"])

    def test_hybrid_extraction_and_rejection_use_physical_double_u_tube(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        data["ground_heat_exchangers"]["ghe1"]["pipe"]["arrangement"] = "double_u_tube_parallel"
        processor = ProcessLoads()
        processor.read_data_from_json_file(data)
        processor.read_hp_load_from_json(data)
        with patch("ghedesigner.ghe.hp_hybrid_loads_processor.HybridLoad", wraps=HybridLoad) as loads:
            processor.run_hybrid_pipeline()

        self.assertIsInstance(processor.sts_response, STSResponse)
        self.assertEqual(loads.call_count, 2)
        for call in loads.call_args_list:
            self.assertIs(call.kwargs["bhe"], processor.bhe)
            self.assertIs(call.kwargs["sts_response"], processor.sts_response)

    def test_hybrid_reference_preserves_pipe_arrangement_and_converts_borehole_flow(self):
        cases = [
            ("Network_Sizing_3GHE_6HP_BUPCRS.json", BHType.SINGLEUTUBE),
            ("find_design_bi_rectangle_double_u_tube_series.json", BHType.DOUBLEUTUBESERIES),
            ("find_design_rectangle_double_u_tube.json", BHType.DOUBLEUTUBEPARALLEL),
            ("find_design_rectangle_coaxial.json", BHType.COAXIAL),
        ]

        for pipe_demo, expected_type in cases:
            with self.subTest(pipe_demo=pipe_demo):
                data = load_input_file(self.demos_path / "Network_Sizing_3GHE_6HP_BUPCRS.json")
                pipe_source = load_input_file(self.demos_path / pipe_demo)
                pipe_data = next(iter(pipe_source["ground_heat_exchangers"].values()))["pipe"]
                reference_ghe = data["ground_heat_exchangers"]["ghe_1"]
                reference_ghe["pipe"] = pipe_data
                reference_ghe["design_volumetric_flow_rate_per_borehole_l_per_s"] = 0.8
                captured = {}

                def fake_get_bhe_object(bhe_type, mass_flow_borehole, *_args):
                    captured["bhe_type"] = bhe_type
                    captured["mass_flow_borehole"] = mass_flow_borehole
                    return Mock(spec=["compute_sts_response"])

                processor = ProcessLoads()
                with patch(
                    "ghedesigner.ghe.hp_hybrid_loads_processor.get_bhe_object",
                    side_effect=fake_get_bhe_object,
                ):
                    processor.read_data_from_json_file(data)
                    processor.prepare_bhe_for_hybrid()

                assert processor.pipe.type == expected_type
                assert captured["bhe_type"] == expected_type
                assert captured["mass_flow_borehole"] == pytest.approx(0.8 / 1000.0 * processor.fluid.rho)

    def test_rowwise_spacing_bounds_use_constraint_intersection(self):
        def make_ghe(min_spacing, max_spacing):
            constraint = SimpleNamespace(min_spacing=min_spacing, max_spacing=max_spacing)
            manager = SimpleNamespace(geom_type=DesignGeomType.ROWWISE, geometric_constraint=constraint)
            return SimpleNamespace(ghe_manager=manager)

        bounds = GHEHPSystem._get_rowwise_spacing_bounds([make_ghe(4.5, 10.0), make_ghe(6.0, 8.0)])

        assert bounds == (6.0, 8.0)

    def test_rowwise_spacing_bounds_reject_disjoint_constraints(self):
        def make_ghe(min_spacing, max_spacing):
            constraint = SimpleNamespace(min_spacing=min_spacing, max_spacing=max_spacing)
            manager = SimpleNamespace(geom_type=DesignGeomType.ROWWISE, geometric_constraint=constraint)
            return SimpleNamespace(ghe_manager=manager)

        with pytest.raises(ValueError, match="do not have a common range"):
            GHEHPSystem._get_rowwise_spacing_bounds([make_ghe(4.5, 5.0), make_ghe(6.0, 8.0)])

    def test_district_sizing_respects_minimum_borehole_height(self):
        requested_heights = []
        ghe = SimpleNamespace(
            is_bypassed=False,
            ghe_manager=SimpleNamespace(min_height=50.0, max_height=100.0),
            update_ghe_design_height=requested_heights.append,
            update_ghe_parameters=lambda: None,
        )
        system = object.__new__(GHEHPSystem)
        system.sizable_ground_heat_exchangers = [ghe]
        system.nbh_selections = ["candidate"]
        system.excess_temperatures = []
        system.nbh_values = []
        system.total_drilling_values = []
        system.borehole_heights = []
        system.objective_function_values = []
        system.search_method = "global_rowwise"
        system.calculate_building_excess = lambda: -1.0
        system.solve_system = Mock()
        system.get_nbh_and_td = lambda: (1, requested_heights[-1], requested_heights[-1])

        system.size_ground_heat_exchangers()

        assert min(requested_heights) >= ghe.ghe_manager.min_height
        assert requested_heights[-1] == pytest.approx(ghe.ghe_manager.min_height)

    def test_district_sizing_reports_maximum_height_when_temperature_limit_is_unmet(self):
        system = self._searched_system([Mock()])
        system.calculate_building_excess = Mock(return_value=2.5)
        system.set_ground_heat_exchanger_size = Mock()
        system.solve_system = Mock()

        with pytest.warns(RuntimeWarning, match="2.5 °C at maximum borehole height"):
            system.size_ground_heat_exchangers()

        system.set_ground_heat_exchanger_size.assert_called_once_with(1.0)
        system.solve_system.assert_called_once_with(detailed=True)

    def test_district_sizing_stops_when_a_field_does_not_continue_if_design_unmet(self):
        fields = [
            SimpleNamespace(name=name, continue_if_design_unmet=flag) for name, flag in [("a", True), ("b", False)]
        ]
        system = self._searched_system(fields)
        system.calculate_building_excess = Mock(return_value=2.5)
        system.set_ground_heat_exchanger_size = Mock()
        system.solve_system = Mock()

        with pytest.raises(DesignUnmetError, match=r"2\.5 °C .* because b sets design\.continue_if_design_unmet"):
            system.size_ground_heat_exchangers()
        system.set_ground_heat_exchanger_size.assert_not_called()

        # Parametric studies defer the decision until they have compared every design.
        system.apply_continue_if_design_unmet = False
        with pytest.warns(RuntimeWarning, match="2.5 °C at maximum borehole height"):
            system.size_ground_heat_exchangers()
        system.set_ground_heat_exchanger_size.assert_called_once_with(1.0)

    @staticmethod
    def _searched_system(fields):
        """Return a system whose layout search recorded one design at maximum borehole height."""
        system = object.__new__(GHEHPSystem)
        system.sizable_ground_heat_exchangers = fields
        system.search_method = "global_rowwise"
        system.nbh_selections = ["8.0m"]
        system.excess_temperatures = [-1.0]
        system.nbh_values = [10]
        system.total_drilling_values = [1000.0]
        system.borehole_heights = [100.0]
        system.objective_function_values = [-1.0]
        system.get_nbh_and_td = Mock(return_value=(10, 1000.0, 100.0))
        return system

    @staticmethod
    def _exhaustive_layout_system(fields, excess):
        """Return a system whose fields' layouts are sized by exhaustive search under the given excess function."""
        system = object.__new__(GHEHPSystem)
        system.ground_heat_exchangers = system.sizable_ground_heat_exchangers = fields
        system.exhaustive_search = True
        system.sample_rate = 100
        system.guess_idx = 0
        system.remove_boreholes = False
        system.previous_objective_function_evaluations = {}
        system.coordinate_locations = {}
        system.nbh_selections, system.nbh_values, system.total_drilling_values = [], [], []
        system.borehole_heights, system.excess_temperatures, system.objective_function_values = [], [], []
        system.initialize_system_ghes = Mock()
        system.solve_system = Mock()
        system.calculate_building_excess = lambda: excess(sum(field.nbh for field in fields))
        return system

    def test_exhaustive_rowwise_search_selects_the_best_layout(self):
        class Field:
            def __init__(self):
                self.name = "a"
                self.borefield_coordinates = []
                self.nbh = 0
                self.spacing = 0.0
                self.ghe_manager = SimpleNamespace(
                    geom_type=DesignGeomType.ROWWISE,
                    geometric_constraint=SimpleNamespace(min_spacing=4.0, max_spacing=22.0),
                    current_ghe=SimpleNamespace(bhe=SimpleNamespace(borehole=SimpleNamespace(H=100.0))),
                )

            def update_ghe_design_target_spacing(self, spacing):
                self.spacing = spacing

            def update_ghe_parameters(self):
                self.nbh = round(1000 / self.spacing)

        field = Field()
        # Spacings of 4 to 22 m in 1 m steps give 250 to 45 boreholes; 100 or more meet the limits.
        system = self._exhaustive_layout_system([field], lambda nbh: 100 - nbh)
        system.design_system_single_rowwise()
        assert field.spacing == 10.0
        assert system.nbh_selections[-1] == "10.000m"

        # Without a layout that meets the limits, the search keeps the one closest to them.
        system = self._exhaustive_layout_system([field], lambda nbh: 1000 - nbh)
        system.design_system_single_rowwise()
        assert field.spacing == 4.0

    def test_exhaustive_bupcrs_search_selects_the_best_layout(self):
        class Field:
            def __init__(self):
                self.name = "a"
                self.borefield_coordinates = []
                self.coordinates = []
                self.ghe_manager = SimpleNamespace(
                    geom_type=DesignGeomType.BIRECTANGLECONSTRAINED,
                    geometric_constraint=SimpleNamespace(property_boundary=[], no_go_boundaries=None, b_min=5.0),
                    current_ghe=SimpleNamespace(bhe=SimpleNamespace(borehole=SimpleNamespace(H=100.0))),
                    max_boreholes=None,
                )

            @property
            def nbh(self):
                return len(self.coordinates)

            def update_ghe_design_coordinate(self, coordinates):
                self.coordinates = coordinates

            def update_ghe_parameters(self):
                pass

        field = Field()
        # The domain grows from 1 to 30 boreholes; 12 or more meet the limits.
        domain = [[[(0.0, 0.0)] * count] for count in range(1, 31)]
        descriptors = [f"{count}X1" for count in range(1, 31)]
        system = self._exhaustive_layout_system([field], lambda nbh: 12 - nbh)
        with patch(
            "ghedesigner.district_system.polygonal_land_constraint_multi_field", return_value=(domain, descriptors)
        ):
            system.design_system_single_bupcrs()
        assert field.nbh == 12
        assert system.nbh_selections[-1] == "12X1"

    def test_global_bupcrs_keeps_every_field_within_its_borehole_cap(self):
        class Field:
            def __init__(self, cap):
                self.name = "a"
                self.borefield_coordinates = []
                self.coordinates = []
                self.ghe_manager = SimpleNamespace(
                    geom_type=DesignGeomType.BIRECTANGLECONSTRAINED,
                    geometric_constraint=SimpleNamespace(property_boundary=[], no_go_boundaries=None, b_min=5.0),
                    current_ghe=SimpleNamespace(bhe=SimpleNamespace(borehole=SimpleNamespace(H=100.0))),
                    max_boreholes=cap,
                )

            @property
            def nbh(self):
                return len(self.coordinates)

            def update_ghe_design_coordinate(self, coordinates):
                self.coordinates = coordinates

            def update_ghe_parameters(self):
                pass

        fields = [Field(None), Field(4)]
        # The first field grows from 1 to 10 boreholes and the second from 1 to 5, together.
        sizes = [(first, min(first, 5)) for first in range(1, 11)]
        domain = [[[(0.0, 0.0)] * first, [(0.0, 0.0)] * second] for first, second in sizes]
        descriptors = [f"{first}+{second}" for first, second in sizes]
        evaluated = []
        system = self._exhaustive_layout_system(fields, lambda nbh: evaluated.append(fields[1].nbh) or 20 - nbh)

        with patch(
            "ghedesigner.district_system.polygonal_land_constraint_multi_field", return_value=(domain, descriptors)
        ):
            system.design_system_single_bupcrs()

        assert max(evaluated) == 4
        # No layout within the cap meets the limits, so the search keeps the largest it may use.
        assert (fields[0].nbh, fields[1].nbh) == (4, 4)

        fields[1].ghe_manager.max_boreholes = 0
        with (
            patch(
                "ghedesigner.district_system.polygonal_land_constraint_multi_field",
                return_value=(domain, descriptors),
            ),
            pytest.raises(
                ValueError, match="No global BUPCRS layout keeps every field within its maximum_borehole_count"
            ),
        ):
            system.design_system_single_bupcrs()

    def test_global_bupcrs_grid_meets_every_field_minimum_spacing(self):
        fields = [
            SimpleNamespace(
                ghe_manager=SimpleNamespace(
                    geom_type=DesignGeomType.BIRECTANGLECONSTRAINED,
                    geometric_constraint=SimpleNamespace(property_boundary=[], no_go_boundaries=None, b_min=b_min),
                )
            )
            for b_min in (5.0, 8.0, 6.0)
        ]
        system = self._exhaustive_layout_system(fields, lambda _nbh: 0.0)
        build_domain = Mock(side_effect=RuntimeError("domain built"))

        with (
            patch("ghedesigner.district_system.polygonal_land_constraint_multi_field", build_domain),
            pytest.raises(RuntimeError, match="domain built"),
        ):
            system.design_system_single_bupcrs()

        assert build_domain.call_args.args[0] == 8.0

    def test_exhaustive_optimizer_search_selects_the_best_design(self):
        path = self.demos_path / "simulate_1_pipe_2_ghe_6_bldg_district_FOR_VALIDATION.json"
        data = load_input_file(path)
        sizing = load_input_file(self.demos_path / "find_design_near_square_single_u_tube.json")
        for field in data["ground_heat_exchangers"].values():
            del field["fixed_borefield"]
            field["design"] = dict(sizing["ground_heat_exchangers"]["ghe1"]["design"])
            field["borefield_layout_constraints"] = {"method": "near_square", "length_m": 40, "borehole_spacing_m": 5}
        for building in data["buildings"].values():
            building["maximum_entering_fluid_temperature_c"] = 40.0
        data["simulation_control"].update(search_method="nelder_mead", load_method="hybrid", exhaustive_search=True)
        system = GHEHPSystem(path, initialization_dict=data)

        system.design_system_optimizer()

        # The search ends by rebuilding the best design, not the last direction it tried.
        values = system.objective_function_values
        best = min(range(len(values) - 1), key=values.__getitem__)
        assert system.nbh_selections[-1] == system.nbh_selections[best]
        assert values[-1] == values[best]
        assert system.calculate_building_excess() == pytest.approx(system.excess_temperatures[best])

    def test_search_summary_ends_with_the_selected_height(self):
        system = self._searched_system([SimpleNamespace(name="a", continue_if_design_unmet=True)])
        ratio = [1.0]
        system.set_ground_heat_exchanger_size = lambda value: ratio.__setitem__(0, value)
        system.solve_system = Mock()
        # Heights below 65% of the maximum exceed the limits; the last bisection step tries one of them.
        system.calculate_building_excess = lambda: 0.65 - ratio[0]
        system.get_nbh_and_td = lambda: (10, 1000.0 * ratio[0], 100.0 * ratio[0])

        system.size_ground_heat_exchangers()

        assert system.excess_temperatures[-2] > 0
        assert system.excess_temperatures[-1] == 0.65 - ratio[0] <= 0
        assert system.borehole_heights[-1] == 100.0 * ratio[0]
        assert system.total_drilling_values[-1] == 1000.0 * ratio[0]
        columns = ["nbh_selections", "excess_temperatures", "nbh_values", "total_drilling_values", "borehole_heights"]
        assert {len(getattr(system, name)) for name in [*columns, "objective_function_values"]} == {12}

        # A design that cannot meet the limits ends with the maximum height.
        system.calculate_building_excess = lambda: 2.0
        with pytest.warns(RuntimeWarning):
            system.size_ground_heat_exchangers()
        assert (system.excess_temperatures[-1], system.borehole_heights[-1]) == (2.0, 100.0)

    def test_hybrid_simulation_reports_cooling_only_buildings(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(path)
        data["simulation_control"]["load_method"] = "hybrid"
        building = data["buildings"]["building1"]
        del building["heating_load_source"]
        cooling = building["cooling_load_source"]
        cooling["column_name"] = "Small"
        for constant_cop in (False, True):
            with self.subTest(constant_cop=constant_cop):
                data["simulation_control"]["constant_cop"] = constant_cop
                if constant_cop:
                    cooling.pop("heat_pump_id")
                    cooling["heat_pump_cop"] = 4.0
                validate_input_data(data)
                system = GHEHPSystem(path, initialization_dict=copy.deepcopy(data))
                system.size_and_simulate()
                with TemporaryDirectory() as tmp_dir:
                    output_path = Path(tmp_dir) / "out.csv"
                    system.create_output(output_path)
                    results = pd.read_csv(output_path)

                assert not results.isna().any().any(), results.columns[results.isna().any()].tolist()
                heating = [column for column in results if "Heating" in column]
                assert heating
                assert (results[heating] == 0).all().all()

    def test_hybrid_load_method_requires_a_network_building(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        data["simulation_control"]["load_method"] = "hybrid"
        network = data["network"]
        network["stations"] = [{"component_id": "ghe1"}]
        network["segments"] = [{**network["segments"][0], "from_component_id": "ghe1", "to_component_id": "ghe1"}]
        network["component_pumps"] = {}
        del network["pumps"]["network_pump_building1"]
        for buildings in (None, {}):
            with self.subTest(buildings=buildings):
                data.pop("buildings", None)
                data.pop("heat_pumps", None)
                if buildings is not None:
                    data["buildings"] = buildings

                (diagnostic,) = validate_input_data(data)
                assert "hybrid load method requires at least one network building" in diagnostic.message
                data["simulation_control"]["load_method"] = "hourly"
                assert validate_input_data(data) == []
                data["simulation_control"]["load_method"] = "hybrid"

    def test_hybrid_load_method_requires_heating_cop_above_one(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        data["simulation_control"].update(load_method="hybrid", constant_cop=True)
        heating = data["buildings"]["building1"]["heating_load_source"]
        heating.pop("heat_pump_id")
        heating["heat_pump_cop"] = 1.0

        (diagnostic,) = validate_input_data(data)
        assert "requires heat_pump_cop above 1 in heating_load_source with the hybrid load method" in diagnostic.message
        data["simulation_control"]["load_method"] = "hourly"
        assert validate_input_data(data) == []

    def test_hybrid_load_method_checks_performance_map_cops(self):
        cases = [
            ("heating", 0.0, "heating heat transfer ratio is 0 at 20.0 °C"),
            ("heating", 1.0, "heating heat transfer ratio is 1 at 20.0 °C"),
            ("heating", 1.2, "heating heat transfer ratio is 1.2 at 20.0 °C"),
            ("cooling", 1.0, "cooling heat transfer ratio is 1 at 20.0 °C"),
            ("cooling", 0.9, "cooling heat transfer ratio is 0.9 at 20.0 °C"),
            ("heating", 0.8, None),
            ("cooling", 1.2, None),
        ]
        for mode, ratio, message in cases:
            with self.subTest(mode=mode, ratio=ratio):
                data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
                data["simulation_control"].update(load_method="hybrid", constant_cop=True)
                data["buildings"]["building1"][f"{mode}_cop_evaluation_temperature_c"] = 20.0
                curve = data["heat_pumps"]["hp1"][f"{mode}_performance"]["heat_transfer_ratio_curve"]
                curve.update(
                    quadratic_coefficient_per_c_squared=0.0, linear_coefficient_per_c=0.0, constant_coefficient=ratio
                )

                diagnostics = validate_input_data(data)

                if message is None:
                    assert diagnostics == []
                else:
                    (diagnostic,) = diagnostics
                    assert f"Building 'building1' uses heat pump 'hp1', whose {message}" in diagnostic.message
                    data["simulation_control"]["load_method"] = "hourly"
                    assert bool(validate_input_data(data)) == (mode != "heating" or ratio != 0)

    def test_hourly_map_checks_the_interior_of_the_temperature_range(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        performance = data["heat_pumps"]["hp1"]["heating_performance"]
        performance.update(minimum_curve_temperature_c=10, maximum_curve_temperature_c=30)
        performance["heat_transfer_ratio_curve"].update(
            quadratic_coefficient_per_c_squared=-0.002, linear_coefficient_per_c=0.08, constant_coefficient=0.3
        )
        for method in ("hourly", "load_aggregation_hourly"):
            data["simulation_control"].update(load_method=method, constant_cop=False)
            (diagnostic,) = validate_input_data(data)
            assert "heating heat transfer ratio is 1.1 at 20" in diagnostic.message
        data["simulation_control"]["constant_cop"] = True
        data["buildings"]["building1"]["heating_cop_evaluation_temperature_c"] = 10
        assert validate_input_data(data) == []

    def test_validation_requires_one_pipe_network_for_source_sink_heat_exchangers(self):
        hx = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json")
        data = load_input_file(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")
        data["source_sink_heat_exchangers"] = hx["source_sink_heat_exchangers"]
        # A two-pipe network is a chain of stations, so the heat exchanger joins at its end.
        network = data["network"]
        network["stations"].append({"component_id": "hx1"})
        last = network["segments"][-1]
        network["segments"].append({**last, "id": "hx_segment", "from_component_id": "ghe3", "to_component_id": "hx1"})

        (diagnostic,) = validate_input_data(data)
        assert "Source/sink heat exchangers require a one_pipe network." in diagnostic.message
        with pytest.raises(ValueError, match="only supports source/sink heat exchangers in one-pipe networks"):
            GHEHPSystem(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json", initialization_dict=data)
        assert validate_input_data(hx) == []

    def test_validation_requires_ground_temperature_model_for_horizontal_piping(self):
        path = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = load_input_file(path)
        del data["soil"]["ground_temperature_model"]

        (diagnostic,) = validate_input_data(data)
        assert "Simulating horizontal piping requires soil.ground_temperature_model." in diagnostic.message
        with pytest.raises(ValueError, match=r"'soil\.ground_temperature_model' block is required"):
            GHEHPSystem(path, initialization_dict=data)
        data["simulation_control"]["horizontal_simulation_considered"] = False
        assert validate_input_data(data) == []

    def test_simulate_1_pipe_1_ghe_1_bldg_district(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        system = GHEHPSystem(f_path_json)
        system.size_and_simulate()
        self.assert_simulation_output_matches_baseline(system, "simulate_1_pipe_1_ghe_1_bldg_district.csv")
        building = system.buildings[0]
        building.calc_energy()
        np.testing.assert_allclose(
            building.mass_bldg_array * system.fluid.cp * (building.t_in - building.t_out),
            building.htg_vals - building.clg_vals - building.power_hp_tot,
            atol=1e-6,
            rtol=0,
        )

    def test_building_excess_uses_only_supplied_eft_limits(self):
        path = self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json"
        data = load_input_file(path)
        inputs = data["buildings"]
        inputs["building1_htg_clg"]["minimum_entering_fluid_temperature_c"] = 0.0
        inputs["building1_dhw"]["maximum_entering_fluid_temperature_c"] = 0.0
        system = GHEHPSystem(path, initialization_dict=data)
        buildings = {building.name: building for building in system.buildings}
        lower = buildings["building1_htg_clg"]
        upper = buildings["building1_dhw"]
        lower.t_in[:] = 2.0
        upper.t_in[:] = -3.0

        assert lower.get_excess_temperature() == -2.0
        assert upper.get_excess_temperature() == -3.0
        assert system.calculate_building_excess() == -2.0

        lower.t_in[0] = -4.0
        assert system.calculate_building_excess() == 4.0
        upper.t_in[-1] = 6.0
        assert system.calculate_building_excess() == 6.0

        lower.min_eft = None
        upper.max_eft = None
        assert system.calculate_building_excess() == 0.0

    def test_optimizer_sizes_selected_field_when_eft_limit_is_slack(self):
        path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = load_input_file(path)
        data["buildings"]["building1"]["maximum_entering_fluid_temperature_c"] = 100.0
        field = data["ground_heat_exchangers"]["ghe1"]
        sizing = load_input_file(self.demos_path / "find_design_near_square_single_u_tube.json")
        design = sizing["ground_heat_exchangers"]["ghe1"]["design"]
        del field["fixed_borefield"]
        field["design"] = design
        field["borefield_layout_constraints"] = {"method": "near_square", "length_m": 10, "borehole_spacing_m": 5}
        # One sizable field leaves the optimizer no direction to search.
        for exhaustive_search in (True, False):
            with self.subTest(exhaustive_search=exhaustive_search):
                data["simulation_control"].update(
                    search_method="nelder_mead", load_method="hybrid", exhaustive_search=exhaustive_search
                )

                system = GHEHPSystem(path, initialization_dict=copy.deepcopy(data))
                system.size_and_simulate()

                minimum_height = design["minimum_active_borehole_length_m"]
                assert system.get_nbh_and_td() == (1, minimum_height, minimum_height)
                assert system.calculate_building_excess() < 0.0

    def test_simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json"
        system = GHEHPSystem(f_path_json)

        system.size_and_simulate()

        building = system.buildings[0]
        assert system.search_method == "simulation_only"
        assert system.load_method == "hourly"
        assert system.num_buildings == 1
        assert system.num_ghx == 1
        assert system.num_timesteps == 8760
        assert set(system.horizontal_by_id) == {"building1_to_ghe1_line", "ghe1_to_building1_line"}
        building_to_ghe = system.horizontal_by_id["building1_to_ghe1_line"]
        ghe_to_building = system.horizontal_by_id["ghe1_to_building1_line"]
        assert isinstance(building_to_ghe, CoupledHorizontalPipe)
        assert building_to_ghe.coupled_pipe is ghe_to_building
        assert ghe_to_building.coupled_pipe is building_to_ghe
        assert np.all(building.htg_vals == 10_000.0)
        assert np.all(building.clg_vals == 10_000.0)
        np.testing.assert_allclose(building.m_flow, np.maximum(building.m_flow_htg, building.m_flow_clg))
        assert np.all(np.isfinite(building.t_in))
        assert np.all(np.isfinite(system.ground_heat_exchangers[0].t_in))
        with TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "medium_constant_load.csv"
            system.create_output(output_path)
            output = pd.read_csv(output_path)
        for horizontal_id in system.horizontal_by_id:
            total_column = f"{horizontal_id}: Total Pressure Loss [Pa]"
            per_length_column = f"{horizontal_id}: Pressure Loss [Pa/m]"
            assert np.all(output[total_column] > 0.0)
            branch_length = system.network_branch_by_horizontal_id[horizontal_id].length
            np.testing.assert_allclose(
                output[per_length_column],
                output[total_column] / branch_length,
                rtol=0.0,
                atol=1e-4,
            )

    def test_simulate_1_pipe_1_ghe_1_hx_1_bldg_district(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.json"
        system = GHEHPSystem(f_path_json)
        system.size_and_simulate()
        self.assert_simulation_output_matches_baseline(system, "simulate_1_pipe_1_ghe_1_hx_1_bldg_district.csv")

    def test_simulate_1_pipe_1_ghe_1_hx_1_bldg_w_loads_district(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_hx_1_bldg_w_loads_district.json"
        system = GHEHPSystem(f_path_json)
        system.size_and_simulate()
        self.assert_simulation_output_matches_baseline(system, "simulate_1_pipe_1_ghe_1_hx_1_bldg_w_loads_district.csv")

    def test_two_pipe_compiler_orients_component_branches(self):
        f_path_json = self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json"
        system = GHEHPSystem(f_path_json)

        for building in system.buildings:
            branch = system.network_branch_by_component[building.ID]
            assert branch.node_a == f"__{building.ID}_supply"
            assert branch.node_b == f"__{building.ID}_return"
        for ghe in system.ground_heat_exchangers:
            branch = system.network_branch_by_component[ghe.ID]
            assert branch.node_a == f"__{ghe.ID}_return"
            assert branch.node_b == f"__{ghe.ID}_supply"

    def test_two_pipe_segments_compile_to_supply_and_return_branches(self):
        system = GHEHPSystem(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")
        segment_ids = {
            segment["id"]
            for segment in load_input_file(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")[
                "network"
            ]["segments"]
        }

        assert {f"{segment_id}_supply" for segment_id in segment_ids} <= set(system.network_graph.branches)
        assert {f"{segment_id}_return" for segment_id in segment_ids} <= set(system.network_graph.branches)

    def test_canonical_non_constant_cop_building_uses_previous_inlet_temperature(self):
        f_path_json = self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json"
        data = json.loads(f_path_json.read_text())
        data["simulation_control"]["constant_cop"] = False
        heat_pump_name = next(iter(data["heat_pumps"]))
        for building_data in data["buildings"].values():
            for load_data in building_data.values():
                if isinstance(load_data, dict) and "file_path" in load_data:
                    load_data["file_path"] = str((f_path_json.parent / load_data["file_path"]).resolve())
                    load_data["heat_pump_id"] = heat_pump_name

        with TemporaryDirectory() as tmp_dir:
            two_pipe_path = Path(tmp_dir) / "two_pipe_non_constant_cop.json"
            two_pipe_path.write_text(json.dumps(data))
            system = GHEHPSystem(two_pipe_path)

        building = system.buildings[0]
        branch = system.network_branch_by_component[building.ID]
        branch.mass_flow = building.calc_mass_flow_rate(building.t_in[0], 0)

        captured = {}

        def capture_r1_r2(t_in, idx_timestep):
            captured["t_in"] = t_in
            captured["idx_timestep"] = idx_timestep
            return 0.0, 0.0

        building.t_in[0] = 12.5
        building.t_in[1] = 99.5
        building.calc_r1_r2 = capture_r1_r2

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        system._append_network_building_equation(
            branch,
            building,
            system.network_node_temp_index[branch.node_a],
            system.network_branch_outlet_index[branch.id],
            2,
            rows,
            rhs,
        )

        assert len(rows) == 1
        assert len(rhs) == 1
        assert captured == {"t_in": 12.5, "idx_timestep": 1}

    def test_heat_pump_curve_limits_apply_to_matrix_load_estimate_and_energy(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]

        building.htg_vals[0] = 1000.0
        building.clg_vals[0] = 0.0
        assert building.calc_r1_r2(0.0, 0) == pytest.approx(building.calc_r1_r2(9.0, 0))
        assert building.calc_r1_r2(36.0, 0) == pytest.approx(building.calc_r1_r2(50.0, 0))

        building.htg_vals[0] = 0.0
        building.clg_vals[0] = 1000.0
        assert building.calc_r1_r2(0.0, 0) == pytest.approx(building.calc_r1_r2(9.0, 0))
        assert building.calc_r1_r2(36.0, 0) == pytest.approx(building.calc_r1_r2(50.0, 0))

        building.min_eft = -100.0
        building.max_eft = 100.0
        building.heating_cop_evaluation_temperature = None
        building.cooling_cop_evaluation_temperature = None
        building.generate_constant_cop_loads(ugt=20.0, beta=0.0)
        expected_default_load = (
            building.hp_htg.heating_ratio(10.0) * building.htg_vals
            - building.hp_clg.cooling_ratio(35.0) * building.clg_vals
        )
        np.testing.assert_allclose(building.loads, expected_default_load)

        building.heating_cop_evaluation_temperature = 0.0
        building.cooling_cop_evaluation_temperature = 50.0
        building.generate_constant_cop_loads(ugt=20.0, beta=0.0)
        expected_load = (
            building.hp_htg.heating_ratio(0.0) * building.htg_vals
            - building.hp_clg.cooling_ratio(50.0) * building.clg_vals
        )
        np.testing.assert_allclose(building.loads, expected_load)

        building.t_in[:3] = [0.0, 20.0, 50.0]
        building.htg_vals[:3] = 1000.0
        building.clg_vals[:3] = 1000.0
        building.calc_energy()
        expected_heating_power = 1000.0 * (1.0 - building.hp_htg.heating_ratio(building.t_in[:3]))
        expected_cooling_power = np.abs(1000.0 * (building.hp_clg.cooling_ratio(building.t_in[:3]) - 1.0))
        np.testing.assert_allclose(building.power_hp_htg[:3], expected_heating_power)
        np.testing.assert_allclose(building.power_hp_clg[:3], expected_cooling_power)
        np.testing.assert_allclose(building.cop_hp_htg[:3], 1000.0 / expected_heating_power)
        np.testing.assert_allclose(building.cop_hp_clg[:3], 1000.0 / expected_cooling_power)

        building.htg_vals[:3] = 0.0
        building.clg_vals[:3] = 0.0
        building.calc_energy()
        np.testing.assert_array_equal(building.cop_hp_htg[:3], 0.0)
        np.testing.assert_array_equal(building.cop_hp_clg[:3], 0.0)

    def test_constant_cop_map_reports_the_power_used_for_ground_loads(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_sink_hx_1_bldg_district.json")
        building = system.buildings[0]
        building.htg_vals[:3] = [1000.0, 1000.0, 0.0]
        building.clg_vals[:3] = [0.0, 500.0, 500.0]
        building.generate_constant_cop_loads(ugt=20.0)
        building.t_in[:3] = [5.0, 20.0, 35.0]
        building.calc_energy()
        np.testing.assert_allclose(building.loads, building.htg_vals - building.clg_vals - building.power_hp_tot)
        assert building.cop_hp_htg[0] == building.cop_hp_htg[1]
        assert building.cop_hp_clg[1] == building.cop_hp_clg[2]

    def test_fixed_heat_pump_cops_are_reported_for_active_modes(self):
        system = GHEHPSystem(self.demos_path / "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json")
        building = system.buildings[0]

        assert building.heating_fixed_cop is not None
        assert building.cooling_fixed_cop is not None
        building.htg_vals[:3] = [0.0, 1000.0, 0.0]
        building.clg_vals[:3] = [0.0, 0.0, 1000.0]
        building.calc_energy()

        np.testing.assert_allclose(building.cop_hp_htg[:3], [0.0, building.heating_fixed_cop, 0.0])
        np.testing.assert_allclose(building.cop_hp_clg[:3], [0.0, 0.0, building.cooling_fixed_cop])

    def test_nonconstant_cop_matrix_terms_scale_with_cooling_load(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        building = system.buildings[0]
        building.htg_vals[0] = 0.0

        building.clg_vals[0] = 1000.0
        matrix_terms_1000_w = building.calc_r1_r2(25.0, 0)
        building.clg_vals[0] = 2000.0
        matrix_terms_2000_w = building.calc_r1_r2(25.0, 0)

        assert matrix_terms_2000_w == pytest.approx(tuple(2.0 * value for value in matrix_terms_1000_w))

    def test_simulation_only_initializes_output_bookkeeping(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = json.loads(f_path_json.read_text())
        data["simulation_control"]["search_method"] = "simulation_only"
        for building_data in data["buildings"].values():
            for load_data in building_data.values():
                if isinstance(load_data, dict) and "file_path" in load_data:
                    load_data["file_path"] = str((f_path_json.parent / load_data["file_path"]).resolve())

        with TemporaryDirectory() as tmp_dir:
            sim_only_path = Path(tmp_dir) / "simulation_only.json"
            sim_only_path.write_text(json.dumps(data))

            system = GHEHPSystem(sim_only_path)

        assert system.nbh_selections == []
        assert system.coordinate_locations == {}
        assert system.total_loads.shape == (8760,)

    def test_fixed_loads_simulation_uses_valid_building_flow_indices(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        data = json.loads(f_path_json.read_text())
        data["simulation_control"]["fixed_loads"] = True
        data["simulation_control"]["constant_cop"] = True
        for building_data in data["buildings"].values():
            for load_data in building_data.values():
                if isinstance(load_data, dict) and "file_path" in load_data:
                    load_data["file_path"] = str((f_path_json.parent / load_data["file_path"]).resolve())

        with TemporaryDirectory() as tmp_dir:
            fixed_loads_path = Path(tmp_dir) / "fixed_loads.json"
            fixed_loads_path.write_text(json.dumps(data))
            system = GHEHPSystem(fixed_loads_path)

        system.size_and_simulate()

        assert system.number_of_simulations == 1
        assert all(building.m_flow[-1] >= 0.0 for building in system.buildings)

    def test_horizontal_piping_schema_rejects_missing_pipe(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        data = json.loads(f_path_json.read_text())
        first_pipe = next(iter(data["horizontal_piping"].values()))
        del first_pipe["pipe"]

        with TemporaryDirectory() as tmp_dir:
            invalid_path = Path(tmp_dir) / "missing_horizontal_pipe.json"
            invalid_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(invalid_path)

    def test_district_schema_requires_explicit_simulation_controls(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        required_controls = (
            "load_method",
            "search_method",
            "constant_cop",
            "exhaustive_search",
            "horizontal_segments",
            "horizontal_simulation_considered",
        )
        for missing_control in required_controls:
            with self.subTest(missing_control=missing_control):
                data = load_input_file(source_path)
                del data["simulation_control"][missing_control]

                with TemporaryDirectory() as tmp_dir:
                    invalid_path = Path(tmp_dir) / "missing_simulation_control.json"
                    invalid_path.write_text(json.dumps(data))
                    with pytest.raises(ValidationError):
                        validate_input_file(invalid_path)

    def test_network_schema_requires_explicit_unlinked_segment_hydraulics(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json"
        for missing_property in ("diameter_m", "surface_roughness_m", "minor_loss_coefficient"):
            with self.subTest(missing_property=missing_property):
                data = load_input_file(source_path)
                del data["network"]["segments"][0][missing_property]

                with TemporaryDirectory() as tmp_dir:
                    invalid_path = Path(tmp_dir) / "missing_segment_hydraulics.json"
                    invalid_path.write_text(json.dumps(data))
                    with pytest.raises(ValidationError):
                        validate_input_file(invalid_path)

    def test_linked_horizontal_segment_rejects_duplicate_hydraulic_geometry(self):
        source_path = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json"
        data = load_input_file(source_path)
        data["network"]["segments"][0]["diameter_m"] = 0.08

        with TemporaryDirectory() as tmp_dir:
            invalid_path = Path(tmp_dir) / "duplicate_horizontal_hydraulics.json"
            invalid_path.write_text(json.dumps(data))
            with pytest.raises(ValidationError):
                validate_input_file(invalid_path)

    def test_horizontal_piping_schema_rejects_vertical_pipe_arrangement(self):
        f_path_json = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json"
        data = json.loads(f_path_json.read_text())
        first_pipe = next(iter(data["horizontal_piping"].values()))
        first_pipe["pipe"]["arrangement"] = "single_u_tube"

        with TemporaryDirectory() as tmp_dir:
            invalid_path = Path(tmp_dir) / "horizontal_pipe_with_vertical_arrangement.json"
            invalid_path.write_text(json.dumps(data))

            with pytest.raises(ValidationError):
                validate_input_file(invalid_path)

    def test_horizontal_segments_must_be_a_positive_integer(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        for horizontal_segments in (0, -1, 1.5, True):
            with self.subTest(horizontal_segments=horizontal_segments):
                data = json.loads(f_path_json.read_text())
                data["simulation_control"]["horizontal_segments"] = horizontal_segments

                with TemporaryDirectory() as tmp_dir:
                    invalid_path = Path(tmp_dir) / "invalid_horizontal_segments.json"
                    invalid_path.write_text(json.dumps(data))

                    with pytest.raises(ValidationError):
                        validate_input_file(invalid_path)
                    with pytest.raises(ValueError, match="horizontal_segments must be a positive integer"):
                        GHEHPSystem(invalid_path)

    def test_coupled_horizontal_pipe_requires_complete_coupling_fields(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        for missing_field in ("coupled_to_id", "spacing_m"):
            with self.subTest(missing_field=missing_field):
                data = load_input_file(f_path_json)
                del data["horizontal_piping"]["horiz_supply_line"][missing_field]

                with TemporaryDirectory() as tmp_dir:
                    invalid_path = Path(tmp_dir) / "incomplete_coupled_pipe.json"
                    invalid_path.write_text(json.dumps(data))

                    with pytest.raises(ValidationError):
                        validate_input_file(invalid_path)

    def test_coupled_horizontal_network_assigns_each_model_to_a_branch(self):
        f_path_json = self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY_horizontal.json"
        validate_input_file(f_path_json)
        system = GHEHPSystem(f_path_json)

        assert system.network_branch_by_horizontal_id["horiz_supply_line"].id == "network_segment_9"
        assert system.network_branch_by_horizontal_id["horiz_return_line"].id == "network_segment_6"

    def test_invalid_horizontal_connections_fail_input_validation(self):
        demo = self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json"
        for key, value, diagnostic in (
            ("coupled_to_id", "missing", "coupled_to_id"),
            ("coupled_to_id", "building1_to_ghe1_line", "itself"),
            ("spacing_m", 0.75, "matching properties"),
        ):
            with self.subTest(key=key, value=value):
                data = load_input_file(demo)
                data["horizontal_piping"]["building1_to_ghe1_line"][key] = value
                assert diagnostic in str(validate_input_data(data))
                with pytest.raises(ValueError, match=diagnostic):
                    GHEHPSystem(Path(), initialization_dict=data)

        data = load_input_file(demo)
        pipe = data["horizontal_piping"]["building1_to_ghe1_line"]["pipe"]
        pipe["outer_diameter_m"] = pipe["inner_diameter_m"]
        assert "inner_diameter_m below outer_diameter_m" in str(validate_input_data(data))

    def test_reused_horizontal_model_is_valid_for_hydraulics_only(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json")
        first, second = data["network"]["segments"]
        second["thermal_model_id"] = first["thermal_model_id"]
        assert "more than one branch" in str(validate_input_data(data))
        data["simulation_control"]["horizontal_simulation_considered"] = False
        assert validate_input_data(data) == []
        system = GHEHPSystem(Path(), initialization_dict=data)
        assert not system.network_branch_by_horizontal_id
        diameter = data["horizontal_piping"][first["thermal_model_id"]]["pipe"]["inner_diameter_m"]
        assert all(system.network_graph.branches[s["id"]].diameter == diameter for s in (first, second))

    def test_district_preserves_case_distinct_station_ids(self):
        data = load_input_file(self.demos_path / "simulate_1_pipe_3_ghe_6_bldg_district_HOURLY.json")
        first, second, *_ = data["buildings"]
        renamed = first.upper()
        data = json.loads(json.dumps(data).replace(f'"{second}"', f'"{renamed}"'))
        assert validate_input_data(data) == []
        system = GHEHPSystem(Path(), initialization_dict=data)
        assert system.component_by_id[first] is not system.component_by_id[renamed]
        assert [c.name for c in system.components] == [s["component_id"] for s in data["network"]["stations"]]

    def test_coordinate_history_preserves_field_named_name(self):
        system = GHEHPSystem(self.demos_path / "simulate_1_pipe_1_ghe_1_bldg_district.json")
        field = system.ground_heat_exchangers[0]
        system.append_new_coordinates("first")
        assert system.coordinate_locations[0] == {"name": "first", field.name: field.borefield_coordinates}
        field.name = "name"
        system.append_new_coordinates("second")
        assert system.coordinate_locations[1] == {"__iteration_name": "second", "name": field.borefield_coordinates}
