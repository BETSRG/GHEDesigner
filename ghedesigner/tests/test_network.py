from __future__ import annotations

from itertools import pairwise
from math import pi
from typing import Any

import pytest

from ghedesigner.network import (
    BranchType,
    HydraulicType,
    NetworkBranch,
    NetworkGraph,
    NetworkNode,
    PumpModel,
    compile_network,
    validate_network_data,
)


def test_closed_exchanger_bypass_preserves_full_device_pressure_drop() -> None:
    branches = {
        "main": NetworkBranch("main", BranchType.PIPE, "a", "b", reference_mass_flow=1.0, reference_pressure_drop=8000),
        "hx": NetworkBranch(
            "hx",
            BranchType.SOURCE_SINK_HEAT_EXCHANGER,
            "b",
            "c",
            component_id="hx",
            reference_mass_flow=1.0,
            reference_pressure_drop=20000,
        ),
        "bypass": NetworkBranch("bypass", BranchType.BYPASS, "b", "c"),
        "pump": NetworkBranch("pump", BranchType.PUMP, "c", "a", hydraulic_type=HydraulicType.PUMP, pump_id="pump"),
    }
    graph = NetworkGraph({node: NetworkNode(node) for node in "abc"}, branches, {"pump": PumpModel("pump", 0.5)})
    graph.solve_hydraulics(1000, 0.001, {"main": 1, "hx": 1, "bypass": 0, "pump": 1})
    assert branches["hx"].pressure_difference == pytest.approx(20000)
    assert branches["pump"].pump_power == pytest.approx(56.0)


@pytest.mark.parametrize("reynolds", [-500.0, 0.0, 500.0, 1000.0, pytest.param(0.1, id="near-zero-flow")])
def test_laminar_pipe_pressure_drop_matches_poiseuille(reynolds: float) -> None:
    pipe = NetworkBranch("pipe", BranchType.PIPE, "a", "b", length=100, diameter=0.05)
    viscosity, density = 0.001, 1000.0
    flow = reynolds * pi * pipe.diameter * viscosity / 4
    expected = 128 * viscosity * pipe.length * (flow / density) / (pi * pipe.diameter**4)
    assert pipe.passive_pressure_drop(flow, density, viscosity) == pytest.approx(expected)


@pytest.mark.parametrize(("equipment_loss", "expected_power"), [(5000.0, 0.0), (12000.0, 8.0)])
def test_favorable_tap_pressure_offsets_building_equipment_loss(equipment_loss: float, expected_power: float) -> None:
    branches = {
        "main": NetworkBranch("main", BranchType.PIPE, "a", "b", reference_mass_flow=1, reference_pressure_drop=8000),
        "building": NetworkBranch(
            "building", BranchType.BUILDING, "a", "b", hydraulic_type=HydraulicType.CONTROLLED_FLOW, pump_id="local"
        ),
        "loop": NetworkBranch("loop", BranchType.PUMP, "b", "a", hydraulic_type=HydraulicType.PUMP, pump_id="loop"),
    }
    pumps = {name: PumpModel(name, 0.5) for name in ("local", "loop")}
    graph = NetworkGraph({node: NetworkNode(node) for node in "ab"}, branches, pumps)
    graph.solve_hydraulics(1000, 0.001, {"main": 1, "building": 1, "loop": 2}, {"building": equipment_loss})
    assert branches["building"].pump_power == pytest.approx(expected_power)


def test_mass_flow_driven_solver_uses_continuity_then_postprocesses_pressure() -> None:
    nodes = {node_id: NetworkNode(node_id) for node_id in ("a", "b", "c")}
    branches = {
        "load": NetworkBranch(
            "load",
            BranchType.BUILDING,
            "a",
            "b",
            reference_mass_flow=1.0,
            reference_pressure_drop=1000.0,
        ),
        "pipe": NetworkBranch(
            "pipe",
            BranchType.PIPE,
            "b",
            "c",
            reference_mass_flow=1.0,
            reference_pressure_drop=2000.0,
        ),
        "ghe": NetworkBranch(
            "ghe",
            BranchType.GROUND_HEAT_EXCHANGER,
            "c",
            "a",
            reference_mass_flow=1.0,
            reference_pressure_drop=3000.0,
        ),
    }
    graph = NetworkGraph(nodes, branches, {})

    solution = graph.solve_hydraulics(
        1000.0,
        0.001,
        controlled_flows={"load": 2.0, "ghe": 2.0},
    )

    assert solution.branch_flows == pytest.approx({"load": 2.0, "pipe": 2.0, "ghe": 2.0})
    assert solution.node_pressures["b"] != solution.node_pressures["c"]


def test_mass_flow_driven_solver_requires_a_controller_for_each_cycle() -> None:
    nodes = {node_id: NetworkNode(node_id) for node_id in ("a", "b", "c")}
    branches = {
        branch_id: NetworkBranch(
            branch_id,
            BranchType.PIPE,
            node_a,
            node_b,
            reference_mass_flow=1.0,
            reference_pressure_drop=1000.0,
        )
        for branch_id, node_a, node_b in (
            ("ab", "a", "b"),
            ("bc", "b", "c"),
            ("ca", "c", "a"),
        )
    }
    graph = NetworkGraph(nodes, branches, {})

    with pytest.raises(ValueError, match=r"add 1 independent prescribed-flow controller"):
        graph.solve_hydraulics(1000.0, 0.001)

    solution = graph.solve_hydraulics(1000.0, 0.001, controlled_flows={"ab": 0.5})
    assert solution.branch_flows == pytest.approx({"ab": 0.5, "bc": 0.5, "ca": 0.5})


@pytest.mark.parametrize(("far_flow", "near_drop"), [(1.0, 0.0), (1.0, 20_000.0), (0.0, 0.0)])
def test_two_pipe_pump_head_serves_most_resistive_active_field(far_flow: float, near_drop: float) -> None:
    stations = ["far", "near", "building"]
    data = {
        "type": "two_pipe",
        "stations": [{"component_id": name} for name in stations],
        "segments": [
            {
                "id": f"{start}_main",
                "from_component_id": start,
                "to_component_id": end,
                "length_m": 10.0,
                "diameter_m": 0.05,
                "surface_roughness_m": 1e-6,
                "minor_loss_coefficient": 0.0,
            }
            for start, end in pairwise(stations)
        ],
        "component_pumps": {"building": "pump"},
        "pumps": {"pump": {"wire_to_water_efficiency_fraction": 0.5}},
    }
    graph = compile_network(
        data,
        {
            "far": BranchType.GROUND_HEAT_EXCHANGER,
            "near": BranchType.GROUND_HEAT_EXCHANGER,
            "building": BranchType.BUILDING,
        },
        {
            "ground_heat_exchangers": {
                "near": {
                    "hydraulics": {
                        "type": "passive",
                        "reference_mass_flow_rate_kg_per_s": 1.0,
                        "reference_pressure_drop_pa": near_drop,
                    }
                }
            }
        },
    )
    flow = far_flow + 1.0
    graph.solve_hydraulics(1000.0, 0.001, {"__far_device": far_flow, "__near_device": 1.0, "__building_device": flow})
    near_pipes = 2 * graph.branches["near_main_supply"].passive_pressure_drop(flow, 1000.0, 0.001)
    far_pipes = 2 * graph.branches["far_main_supply"].passive_pressure_drop(far_flow, 1000.0, 0.001)
    expected_head = near_pipes + max(far_pipes, near_drop)
    assert graph.branches["__building_device"].pump_power == pytest.approx(flow * expected_head / (1000.0 * 0.5))


def test_compact_one_pipe_generates_zero_loss_station_bypasses() -> None:
    pump = {
        "wire_to_water_efficiency_fraction": 0.7,
    }
    network_data = {
        "type": "one_pipe",
        "stations": [{"component_id": "building_1"}, {"component_id": "ghe_1"}],
        "segments": [
            {
                "id": "segment_1",
                "from_component_id": "building_1",
                "to_component_id": "ghe_1",
                "length_m": 10.0,
                "diameter_m": 0.1,
                "surface_roughness_m": 1.0e-6,
                "minor_loss_coefficient": 0.0,
            },
            {
                "id": "segment_2",
                "from_component_id": "ghe_1",
                "to_component_id": "building_1",
                "length_m": 10.0,
                "diameter_m": 0.1,
                "surface_roughness_m": 1.0e-6,
                "minor_loss_coefficient": 0.0,
            },
        ],
        "pumps": {"building_pump": pump, "distribution_pump": pump},
        "component_pumps": {"building_1": "building_pump"},
        "distribution_pump": {"type": "pump", "pump_id": "distribution_pump"},
        "mass_flow_control": {
            "distribution_flow_multiplier": 1.5,
            "minimum_distribution_mass_flow_rate_kg_per_s": 0.1,
        },
    }
    component_data: dict[str, Any] = {
        "buildings": {"building_1": {}},
        "ground_heat_exchangers": {"ghe_1": {"circulation_pump": {"reference_pressure_drop_pa": 50_000.0}}},
    }

    graph = compile_network(
        network_data,
        {"building_1": BranchType.BUILDING, "ghe_1": BranchType.GROUND_HEAT_EXCHANGER},
        component_data,
    )

    bypasses = [branch for branch in graph.branches.values() if branch.branch_type == BranchType.BYPASS]
    assert len(bypasses) == 2
    assert all(branch.reference_mass_flow is None for branch in bypasses)
    assert all(branch.reference_pressure_drop is None for branch in bypasses)
    assert all(branch.passive_pressure_drop(1.0, 1000.0, 0.001) == 0.0 for branch in bypasses)
    assert graph.branches["__ghe_1_device"].passive_pressure_drop(1.0, 1000.0, 0.001) == 0.0


def test_linked_horizontal_model_supplies_segment_hydraulic_geometry() -> None:
    pump = {"wire_to_water_efficiency_fraction": 0.7}
    network_data = {
        "type": "one_pipe",
        "stations": [{"component_id": "building_1"}, {"component_id": "ghe_1"}],
        "segments": [
            {
                "id": "horizontal_segment",
                "from_component_id": "building_1",
                "to_component_id": "ghe_1",
                "length_m": 100.0,
                "minor_loss_coefficient": 0.0,
                "thermal_model_id": "horizontal_1",
            },
            {
                "id": "return_segment",
                "from_component_id": "ghe_1",
                "to_component_id": "building_1",
                "length_m": 100.0,
                "diameter_m": 0.1,
                "surface_roughness_m": 1.0e-6,
                "minor_loss_coefficient": 0.0,
            },
        ],
        "pumps": {"building_pump": pump, "distribution_pump": pump},
        "component_pumps": {"building_1": "building_pump"},
        "distribution_pump": {"type": "pump", "pump_id": "distribution_pump"},
        "mass_flow_control": {
            "distribution_flow_multiplier": 1.5,
            "minimum_distribution_mass_flow_rate_kg_per_s": 0.1,
        },
    }
    component_data: dict[str, Any] = {
        "buildings": {"building_1": {}},
        "ground_heat_exchangers": {"ghe_1": {}},
        "horizontal_piping": {
            "horizontal_1": {
                "pipe": {
                    "inner_diameter_m": 0.08,
                    "surface_roughness_m": 2.0e-6,
                }
            }
        },
    }

    graph = compile_network(
        network_data,
        {"building_1": BranchType.BUILDING, "ghe_1": BranchType.GROUND_HEAT_EXCHANGER},
        component_data,
    )
    horizontal_branch = graph.branches["horizontal_segment"]
    original_loss = horizontal_branch.passive_pressure_drop(1.0, 1000.0, 0.001)

    component_data["horizontal_piping"]["horizontal_1"]["pipe"]["inner_diameter_m"] = 0.04
    smaller_graph = compile_network(
        network_data,
        {"building_1": BranchType.BUILDING, "ghe_1": BranchType.GROUND_HEAT_EXCHANGER},
        component_data,
    )
    smaller_branch = smaller_graph.branches["horizontal_segment"]

    assert horizontal_branch.diameter == 0.08
    assert horizontal_branch.roughness == 2.0e-6
    assert smaller_branch.diameter == 0.04
    assert smaller_branch.passive_pressure_drop(1.0, 1000.0, 0.001) > original_loss


def test_semantic_validation_rejects_duplicate_ghe_pressure_loss() -> None:
    data = {
        "network": {"type": "one_pipe"},
        "ground_heat_exchangers": {
            "ghe_1": {
                "circulation_pump": {"reference_pressure_drop_pa": 50_000.0},
                "hydraulics": {
                    "type": "passive",
                    "reference_mass_flow_rate_kg_per_s": 1.0,
                    "reference_pressure_drop_pa": 10_000.0,
                },
            }
        },
    }

    with pytest.raises(ValueError, match="cannot define both component hydraulic loss"):
        validate_network_data(data)


def test_semantic_validation_requires_ghe_circulation_pumps_for_one_pipe() -> None:
    data = {
        "network": {"type": "one_pipe"},
        "ground_heat_exchangers": {
            "ghe_1": {"circulation_pump": {"reference_pressure_drop_pa": 50_000.0}},
            "ghe_2": {},
        },
    }

    with pytest.raises(
        ValueError,
        match=r"one_pipe network requires 'circulation_pump'.*missing for: ghe_2",
    ):
        validate_network_data(data)
