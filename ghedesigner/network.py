from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isclose, log10, pi
from typing import Any

import numpy as np

FLOW_TOLERANCE = 1.0e-9
MASS_BALANCE_TOLERANCE = 1.0e-4
LAMINAR_REYNOLDS_NUMBER = 2300.0
MINIMUM_TWO_PIPE_STATIONS = 2


class NetworkType(StrEnum):
    ONE_PIPE = "one_pipe"
    TWO_PIPE = "two_pipe"


class BranchType(StrEnum):
    PIPE = "pipe"
    BUILDING = "building"
    GROUND_HEAT_EXCHANGER = "ground_heat_exchanger"
    SOURCE_SINK_HEAT_EXCHANGER = "source_sink_heat_exchanger"
    PUMP = "pump"
    BYPASS = "bypass"


class HydraulicType(StrEnum):
    PASSIVE = "passive"
    CONTROLLED_FLOW = "controlled_flow"
    PUMP = "pump"


@dataclass(frozen=True)
class PumpModel:
    id: str
    wire_to_water_efficiency: float


@dataclass
class NetworkNode:
    id: str
    branch_ids: list[str] = field(default_factory=list)
    temperature: float = 0.0


@dataclass
class NetworkBranch:
    id: str
    branch_type: BranchType
    node_a: str
    node_b: str
    component_id: str | None = None
    hydraulic_type: HydraulicType = HydraulicType.PASSIVE
    length: float = 0.0
    diameter: float = 0.0
    roughness: float = 1.0e-6
    minor_loss_coefficient: float = 0.0
    reference_mass_flow: float | None = None
    reference_pressure_drop: float | None = None
    pump_id: str | None = None
    thermal_model_id: str | None = None
    mass_flow: float = 0.0
    pressure_difference: float = 0.0
    pump_power: float = 0.0

    def passive_pressure_drop(self, mass_flow: float, density: float, dynamic_viscosity: float) -> float:
        """Return signed pressure drop from node A to node B."""
        if abs(mass_flow) <= FLOW_TOLERANCE:
            return 0.0

        if self.reference_mass_flow is not None and self.reference_pressure_drop is not None:
            ratio = abs(mass_flow) / self.reference_mass_flow
            return np.sign(mass_flow) * self.reference_pressure_drop * ratio**2

        if self.branch_type == BranchType.BYPASS or self.component_id is not None:
            return 0.0

        if self.length <= 0.0 or self.diameter <= 0.0:
            raise ValueError(f"Passive branch '{self.id}' requires positive length and diameter.")

        area = pi * self.diameter**2 / 4.0
        velocity = abs(mass_flow) / (density * area)
        reynolds_number = density * velocity * self.diameter / dynamic_viscosity
        relative_roughness = self.roughness / self.diameter
        if reynolds_number < LAMINAR_REYNOLDS_NUMBER:
            friction_factor = 64.0 / reynolds_number
        else:
            friction_factor = 1.0 / (-1.8 * log10((relative_roughness / 3.7) ** 1.11 + 6.9 / reynolds_number)) ** 2
        loss_coefficient = friction_factor * self.length / self.diameter + self.minor_loss_coefficient
        pressure_drop = loss_coefficient * density * velocity**2 / 2.0
        return float(np.sign(mass_flow) * pressure_drop)


@dataclass
class HydraulicSolution:
    node_pressures: dict[str, float]
    branch_flows: dict[str, float]


@dataclass
class NetworkGraph:
    nodes: dict[str, NetworkNode]
    branches: dict[str, NetworkBranch]
    pumps: dict[str, PumpModel]
    two_pipe_segments: list[tuple[NetworkBranch, NetworkBranch]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for branch in self.branches.values():
            if branch.node_a in self.nodes:
                self.nodes[branch.node_a].branch_ids.append(branch.id)
            if branch.node_b in self.nodes:
                self.nodes[branch.node_b].branch_ids.append(branch.id)

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("Network must contain at least one node.")
        if not self.branches:
            raise ValueError("Network must contain at least one branch.")

        for branch in self.branches.values():
            if branch.node_a not in self.nodes:
                raise ValueError(f"Branch '{branch.id}' references missing node '{branch.node_a}'.")
            if branch.node_b not in self.nodes:
                raise ValueError(f"Branch '{branch.id}' references missing node '{branch.node_b}'.")
            if branch.node_a == branch.node_b:
                raise ValueError(f"Branch '{branch.id}' cannot connect a node to itself.")
            if (
                branch.hydraulic_type in (HydraulicType.PUMP, HydraulicType.CONTROLLED_FLOW)
                and branch.pump_id not in self.pumps
            ):
                raise ValueError(f"Branch '{branch.id}' requires a valid pump reference.")
            if branch.hydraulic_type == HydraulicType.PASSIVE:
                has_reference_curve = (
                    branch.reference_mass_flow is not None and branch.reference_pressure_drop is not None
                )
                has_pipe_geometry = branch.length > 0.0 and branch.diameter > 0.0
                is_zero_loss_component = branch.branch_type == BranchType.BYPASS or branch.component_id is not None
                if not is_zero_loss_component and not (has_reference_curve or has_pipe_geometry):
                    raise ValueError(
                        f"Passive branch '{branch.id}' requires pipe geometry or a reference design point."
                    )
        for pump in self.pumps.values():
            if not 0.0 < pump.wire_to_water_efficiency <= 1.0:
                raise ValueError(f"Pump '{pump.id}' wire-to-water efficiency must be in (0, 1].")

        referenced_pumps = {branch.pump_id for branch in self.branches.values() if branch.pump_id is not None}
        unused_pumps = sorted(set(self.pumps) - referenced_pumps)
        if unused_pumps:
            raise ValueError(f"Network contains unused pumps: {', '.join(unused_pumps)}.")

        pending = [next(iter(self.nodes))]
        visited: set[str] = set()
        while pending:
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            for branch_id in self.nodes[node_id].branch_ids:
                branch = self.branches[branch_id]
                pending.append(branch.node_b if branch.node_a == node_id else branch.node_a)
        if visited != set(self.nodes):
            missing = ", ".join(sorted(set(self.nodes) - visited))
            raise ValueError(f"Network must be connected; unreachable nodes: {missing}.")

    def solve_hydraulics(
        self,
        density: float,
        dynamic_viscosity: float,
        controlled_flows: dict[str, float] | None = None,
        equipment_losses: dict[str, float] | None = None,
    ) -> HydraulicSolution:
        """Solve continuity from prescribed flow and post-process pressure."""
        return self._solve_mass_flow_driven(
            density=density,
            dynamic_viscosity=dynamic_viscosity,
            prescribed_flows=controlled_flows,
            equipment_losses=equipment_losses,
        )

    def _solve_mass_flow_driven(
        self,
        density: float,
        dynamic_viscosity: float,
        prescribed_flows: dict[str, float] | None = None,
        equipment_losses: dict[str, float] | None = None,
    ) -> HydraulicSolution:
        """Solve continuity from prescribed flows, then post-process pressure.

        Pressure never participates in the flow solution. Cyclic networks must
        prescribe enough independent branch flows to make continuity unique.
        """
        self.validate()
        prescribed_flows = prescribed_flows or {}
        equipment_losses = equipment_losses or {}
        unknown_prescribed = sorted(set(prescribed_flows) - set(self.branches))
        if unknown_prescribed:
            raise ValueError(f"Prescribed flows reference unknown branches: {', '.join(unknown_prescribed)}.")

        reference_node = next(iter(self.nodes))
        balance_nodes = [node_id for node_id in self.nodes if node_id != reference_node]
        unknown_branches = [branch for branch in self.branches.values() if branch.id not in prescribed_flows]
        incidence = np.zeros((len(balance_nodes), len(unknown_branches)), dtype=float)
        rhs = np.zeros(len(balance_nodes), dtype=float)
        node_index = {node_id: index for index, node_id in enumerate(balance_nodes)}

        for branch in self.branches.values():
            if branch.id in prescribed_flows:
                branch_flow = float(prescribed_flows[branch.id])
                if branch.node_a != reference_node:
                    rhs[node_index[branch.node_a]] += branch_flow
                if branch.node_b != reference_node:
                    rhs[node_index[branch.node_b]] -= branch_flow

        for column, branch in enumerate(unknown_branches):
            if branch.node_a != reference_node:
                incidence[node_index[branch.node_a], column] = -1.0
            if branch.node_b != reference_node:
                incidence[node_index[branch.node_b], column] = 1.0

        if unknown_branches:
            solved_flows, _, rank, _ = np.linalg.lstsq(incidence, rhs, rcond=None)
            if rank != len(unknown_branches):
                cycle_count = len(unknown_branches) - rank
                raise ValueError(
                    "Prescribed-flow network is underconstrained; add "
                    f"{cycle_count} independent prescribed-flow controller(s)."
                )
            continuity_residual = float(np.linalg.norm(incidence @ solved_flows - rhs, ord=np.inf))
            if continuity_residual > MASS_BALANCE_TOLERANCE:
                raise ValueError(
                    "Prescribed branch flows are inconsistent with network continuity "
                    f"(mass residual {continuity_residual:.3g} kg/s)."
                )
        else:
            solved_flows = np.empty(0, dtype=float)

        branch_flows = {branch_id: float(value) for branch_id, value in prescribed_flows.items()}
        branch_flows.update({branch.id: float(solved_flows[index]) for index, branch in enumerate(unknown_branches)})

        if self.two_pipe_segments:
            node_pressures = self._two_pipe_pressures(branch_flows, density, dynamic_viscosity)
        else:
            node_pressures = self._recover_pressures(
                branch_flows, density, dynamic_viscosity, reference_node, node_index
            )

        for branch in self.branches.values():
            branch.mass_flow = branch_flows[branch.id]
            branch.pressure_difference = node_pressures[branch.node_a] - node_pressures[branch.node_b]
            branch.pump_power = 0.0
            if branch.pump_id is None:
                continue
            pump = self.pumps[branch.pump_id]
            flow_direction = float(np.sign(branch.mass_flow))
            # The pump also overcomes equipment in series between the station taps.
            required_pressure_rise = max(
                0.0, equipment_losses.get(branch.id, 0.0) - flow_direction * branch.pressure_difference
            )
            hydraulic_power = abs(branch.mass_flow) * required_pressure_rise / density
            branch.pump_power = hydraulic_power / pump.wire_to_water_efficiency

        return HydraulicSolution(node_pressures, branch_flows)

    def _two_pipe_pressures(
        self, branch_flows: dict[str, float], density: float, dynamic_viscosity: float
    ) -> dict[str, float]:
        """Recover main pressures for the prescribed GHE flow split, assuming balanced field branches."""
        first_supply, first_return = self.two_pipe_segments[0]
        supply_pressures = {first_supply.node_a: 0.0}
        return_pressures = {first_return.node_b: 0.0}
        for supply, return_pipe in self.two_pipe_segments:
            supply_drop = supply.passive_pressure_drop(branch_flows[supply.id], density, dynamic_viscosity)
            return_drop = return_pipe.passive_pressure_drop(branch_flows[return_pipe.id], density, dynamic_viscosity)
            supply_pressures[supply.node_b] = supply_pressures[supply.node_a] - supply_drop
            return_pressures[return_pipe.node_a] = return_pressures[return_pipe.node_b] + return_drop

        # Each active GHE flows from return to supply. The limiting field sets
        # the minimum return-main pressure; balancing takes up excess head at the others.
        return_offset = max(
            (
                supply_pressures[ghe.node_b]
                + ghe.passive_pressure_drop(branch_flows[ghe.id], density, dynamic_viscosity)
                - return_pressures[ghe.node_a]
                for ghe in self.branches.values()
                if ghe.branch_type == BranchType.GROUND_HEAT_EXCHANGER and branch_flows[ghe.id] > FLOW_TOLERANCE
            ),
            default=0.0,
        )
        return supply_pressures | {node: pressure + return_offset for node, pressure in return_pressures.items()}

    def _recover_pressures(
        self,
        branch_flows: dict[str, float],
        density: float,
        dynamic_viscosity: float,
        reference_node: str,
        pressure_index: dict[str, int],
    ) -> dict[str, float]:
        pressure_matrix_rows: list[np.ndarray] = []
        pressure_rhs: list[float] = []
        active_passive_devices = {
            (branch.node_a, branch.node_b)
            for branch in self.branches.values()
            if branch.component_id is not None
            and branch.hydraulic_type == HydraulicType.PASSIVE
            and abs(branch_flows[branch.id]) > FLOW_TOLERANCE
        }
        for branch in self.branches.values():
            if branch.hydraulic_type != HydraulicType.PASSIVE:
                continue
            # The flowing device sets the station drop. Its closed bypass can sustain that pressure difference.
            if (
                branch.branch_type == BranchType.BYPASS
                and abs(branch_flows[branch.id]) <= FLOW_TOLERANCE
                and (branch.node_a, branch.node_b) in active_passive_devices
            ):
                continue
            row = np.zeros(len(pressure_index), dtype=float)
            if branch.node_a != reference_node:
                row[pressure_index[branch.node_a]] = 1.0
            if branch.node_b != reference_node:
                row[pressure_index[branch.node_b]] = -1.0
            try:
                pressure_drop = branch.passive_pressure_drop(branch_flows[branch.id], density, dynamic_viscosity)
            except ValueError:
                # A prescribed component without its own loss model still
                # participates in flow routing but not pressure recovery.
                continue
            pressure_matrix_rows.append(row)
            pressure_rhs.append(pressure_drop)

        node_pressures = {reference_node: 0.0}
        if pressure_matrix_rows:
            pressure_matrix = np.asarray(pressure_matrix_rows, dtype=float)
            pressure_values, _, _, _ = np.linalg.lstsq(
                pressure_matrix,
                np.asarray(pressure_rhs, dtype=float),
                rcond=None,
            )
            node_pressures.update({node_id: float(pressure_values[index]) for node_id, index in pressure_index.items()})
        else:
            node_pressures.update(dict.fromkeys(pressure_index, 0.0))

        return node_pressures

    def incoming_branches(self, node_id: str, tolerance: float = FLOW_TOLERANCE) -> list[NetworkBranch]:
        incoming: list[NetworkBranch] = []
        for branch_id in self.nodes[node_id].branch_ids:
            branch = self.branches[branch_id]
            enters_at_b = branch.mass_flow > tolerance and branch.node_b == node_id
            enters_at_a = branch.mass_flow < -tolerance and branch.node_a == node_id
            if enters_at_a or enters_at_b:
                incoming.append(branch)
        return incoming

    def outgoing_branches(self, node_id: str, tolerance: float = FLOW_TOLERANCE) -> list[NetworkBranch]:
        outgoing: list[NetworkBranch] = []
        for branch_id in self.nodes[node_id].branch_ids:
            branch = self.branches[branch_id]
            leaves_at_a = branch.mass_flow > tolerance and branch.node_a == node_id
            leaves_at_b = branch.mass_flow < -tolerance and branch.node_b == node_id
            if leaves_at_a or leaves_at_b:
                outgoing.append(branch)
        return outgoing


def _component_type(component_id: str, component_types: dict[str, BranchType]) -> BranchType:
    try:
        return component_types[component_id]
    except KeyError as error:
        raise ValueError(f"Network references unknown component '{component_id}'.") from error


def _pump_models(network_data: dict[str, Any]) -> dict[str, PumpModel]:
    pumps: dict[str, PumpModel] = {}
    for pump_id, pump_data in network_data.get("pumps", {}).items():
        pumps[pump_id] = PumpModel(
            id=pump_id,
            wire_to_water_efficiency=float(pump_data["wire_to_water_efficiency_fraction"]),
        )
    return pumps


def _hydraulic_fields(branch_data: dict[str, Any]) -> dict[str, Any]:
    hydraulic_data = branch_data.get("hydraulics", {"type": "passive"})
    return {
        "hydraulic_type": HydraulicType(hydraulic_data["type"]),
        "reference_mass_flow": hydraulic_data.get("reference_mass_flow_rate_kg_per_s"),
        "reference_pressure_drop": hydraulic_data.get("reference_pressure_drop_pa"),
        "pump_id": hydraulic_data.get("pump_id"),
    }


def compile_network(
    network_data: dict[str, Any],
    component_types: dict[str, BranchType],
    component_data: dict[str, Any] | None = None,
) -> NetworkGraph:
    """Compile a one- or two-pipe public input into the internal network graph."""
    network_type = NetworkType(network_data["type"])
    return _compile_compact_network(network_data, component_types, network_type, component_data or {})


def _compile_compact_network(
    network_data: dict[str, Any],
    component_types: dict[str, BranchType],
    network_type: NetworkType,
    component_data: dict[str, Any],
) -> NetworkGraph:
    station_ids = [station["component_id"] for station in network_data["stations"]]
    if network_type == NetworkType.TWO_PIPE and len(station_ids) < MINIMUM_TWO_PIPE_STATIONS:
        raise ValueError("A compact two_pipe network requires at least two stations.")
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("Compact network stations must reference each component exactly once.")
    for component_id in station_ids:
        _component_type(component_id, component_types)

    building_ids = {
        component_id for component_id in station_ids if component_types[component_id] == BranchType.BUILDING
    }
    actual_pump_ids = set(network_data.get("component_pumps", {}))
    if actual_pump_ids != building_ids:
        raise ValueError(
            f"Compact network 'component_pumps' keys must match {sorted(building_ids)}; "
            f"received {sorted(actual_pump_ids)}."
        )

    collection_by_type = {
        BranchType.BUILDING: "buildings",
        BranchType.GROUND_HEAT_EXCHANGER: "ground_heat_exchangers",
        BranchType.SOURCE_SINK_HEAT_EXCHANGER: "source_sink_heat_exchangers",
    }

    def component_hydraulic_fields(component_id: str) -> dict[str, Any]:
        branch_type = component_types[component_id]
        if branch_type == BranchType.BUILDING:
            return {
                "hydraulic_type": HydraulicType.CONTROLLED_FLOW,
                "pump_id": network_data["component_pumps"][component_id],
            }
        component = component_data.get(collection_by_type[branch_type], {}).get(component_id, {})
        hydraulics = component.get("hydraulics", {"type": "passive"})
        if hydraulics.get("type", "passive") != HydraulicType.PASSIVE:
            raise ValueError(f"Compact network component '{component_id}' must use passive component-owned hydraulics.")
        return {
            "hydraulic_type": HydraulicType.PASSIVE,
            "reference_mass_flow": hydraulics.get("reference_mass_flow_rate_kg_per_s"),
            "reference_pressure_drop": hydraulics.get("reference_pressure_drop_pa"),
        }

    segment_lookup = {segment["id"]: segment for segment in network_data["segments"]}
    horizontal_data = component_data.get("horizontal_piping", {})
    branches: dict[str, NetworkBranch] = {}
    nodes: dict[str, NetworkNode] = {}

    if network_type == NetworkType.ONE_PIPE:
        distribution_pump_node = "__distribution_pump_in"
        nodes[distribution_pump_node] = NetworkNode(distribution_pump_node)
        for component_id in station_ids:
            node_a = f"__{component_id}_a"
            node_b = f"__{component_id}_b"
            nodes[node_a] = NetworkNode(node_a)
            nodes[node_b] = NetworkNode(node_b)
            branches[f"__{component_id}_device"] = NetworkBranch(
                id=f"__{component_id}_device",
                branch_type=component_types[component_id],
                node_a=node_a,
                node_b=node_b,
                component_id=component_id,
                **component_hydraulic_fields(component_id),
            )
            branches[f"__{component_id}_bypass"] = NetworkBranch(
                id=f"__{component_id}_bypass",
                branch_type=BranchType.BYPASS,
                node_a=node_a,
                node_b=node_b,
            )
        expected_segments = len(station_ids)
    else:
        for component_id in station_ids:
            supply_node = f"__{component_id}_supply"
            return_node = f"__{component_id}_return"
            nodes[supply_node] = NetworkNode(supply_node)
            nodes[return_node] = NetworkNode(return_node)
            component_type = component_types[component_id]
            is_ghe = component_type == BranchType.GROUND_HEAT_EXCHANGER
            node_a = return_node if is_ghe else supply_node
            node_b = supply_node if is_ghe else return_node
            branches[f"__{component_id}_device"] = NetworkBranch(
                id=f"__{component_id}_device",
                branch_type=component_types[component_id],
                node_a=node_a,
                node_b=node_b,
                component_id=component_id,
                **component_hydraulic_fields(component_id),
            )
        expected_segments = max(0, len(station_ids) - 1)

    if len(segment_lookup) != expected_segments:
        raise ValueError(
            f"{network_type.value} network requires {expected_segments} distribution segments; "
            f"received {len(segment_lookup)}."
        )

    expected_pairs = [
        (station_ids[index], station_ids[(index + 1) % len(station_ids)]) for index in range(expected_segments)
    ]
    actual_pairs = [(segment["from_component_id"], segment["to_component_id"]) for segment in segment_lookup.values()]
    if actual_pairs != expected_pairs:
        raise ValueError(
            f"{network_type.value} segments must connect consecutive stations in station order; "
            f"expected {expected_pairs}, received {actual_pairs}."
        )

    two_pipe_segments = []
    for segment in segment_lookup.values():
        from_component = segment["from_component_id"]
        to_component = segment["to_component_id"]
        if from_component not in station_ids or to_component not in station_ids:
            raise ValueError(f"Segment '{segment['id']}' references a component outside the station list.")
        thermal_model_id = segment.get("thermal_model_id")
        if thermal_model_id is None:
            diameter = float(segment["diameter_m"])
            roughness = float(segment["surface_roughness_m"])
        else:
            try:
                horizontal_pipe = horizontal_data[thermal_model_id]["pipe"]
            except KeyError as error:
                raise ValueError(
                    f"Segment '{segment['id']}' references unknown horizontal model '{thermal_model_id}'."
                ) from error
            diameter = float(horizontal_pipe["inner_diameter_m"])
            roughness = float(horizontal_pipe["surface_roughness_m"])
        if network_type == NetworkType.ONE_PIPE:
            target_node = distribution_pump_node if to_component == station_ids[0] else f"__{to_component}_a"
            pairs = [("", f"__{from_component}_b", target_node)]
        else:
            pairs = [
                ("_supply", f"__{from_component}_supply", f"__{to_component}_supply"),
                ("_return", f"__{to_component}_return", f"__{from_component}_return"),
            ]
        for suffix, node_a, node_b in pairs:
            branch_id = f"{segment['id']}{suffix}"
            branches[branch_id] = NetworkBranch(
                id=branch_id,
                branch_type=BranchType.PIPE,
                node_a=node_a,
                node_b=node_b,
                length=float(segment["length_m"]),
                diameter=diameter,
                roughness=roughness,
                minor_loss_coefficient=float(segment["minor_loss_coefficient"]),
                thermal_model_id=thermal_model_id,
            )
        if network_type == NetworkType.TWO_PIPE:
            two_pipe_segments.append((branches[f"{segment['id']}_supply"], branches[f"{segment['id']}_return"]))

    if network_type == NetworkType.ONE_PIPE:
        pump_data = network_data["distribution_pump"]
        branches["__distribution_pump"] = NetworkBranch(
            id="__distribution_pump",
            branch_type=BranchType.PUMP,
            node_a=distribution_pump_node,
            node_b=f"__{station_ids[0]}_a",
            **_hydraulic_fields({"hydraulics": pump_data}),
        )

    graph = NetworkGraph(nodes, branches, _pump_models(network_data), two_pipe_segments)
    graph.validate()
    return graph


def component_type_map(data: dict[str, Any]) -> dict[str, BranchType]:
    result: dict[str, BranchType] = {}
    for component_id in data.get("buildings", {}):
        result[component_id] = BranchType.BUILDING
    for component_id in data.get("ground_heat_exchangers", {}):
        result[component_id] = BranchType.GROUND_HEAT_EXCHANGER
    for component_id in data.get("source_sink_heat_exchangers", {}):
        result[component_id] = BranchType.SOURCE_SINK_HEAT_EXCHANGER
    return result


def _validate_mass_flow_strategy(network_type: NetworkType, network_data: dict[str, Any], graph: NetworkGraph) -> None:
    if network_type == NetworkType.ONE_PIPE:
        if not network_data.get("mass_flow_control"):
            raise ValueError("A one_pipe network requires 'mass_flow_control'.")
        return

    prescribed_branch_ids = {
        branch.id
        for branch in graph.branches.values()
        if branch.branch_type in (BranchType.BUILDING, BranchType.GROUND_HEAT_EXCHANGER)
    }
    unknown_branches = [branch for branch in graph.branches.values() if branch.id not in prescribed_branch_ids]
    if not unknown_branches:
        return

    reference_node = next(iter(graph.nodes))
    balance_nodes = [node_id for node_id in graph.nodes if node_id != reference_node]
    node_index = {node_id: index for index, node_id in enumerate(balance_nodes)}
    incidence = np.zeros((len(balance_nodes), len(unknown_branches)), dtype=float)
    for column, branch in enumerate(unknown_branches):
        if branch.node_a != reference_node:
            incidence[node_index[branch.node_a], column] = -1.0
        if branch.node_b != reference_node:
            incidence[node_index[branch.node_b], column] = 1.0

    missing_controls = len(unknown_branches) - int(np.linalg.matrix_rank(incidence))
    if missing_controls:
        raise ValueError(
            "Prescribed-flow network is underconstrained; add "
            f"{missing_controls} independent branch mass-flow control(s)."
        )


def validate_network_data(data: dict[str, Any]) -> None:
    """Perform cross-reference checks that JSON Schema cannot express."""
    network_data = data.get("network")
    if network_data is None:
        return

    id_locations: dict[str, str] = {}
    collections = {
        "buildings": data.get("buildings", {}),
        "ground_heat_exchangers": data.get("ground_heat_exchangers", {}),
        "source_sink_heat_exchangers": data.get("source_sink_heat_exchangers", {}),
        "horizontal_piping": data.get("horizontal_piping", {}),
        "pump": network_data.get("pumps", {}),
    }

    def register_id(item_id: str, collection_name: str) -> None:
        if not item_id.strip():
            raise ValueError(f"IDs in {collection_name} must contain a non-whitespace character.")
        if item_id.startswith("__"):
            raise ValueError(f"ID '{item_id}' uses the reserved canonical-network prefix '__'.")
        if item_id in id_locations:
            raise ValueError(
                f"ID '{item_id}' is used by both {id_locations[item_id]} and {collection_name}; IDs must be global."
            )
        id_locations[item_id] = collection_name

    for collection_name, collection in collections.items():
        for item_id in collection:
            register_id(item_id, collection_name)
    for segment in network_data.get("segments", []):
        register_id(segment["id"], "segment")

    ground_heat_exchangers = data.get("ground_heat_exchangers", {})
    if network_data["type"] == NetworkType.ONE_PIPE.value:
        missing_pumps = sorted(
            ghe_id for ghe_id, ghe_data in ground_heat_exchangers.items() if ghe_data.get("circulation_pump") is None
        )
        if missing_pumps:
            raise ValueError(
                "A one_pipe network requires 'circulation_pump' for every ground heat exchanger; "
                f"missing for: {', '.join(missing_pumps)}."
            )

    for ghe_id, ghe_data in ground_heat_exchangers.items():
        hydraulics = ghe_data.get("hydraulics", {})
        has_component_loss = (
            "reference_mass_flow_rate_kg_per_s" in hydraulics or "reference_pressure_drop_pa" in hydraulics
        )
        if ghe_data.get("circulation_pump") is not None and has_component_loss:
            raise ValueError(
                f"Ground heat exchanger '{ghe_id}' cannot define both component hydraulic loss and "
                "circulation_pump pressure loss."
            )

    graph = compile_network(network_data, component_type_map(data), data)
    _validate_mass_flow_strategy(NetworkType(network_data["type"]), network_data, graph)
    placement_counts: dict[str, int] = {}
    for branch in graph.branches.values():
        if branch.component_id is not None:
            placement_counts[branch.component_id] = placement_counts.get(branch.component_id, 0) + 1
    placed_components = set(placement_counts)
    available_components = set(component_type_map(data))
    if placed_components != available_components:
        omitted = sorted(available_components - placed_components)
        duplicated_or_unknown = sorted(placed_components - available_components)
        details = []
        if omitted:
            details.append(f"unplaced components: {', '.join(omitted)}")
        if duplicated_or_unknown:
            details.append(f"unknown components: {', '.join(duplicated_or_unknown)}")
        raise ValueError("Invalid network component placement (" + "; ".join(details) + ").")
    duplicated = sorted(component_id for component_id, count in placement_counts.items() if count != 1)
    if duplicated:
        raise ValueError(
            "Each component must be placed on exactly one branch; duplicate placements: " + ", ".join(duplicated) + "."
        )

    if data.get("simulation_control", {}).get("horizontal_simulation_considered"):
        horizontal_thermal_connections(graph, data.get("horizontal_piping", {}))


def horizontal_thermal_connections(
    graph: NetworkGraph, models: dict[str, Any]
) -> tuple[dict[str, NetworkBranch], dict[str, str]]:
    """Resolve the active thermal models to branches and reciprocal coupled partners."""
    branches: dict[str, NetworkBranch] = {}
    for branch in graph.branches.values():
        model_id = branch.thermal_model_id
        if model_id is None:
            continue
        if model_id in branches:
            raise ValueError(f"Horizontal model '{model_id}' is assigned to more than one branch.")
        pipe = models[model_id]["pipe"]
        if pipe["inner_diameter_m"] >= pipe["outer_diameter_m"]:
            raise ValueError(f"Horizontal model '{model_id}' requires inner_diameter_m below outer_diameter_m.")
        branches[model_id] = branch

    coupled_ids = {name for name in branches if "coupled_to_id" in models[name]}
    partners: dict[str, str] = {}
    for name in branches:
        if name not in coupled_ids:
            continue
        model = models[name]
        spacing = model.get("spacing_m")
        if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or not spacing > 0:
            raise ValueError(f"Coupled pipe '{name}' spacing must be a positive number.")
        partner = model["coupled_to_id"]
        if partner not in coupled_ids:
            # Older inputs can refer to a partner using a different capitalization.
            matches = [other for other in coupled_ids if other.upper() == partner.upper()]
            if len(matches) != 1:
                raise ValueError(
                    f"Coupled pipe '{name}' needs an unambiguous active coupled_to_id; received '{partner}'."
                )
            partner = matches[0]
        if partner == name:
            raise ValueError(f"Coupled pipe '{name}' cannot be coupled to itself.")
        partners[name] = partner

    for name, partner in partners.items():
        if partners[partner] != name:
            raise ValueError(f"Coupled pipes '{name}' and '{partner}' must reference each other.")
        model, other = models[name], models[partner]
        mismatches = [key for key in ("trench_depth_m", "spacing_m") if not isclose(model[key], other[key])]
        if not isclose(branches[name].length, branches[partner].length):
            mismatches.append("network segment length_m")
        mismatches.extend(key for key in ("counter_flow", "pipe") if model[key] != other[key])
        if mismatches:
            raise ValueError(
                f"Coupled pipes '{name}' and '{partner}' must have matching properties: {', '.join(mismatches)}."
            )
    return branches, partners


def apply_topology_update(network: dict[str, Any], topology_updates: list[list[str]]) -> None:
    """Reorder a network's stations and segments in place.

    Each update pair names a station to move and the station that should precede it. An empty predecessor moves the
    station to the start of the loop.
    """
    if not topology_updates:
        return
    original_order = [station["component_id"] for station in network["stations"]]
    moved_components = [component_key for component_key, _ in topology_updates]
    if len(moved_components) != len(set(moved_components)):
        raise ValueError("Each component can only be moved once in an updated topology.")

    for component_key, component_previous_element in topology_updates:
        if component_key not in original_order:
            raise ValueError(f"Unknown topology component to move: {component_key}")
        if component_previous_element and component_previous_element not in original_order:
            raise ValueError(f"Unknown preceding topology component: {component_previous_element}")
        if component_key == component_previous_element:
            raise ValueError(f"A topology component cannot be moved after itself: {component_key}")

    children: dict[str, list[str]] = {}
    for component_key, component_previous_element in topology_updates:
        children.setdefault(component_previous_element, []).append(component_key)

    moved_component_set = set(moved_components)
    updated_order = []
    emitted: set[str] = set()
    active_path: set[str] = set()

    def emit_component(component_name: str):
        if component_name in active_path:
            raise ValueError("A cycle was found in the updated topology.")
        if component_name in emitted:
            return
        active_path.add(component_name)
        updated_order.append(component_name)
        emitted.add(component_name)
        for child_name in children.get(component_name, []):
            emit_component(child_name)
        active_path.remove(component_name)

    for component_name in children.get("", []):
        emit_component(component_name)
    for component_name in original_order:
        if component_name not in moved_component_set:
            emit_component(component_name)

    if len(emitted) != len(original_order):
        raise ValueError("The updated topology contains a cycle or an unreachable component.")

    network["stations"] = [{"component_id": component_name} for component_name in updated_order]
    segment_count = len(updated_order) if network["type"] == "one_pipe" else len(updated_order) - 1
    if len(network["segments"]) != segment_count:
        raise ValueError("Updated topology requires one ordered network segment between each pair of stations.")
    for index, segment in enumerate(network["segments"]):
        segment["from_component_id"] = updated_order[index]
        segment["to_component_id"] = updated_order[(index + 1) % len(updated_order)]
