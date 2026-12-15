import type { InputDocument, JsonObject, JsonValue } from "./types";
import { deepClone, isJsonObject } from "./types";
import guiDefaults from "./inputDefaults.schema-v3.json";

export type CompactNetworkType = "one_pipe" | "two_pipe";

const componentIds = (document: InputDocument) => [
  ...Object.keys(document.buildings ?? {}),
  ...Object.keys(document.ground_heat_exchangers ?? {}),
  ...Object.keys(document.source_sink_heat_exchangers ?? {}),
];

export const componentType = (document: InputDocument, id: string) => {
  if (id in (document.buildings ?? {})) return "building";
  if (id in (document.ground_heat_exchangers ?? {})) return "ground_heat_exchanger";
  if (id in (document.source_sink_heat_exchangers ?? {})) return "source_sink_heat_exchanger";
  return null;
};

const pumpDefinition = (): JsonObject => deepClone(guiDefaults.network.pump);

export const rebuildSegments = (network: JsonObject): JsonObject => {
  const stations = Array.isArray(network.stations)
    ? network.stations
        .filter(isJsonObject)
        .map((station) => station.component_id)
        .filter((id): id is string => typeof id === "string")
    : [];
  const type = network.type === "one_pipe" ? "one_pipe" : "two_pipe";
  const count = type === "one_pipe" ? stations.length : Math.max(0, stations.length - 1);
  const existing = Array.isArray(network.segments) ? network.segments.filter(isJsonObject) : [];
  const usedIds = new Set<string>();
  const nextId = () => {
    let index = 1;
    while (usedIds.has(`segment_${index}`)) index += 1;
    const id = `segment_${index}`;
    usedIds.add(id);
    return id;
  };
  const segments: JsonValue[] = [];
  for (let index = 0; index < count; index += 1) {
    const from = stations[index];
    const to = stations[(index + 1) % stations.length];
    const previous = existing.find(
      (segment) => segment.from_component_id === from && segment.to_component_id === to,
    );
    const id = typeof previous?.id === "string" && !usedIds.has(previous.id) ? previous.id : nextId();
    usedIds.add(id);
    const nextSegment: JsonObject = {
      ...deepClone(guiDefaults.network.segment),
      ...(previous ?? {}),
      id,
      from_component_id: from,
      to_component_id: to,
    };
    if (typeof nextSegment.thermal_model_id === "string") {
      delete nextSegment.diameter_m;
      delete nextSegment.surface_roughness_m;
    }
    segments.push(nextSegment);
  }
  return { ...network, segments };
};

export const createCompactNetwork = (document: InputDocument, type: CompactNetworkType): JsonObject => {
  const stations = componentIds(document).map((component_id) => ({ component_id }));
  const pumps: JsonObject = {};
  const componentPumps: JsonObject = {};

  for (const id of componentIds(document)) {
    if (componentType(document, id) === "building") {
      const pumpId = `pump_${id}`;
      pumps[pumpId] = pumpDefinition();
      componentPumps[id] = pumpId;
    }
  }

  const network: JsonObject = {
    type,
    stations,
    segments: [],
    pumps,
    component_pumps: componentPumps,
  };
  if (type === "one_pipe") {
    const pumpId = "distribution_pump";
    pumps[pumpId] = pumpDefinition();
    network.mass_flow_control = deepClone(guiDefaults.network.one_pipe_mass_flow_control);
    network.distribution_pump = {
      type: "pump",
      pump_id: pumpId,
    };
  }
  return rebuildSegments(network);
};

export const updateCompactStations = (
  document: InputDocument,
  stationIds: string[],
): InputDocument => {
  const next = deepClone(document);
  const network = isJsonObject(next.network) ? next.network : {};
  network.stations = stationIds.map((component_id) => ({ component_id }));

  const pumps = isJsonObject(network.pumps) ? network.pumps : {};
  const componentPumps = isJsonObject(network.component_pumps) ? network.component_pumps : {};
  const stationSet = new Set(stationIds);

  for (const key of Object.keys(componentPumps)) if (!stationSet.has(key)) delete componentPumps[key];

  for (const id of stationIds) {
    if (componentType(document, id) === "building") {
      if (typeof componentPumps[id] !== "string") {
        let pumpId = `pump_${id}`;
        let suffix = 2;
        while (pumpId in pumps) pumpId = `pump_${id}_${suffix++}`;
        pumps[pumpId] = pumpDefinition();
        componentPumps[id] = pumpId;
      }
    } else {
      delete componentPumps[id];
    }
  }

  network.pumps = pumps;
  network.component_pumps = componentPumps;
  next.network = rebuildSegments(network);
  return next;
};

export const allComponentIds = componentIds;

export const renameComponent = (
  document: InputDocument,
  collectionKey: string,
  oldId: string,
  newId: string,
): InputDocument => {
  const next = deepClone(document);
  const collection = next[collectionKey];
  if (!isJsonObject(collection) || !Object.hasOwn(collection, oldId) || Object.hasOwn(collection, newId))
    return document;
  const renameKey = (entries: JsonObject) =>
    Object.fromEntries(Object.entries(entries).map(([key, value]) => [key === oldId ? newId : key, value]));
  next[collectionKey] = renameKey(collection);
  const replaceId = (entry: JsonValue, key: string) => {
    if (isJsonObject(entry) && entry[key] === oldId) entry[key] = newId;
  };
  if (collectionKey === "heat_pumps") {
    for (const building of Object.values(next.buildings ?? {})) {
      if (!isJsonObject(building)) continue;
      for (const key of ["total_load_source", "heating_load_source", "cooling_load_source"]) {
        replaceId(building[key], "heat_pump_id");
      }
    }
    return next;
  }

  const network = next.network;
  const segments = Array.isArray(network?.segments) ? network.segments.filter(isJsonObject) : [];
  if (collectionKey === "horizontal_piping") {
    const active = new Set(segments.map((segment) => segment.thermal_model_id));
    const coupledIds = Object.entries(collection)
      .filter(([id, pipe]) => active.has(id) && isJsonObject(pipe) && "coupled_to_id" in pipe)
      .map(([id]) => id);
    for (const pipe of Object.values(collection)) {
      if (!isJsonObject(pipe) || typeof pipe.coupled_to_id !== "string") continue;
      const ref = pipe.coupled_to_id;
      if (ref === oldId) pipe.coupled_to_id = newId;
      else if (!coupledIds.includes(ref)) {
        // Resolve legacy mixed-case references before changing the set of model IDs.
        const matches = coupledIds.filter((id) => id.toUpperCase() === ref.toUpperCase());
        if (matches.length === 1) pipe.coupled_to_id = matches[0] === oldId ? newId : matches[0];
      }
    }
    for (const segment of segments) replaceId(segment, "thermal_model_id");
    return next;
  }

  if (Array.isArray(network?.stations)) {
    for (const station of network.stations) replaceId(station, "component_id");
  }
  for (const segment of segments) {
    replaceId(segment, "from_component_id");
    replaceId(segment, "to_component_id");
  }
  if (collectionKey === "buildings" && isJsonObject(network?.component_pumps)) {
    network.component_pumps = renameKey(network.component_pumps);
  }
  const study = next.parametric_study;
  if (isJsonObject(study)) {
    const renameInList = (item: JsonValue): JsonValue =>
      Array.isArray(item) ? item.map(renameInList) : item === oldId ? newId : item;
    if (Array.isArray(study.updated_topology))
      study.updated_topology = study.updated_topology.map(renameInList);
    if (
      collectionKey === "ground_heat_exchangers" &&
      Array.isArray(study.ground_heat_exchanger_ids_to_modify)
    ) {
      study.ground_heat_exchanger_ids_to_modify = study.ground_heat_exchanger_ids_to_modify.map(renameInList);
    }
  }
  return next;
};
