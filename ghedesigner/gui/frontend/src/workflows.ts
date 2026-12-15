import type { Diagnostic, InputDocument, JsonObject, WorkflowMode } from "./types";
import { deepClone, isJsonObject } from "./types";
import guiDefaults from "./inputDefaults.schema-v3.json";

export type { WorkflowMode } from "./types";

export interface WorkflowDefinition {
  id: WorkflowMode;
  label: string;
  shortLabel: string;
  description: string;
  outcome: string;
  steps: string[];
}

export const workflowDefinitions: WorkflowDefinition[] = [
  {
    id: "g_function",
    label: "G-Function Calculation",
    shortLabel: "G-Function",
    description: "Calculate response factors for borefield coordinates and depth that are already known.",
    outcome: "Short- and long-time-step g-function data for each pre-designed GHE.",
    steps: ["Define fluid and soil", "Enter the known borefield", "Review and run"],
  },
  {
    id: "standalone_design",
    label: "Standalone GHE Design",
    shortLabel: "GHE Design",
    description: "Select a borefield arrangement and size borehole depth from loads applied directly to each GHE.",
    outcome: "A sized vertical borefield with design summaries, coordinates, loads, and g-functions.",
    steps: ["Define fluid and soil", "Enter sizing duration", "Configure GHE constraints and loads", "Review and run"],
  },
  {
    id: "building_design",
    label: "Building + GHE Design",
    shortLabel: "Building + GHE",
    description: "Convert one building load profile with fixed COP behavior and size one connected GHE.",
    outcome: "A GHE design sized from one building's heating and cooling loads.",
    steps: ["Define fluid and soil", "Enter sizing duration", "Configure one building and one GHE", "Review and run"],
  },
  {
    id: "district_design",
    label: "District-System Sizing",
    shortLabel: "District Sizing",
    description: "Search coordinated GHE layouts and depths while repeatedly evaluating the complete thermal network.",
    outcome: "Selected borefield layouts, sized depths, search history, and a final detailed system simulation.",
    steps: ["Define shared properties", "Configure loads and sizable GHEs", "Build the network", "Choose the search", "Run sizing"],
  },
  {
    id: "district_simulation",
    label: "District-System Simulation",
    shortLabel: "District Simulation",
    description: "Simulate a network whose GHE coordinates and borehole depths are already fixed.",
    outcome: "Detailed component, network, thermal, flow, pressure-loss, and pump time series.",
    steps: ["Define shared properties", "Configure loads and pre-designed GHEs", "Build the network", "Choose fidelity", "Run simulation"],
  },
];

export const workflowDefinition = (mode: WorkflowMode) =>
  workflowDefinitions.find((definition) => definition.id === mode) ?? workflowDefinitions[0];

const gheEntries = (document: InputDocument): JsonObject[] =>
  Object.values(document.ground_heat_exchangers ?? {}).filter(isJsonObject);

const buildingEntries = (document: InputDocument): JsonObject[] =>
  Object.values(document.buildings ?? {}).filter(isJsonObject);

export const copEvaluationTemperaturesRelevant = (document: InputDocument, mode: WorkflowMode): boolean => {
  if (!mode.startsWith("district_")) return false;
  const controls = document.simulation_control;
  const loadMethod = typeof controls?.load_method === "string" ? controls.load_method.toUpperCase() : "";
  return controls?.constant_cop === true || loadMethod === "HYBRID";
};

export const inferWorkflow = (document: InputDocument): WorkflowMode => {
  const ghes = gheEntries(document);
  const controls = document.simulation_control;
  const hasNetwork = isJsonObject(document.network);
  if (ghes.length > 0 && ghes.every((ghe) => isJsonObject(ghe.fixed_borefield))) {
    return hasNetwork ? "district_simulation" : "g_function";
  }
  if (hasNetwork) {
    return document.simulation_control?.search_method === "simulation_only"
      ? "district_simulation"
      : "district_design";
  }
  if (typeof controls?.simulation_years === "number") {
    return controls.search_method === "simulation_only" ? "district_simulation" : "district_design";
  }
  if (Object.keys(document.buildings ?? {}).length > 0) return "building_design";
  return "standalone_design";
};

const deleteKeys = (object: JsonObject, keys: string[]) => {
  for (const key of keys) delete object[key];
};

export const applyWorkflow = (source: InputDocument, mode: WorkflowMode): InputDocument => {
  const document = deepClone(source);
  document.schema_version ??= guiDefaults.schema_version;
  document.buildings ??= {};
  document.ground_heat_exchangers ??= {};

  const previousControls = isJsonObject(document.simulation_control) ? document.simulation_control : {};
  const workflowDefaults =
    mode === "g_function"
      ? guiDefaults.workflow_simulation_controls.standalone_design
      : guiDefaults.workflow_simulation_controls[mode];
  const duration =
    typeof previousControls.simulation_years === "number"
      ? previousControls.simulation_years
      : typeof previousControls.sizing_years === "number"
        ? previousControls.sizing_years
        : "sizing_years" in workflowDefaults
          ? workflowDefaults.sizing_years
          : workflowDefaults.simulation_years;

  if (mode === "g_function") {
    delete document.simulation_control;
  } else if (mode === "standalone_design" || mode === "building_design") {
    document.simulation_control = { sizing_years: duration };
  } else {
    const districtDefaults = guiDefaults.workflow_simulation_controls[mode];
    document.simulation_control = {
      simulation_years: duration,
      load_method:
        typeof previousControls.load_method === "string" ? previousControls.load_method : districtDefaults.load_method,
      search_method:
        mode === "district_simulation"
          ? districtDefaults.search_method
          : previousControls.search_method === "simulation_only" || typeof previousControls.search_method !== "string"
            ? districtDefaults.search_method
            : previousControls.search_method,
      constant_cop:
        typeof previousControls.constant_cop === "boolean" ? previousControls.constant_cop : districtDefaults.constant_cop,
      exhaustive_search:
        mode === "district_design" && typeof previousControls.exhaustive_search === "boolean"
          ? previousControls.exhaustive_search
          : districtDefaults.exhaustive_search,
      horizontal_segments:
        typeof previousControls.horizontal_segments === "number"
          ? previousControls.horizontal_segments
          : districtDefaults.horizontal_segments,
      horizontal_simulation_considered:
        typeof previousControls.horizontal_simulation_considered === "boolean"
          ? previousControls.horizontal_simulation_considered
          : districtDefaults.horizontal_simulation_considered,
    };
  }

  if (mode === "standalone_design" || mode === "g_function" || mode === "building_design") {
    deleteKeys(document, [
      "network",
      "horizontal_piping",
      "source_sink_heat_exchangers",
      "heat_pumps",
      "parametric_study",
    ]);
    for (const ghe of gheEntries(document)) delete ghe.circulation_pump;
  }
  // A GHE is either fixed or sized; drop the inputs the form hides so a run cannot use the other one.
  const fixedFields = mode === "g_function" || mode === "district_simulation";
  for (const ghe of gheEntries(document)) {
    deleteKeys(ghe, fixedFields ? ["borefield_layout_constraints", "design"] : ["fixed_borefield"]);
    // Only standalone sizing reads ground loads; other workflows reject or ignore them.
    if (mode !== "standalone_design") delete ghe.loads;
  }
  if (mode === "standalone_design" || mode === "g_function") document.buildings = {};
  for (const building of buildingEntries(document)) {
    if (mode !== "district_design") {
      deleteKeys(building, ["maximum_entering_fluid_temperature_c", "minimum_entering_fluid_temperature_c"]);
    }
    if (!copEvaluationTemperaturesRelevant(document, mode)) {
      deleteKeys(building, ["heating_cop_evaluation_temperature_c", "cooling_cop_evaluation_temperature_c"]);
    }
  }

  return document;
};

/** List the inputs that switching to a workflow removes, as paths such as "ground_heat_exchangers.ghe_1.loads". */
export const workflowRemovals = (source: InputDocument, mode: WorkflowMode): string[] => {
  const next = applyWorkflow(source, mode);
  const removed: string[] = [];
  // The workflow rewrites simulation_control from its own defaults and the duration.
  for (const key of Object.keys(source)) {
    if (key !== "simulation_control" && !(key in next)) removed.push(key);
  }
  for (const collection of ["ground_heat_exchangers", "buildings"] as const) {
    const before = source[collection];
    const after = next[collection];
    if (!isJsonObject(before) || !isJsonObject(after)) continue;
    for (const [name, entry] of Object.entries(before)) {
      const kept = after[name];
      if (!isJsonObject(kept)) {
        removed.push(`${collection}.${name}`);
      } else if (isJsonObject(entry)) {
        for (const key of Object.keys(entry)) if (!(key in kept)) removed.push(`${collection}.${name}.${key}`);
      }
    }
  }
  return removed;
};

export const workflowSections = (document: InputDocument, mode: WorkflowMode): string[] => {
  const common = ["overview", "fluid", "soil"];
  if (mode === "g_function") return [...common, "ground_heat_exchangers", "review"];
  if (mode === "standalone_design") return [...common, "simulation_control", "ground_heat_exchangers", "review"];
  if (mode === "building_design") {
    return [...common, "simulation_control", "buildings", "ground_heat_exchangers", "review"];
  }

  const sections = [...common, "simulation_control"];
  const hasHeatPumpMaps =
    Object.keys(document.heat_pumps ?? {}).length > 0 ||
    buildingEntries(document).some((building) =>
      [building.total_load_source, building.heating_load_source, building.cooling_load_source].some(
        (source) => isJsonObject(source) && typeof source.heat_pump_id === "string",
      ),
    );
  if (document.simulation_control?.constant_cop === false || hasHeatPumpMaps) sections.push("heat_pumps");
  sections.push("buildings", "ground_heat_exchangers");
  if (
    document.simulation_control?.horizontal_simulation_considered === true ||
    Object.keys(isJsonObject(document.horizontal_piping) ? document.horizontal_piping : {}).length > 0
  ) sections.push("horizontal_piping");
  if (Object.keys(document.source_sink_heat_exchangers ?? {}).length > 0) sections.push("source_sink_heat_exchangers");
  sections.push("network", "review");
  return sections;
};

export const nextWorkflowSection = (document: InputDocument, mode: WorkflowMode, currentSection: string): string => {
  const sequence = workflowSections(document, mode);
  const currentIndex = sequence.indexOf(currentSection);
  if (currentIndex < 0) return "overview";
  return sequence[currentIndex + 1] ?? "run";
};

export const simulationControlFields = (mode: WorkflowMode): string[] => {
  if (mode === "standalone_design" || mode === "building_design") return ["sizing_years"];
  if (mode === "district_design") {
    return [
      "simulation_years",
      "load_method",
      "search_method",
      "constant_cop",
      "exhaustive_search",
      "horizontal_segments",
      "horizontal_simulation_considered",
    ];
  }
  if (mode === "district_simulation") {
    return [
      "simulation_years",
      "load_method",
      "constant_cop",
      "horizontal_segments",
      "horizontal_simulation_considered",
    ];
  }
  return [];
};

export const seasonalGroundTemperatureRequired = (document: InputDocument): boolean =>
  document.simulation_control?.horizontal_simulation_considered === true &&
  Object.keys(isJsonObject(document.horizontal_piping) ? document.horizontal_piping : {}).length > 0;

export const soilFields = (document: InputDocument): string[] => [
  "thermal_conductivity_w_per_m_k",
  "volumetric_heat_capacity_j_per_m3_k",
  "undisturbed_ground_temperature_c",
  ...(seasonalGroundTemperatureRequired(document) ? ["ground_temperature_model"] : []),
];

export const collectionFields = (
  property: string,
  document: InputDocument,
  mode: WorkflowMode,
): string[] | undefined => {
  if (property === "ground_heat_exchangers") {
    const fields = [
      "design_volumetric_flow_rate_per_borehole_l_per_s",
      ...(mode.startsWith("district_") ? ["circulation_pump"] : []),
      "grout",
      "pipe",
      "borehole",
    ];
    if (mode === "g_function" || mode === "district_simulation") fields.push("fixed_borefield");
    else fields.push("borefield_layout_constraints", "design");
    if (mode === "standalone_design") fields.push("loads");
    return fields;
  }
  if (property === "buildings") {
    return [
      "heating_load_source",
      "cooling_load_source",
      "total_load_source",
      ...(mode === "district_design"
        ? ["maximum_entering_fluid_temperature_c", "minimum_entering_fluid_temperature_c"]
        : []),
      ...(copEvaluationTemperaturesRelevant(document, mode)
        ? ["heating_cop_evaluation_temperature_c", "cooling_cop_evaluation_temperature_c"]
        : []),
    ];
  }
  return undefined;
};

const workflowDiagnostic = (message: string, pointer: string, location: string): Diagnostic => ({
  severity: "error",
  message,
  pointer,
  location,
  validator: "workflow",
  suggestions: [],
  source: "semantic",
});

export const workflowDiagnostics = (document: InputDocument, mode: WorkflowMode): Diagnostic[] => {
  const diagnostics: Diagnostic[] = [];
  const ghes = gheEntries(document);
  const buildingCount = Object.keys(document.buildings ?? {}).length;
  const hasNetwork = isJsonObject(document.network);

  if (ghes.length === 0) {
    diagnostics.push(
      workflowDiagnostic("This workflow requires at least one ground heat exchanger.", "/ground_heat_exchangers", "GHEs"),
    );
  }
  if (mode === "building_design" && buildingCount !== 1) {
    diagnostics.push(
      workflowDiagnostic("Building + GHE design requires exactly one building.", "/buildings", "Heat pump loads"),
    );
  }
  if (
    seasonalGroundTemperatureRequired(document) &&
    !isJsonObject(isJsonObject(document.soil) ? document.soil.ground_temperature_model : undefined)
  ) {
    diagnostics.push(
      workflowDiagnostic(
        "A seasonal ground temperature model is required when simulating horizontal piping.",
        "/soil/ground_temperature_model",
        "Soil",
      ),
    );
  }
  if (mode === "building_design" && ghes.length !== 1) {
    diagnostics.push(
      workflowDiagnostic("Building + GHE design requires exactly one GHE.", "/ground_heat_exchangers", "GHEs"),
    );
  }
  if (mode.startsWith("district_") && !hasNetwork) {
    diagnostics.push(
      workflowDiagnostic("Choose and configure a district network topology.", "/network", "Network"),
    );
  }
  // A district may have no buildings, such as fixed fields with a source/sink heat exchanger, and district sizing may
  // keep some fields fixed. Server validation reports the cases a run cannot use, such as sizing without a building.
  const requiresPredesigned = mode === "g_function" || mode === "district_simulation";
  ghes.forEach((ghe, index) => {
    const isPredesigned = isJsonObject(ghe.fixed_borefield);
    const isSizable = isJsonObject(ghe.borefield_layout_constraints) && isJsonObject(ghe.design);
    if (mode === "district_design") {
      if (!isPredesigned && !isSizable) {
        diagnostics.push(
          workflowDiagnostic(
            "District design requires geometric constraints and design limits, or a pre-designed borefield, for every GHE.",
            "/ground_heat_exchangers",
            `GHE ${index + 1}`,
          ),
        );
      }
      return;
    }
    // Standalone design computes the g-function of a pre-designed field beside the fields it sizes.
    if (mode === "standalone_design" && isPredesigned) return;
    if (requiresPredesigned && !isPredesigned) {
      diagnostics.push(
        workflowDiagnostic(
          "This workflow requires pre-designed borefield coordinates and borehole height for every GHE.",
          "/ground_heat_exchangers",
          `GHE ${index + 1}`,
        ),
      );
    }
    if (!requiresPredesigned && !isSizable) {
      diagnostics.push(
        workflowDiagnostic(
          "This workflow requires geometric constraints and design limits for every GHE.",
          "/ground_heat_exchangers",
          `GHE ${index + 1}`,
        ),
      );
    }
    if (mode === "standalone_design" && !isJsonObject(ghe.loads)) {
      diagnostics.push(
        workflowDiagnostic(
          "Standalone GHE design requires a load source on every GHE.",
          "/ground_heat_exchangers",
          `GHE ${index + 1}`,
        ),
      );
    }
  });

  return diagnostics;
};
