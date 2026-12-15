import { describe, expect, it } from "vitest";

import { blankDocument, deepClone } from "./types";
import {
  applyWorkflow,
  collectionFields,
  inferWorkflow,
  nextWorkflowSection,
  seasonalGroundTemperatureRequired,
  soilFields,
  workflowDefinitions,
  workflowDiagnostics,
  workflowRemovals,
  workflowSections,
} from "./workflows";

describe("new input defaults", () => {
  it("starts with standalone sizing controls", () => {
    expect(blankDocument().simulation_control).toMatchObject({
      sizing_years: 20,
    });
  });

  it("does not throw when an optional section is absent", () => {
    expect(deepClone(undefined)).toBeUndefined();
  });
});

describe("workflow modes", () => {
  it("lists G-function generation before GHE design", () => {
    expect(workflowDefinitions.slice(0, 2).map(({ id }) => id)).toEqual(["g_function", "standalone_design"]);
  });

  it("infers a pre-designed network as a district simulation", () => {
    expect(
      inferWorkflow({
        schema_version: 3,
        network: { type: "two_pipe" },
        ground_heat_exchangers: { ghe: { fixed_borefield: { arrangement: "manual" } } },
      }),
    ).toBe("district_simulation");
  });

  it("accepts the standalone fixed fields that the command line runs", () => {
    const fixed = { fixed_borefield: { arrangement: "manual" } };
    const sized = { borefield_layout_constraints: { method: "near_square" }, design: {}, loads: {} };

    // The command line computes a fixed field's g-function and ignores the building beside it.
    const withBuilding = { schema_version: 3, ground_heat_exchangers: { ghe: fixed }, buildings: { building: {} } };
    expect(inferWorkflow(withBuilding)).toBe("g_function");
    expect(workflowDiagnostics(withBuilding, "g_function")).toEqual([]);
    const withControls = {
      ...withBuilding,
      simulation_control: {
        simulation_years: 1,
        search_method: "simulation_only",
        load_method: "hourly",
        constant_cop: true,
        exhaustive_search: false,
        horizontal_segments: 1,
        horizontal_simulation_considered: false,
      },
    };
    const workflow = inferWorkflow(withControls);
    expect(workflow).toBe("g_function");
    expect(workflowDiagnostics(withControls, workflow)).toEqual([]);

    // It also sizes some fields and computes the g-functions of the fixed ones in one run.
    const mixed = { schema_version: 3, ground_heat_exchangers: { fixed, sized } };
    expect(inferWorkflow(mixed)).toBe("standalone_design");
    expect(workflowDiagnostics(mixed, "standalone_design")).toEqual([]);

    const unloadedSized = { borefield_layout_constraints: { method: "near_square" }, design: {} };
    const unloaded = { schema_version: 3, ground_heat_exchangers: { fixed, sized: unloadedSized } };
    expect(workflowDiagnostics(unloaded, "standalone_design").map((diagnostic) => diagnostic.message)).toEqual([
      "Standalone GHE design requires a load source on every GHE.",
    ]);
  });

  it("retains an unfinished district workflow before a topology is selected", () => {
    expect(inferWorkflow(applyWorkflow(blankDocument(), "district_design"))).toBe("district_design");
    expect(inferWorkflow(applyWorkflow(blankDocument(), "district_simulation"))).toBe("district_simulation");
  });

  it("sets mode-specific controls without storing GUI metadata in the JSON", () => {
    const document = applyWorkflow(blankDocument(), "district_simulation");

    expect(document.simulation_control).toMatchObject({
      simulation_years: 20,
      search_method: "simulation_only",
    });
    expect(document).not.toHaveProperty("workflow_mode");
    expect(document.simulation_control).not.toHaveProperty("sizing_years");
  });

  it("reveals horizontal component sections only when relevant", () => {
    const document = applyWorkflow(blankDocument(), "district_design");
    document.network = { type: "two_pipe" };
    if (document.simulation_control) document.simulation_control.horizontal_simulation_considered = true;

    expect(workflowSections(document, "district_design")).toContain("horizontal_piping");
    expect(workflowSections(document, "district_design")).not.toEqual(
      expect.arrayContaining(["network_pipe", "circulation_pump", "bypass"]),
    );
    expect(workflowSections(document, "standalone_design")).not.toContain("network");
  });

  it("exposes performance maps used by constant-COP districts", () => {
    const document = applyWorkflow(blankDocument(), "district_simulation");
    document.simulation_control = { constant_cop: true };
    expect(workflowSections(document, "district_simulation")).not.toContain("heat_pumps");
    for (const key of ["total_load_source", "heating_load_source", "cooling_load_source"]) {
      document.buildings = { building: { [key]: { heat_pump_id: "hp1" } } };
      expect(workflowSections(document, "district_simulation")).toContain("heat_pumps");
    }
    document.buildings = {};
    document.heat_pumps = { hp1: {} };
    expect(workflowSections(document, "district_design")).toContain("heat_pumps");
    expect(workflowSections(document, "standalone_design")).not.toContain("heat_pumps");
  });

  it("advances applied sections through the visible workflow and then to run", () => {
    const standalone = applyWorkflow(blankDocument(), "standalone_design");
    expect(nextWorkflowSection(standalone, "standalone_design", "fluid")).toBe("soil");
    expect(nextWorkflowSection(standalone, "standalone_design", "ground_heat_exchangers")).toBe("review");
    expect(nextWorkflowSection(standalone, "standalone_design", "review")).toBe("run");

    const district = applyWorkflow(blankDocument(), "district_simulation");
    if (district.simulation_control) district.simulation_control.constant_cop = false;
    expect(nextWorkflowSection(district, "district_simulation", "simulation_control")).toBe("heat_pumps");
  });

  it("only exposes per-GHE circulation pumps in district workflows", () => {
    const district = applyWorkflow(blankDocument(), "district_design");
    district.network = { type: "two_pipe" };

    expect(collectionFields("ground_heat_exchangers", blankDocument(), "standalone_design")).not.toContain(
      "circulation_pump",
    );
    expect(collectionFields("ground_heat_exchangers", district, "district_design")).toContain("circulation_pump");
  });

  it("separates design EFT limits from COP evaluation temperatures", () => {
    const districtDesign = applyWorkflow(blankDocument(), "district_design");
    const districtSimulation = applyWorkflow(blankDocument(), "district_simulation");

    expect(collectionFields("buildings", blankDocument(), "building_design")).not.toEqual(
      expect.arrayContaining([
        "maximum_entering_fluid_temperature_c",
        "minimum_entering_fluid_temperature_c",
        "heating_cop_evaluation_temperature_c",
      ]),
    );
    expect(collectionFields("buildings", districtDesign, "district_design")).toEqual(
      expect.arrayContaining([
        "maximum_entering_fluid_temperature_c",
        "minimum_entering_fluid_temperature_c",
        "heating_cop_evaluation_temperature_c",
        "cooling_cop_evaluation_temperature_c",
      ]),
    );
    expect(collectionFields("buildings", districtSimulation, "district_simulation")).not.toEqual(
      expect.arrayContaining(["maximum_entering_fluid_temperature_c", "minimum_entering_fluid_temperature_c"]),
    );
    expect(collectionFields("buildings", districtSimulation, "district_simulation")).toEqual(
      expect.arrayContaining(["heating_cop_evaluation_temperature_c", "cooling_cop_evaluation_temperature_c"]),
    );

    if (districtSimulation.simulation_control) {
      districtSimulation.simulation_control.load_method = "hourly";
      districtSimulation.simulation_control.constant_cop = false;
    }
    expect(collectionFields("buildings", districtSimulation, "district_simulation")).not.toEqual(
      expect.arrayContaining(["heating_cop_evaluation_temperature_c", "cooling_cop_evaluation_temperature_c"]),
    );
  });

  it("removes design EFT limits when switching to district simulation", () => {
    const document = applyWorkflow(blankDocument(), "district_design");
    document.buildings = {
      building_1: { maximum_entering_fluid_temperature_c: 35, minimum_entering_fluid_temperature_c: 5 },
    };

    const simulation = applyWorkflow(document, "district_simulation");

    expect(simulation.buildings?.building_1).not.toHaveProperty("maximum_entering_fluid_temperature_c");
    expect(simulation.buildings?.building_1).not.toHaveProperty("minimum_entering_fluid_temperature_c");
  });

  it("keeps only the borefield inputs of the selected workflow", () => {
    const ghe = {
      fixed_borefield: { arrangement: "manual" },
      borefield_layout_constraints: { method: "rectangle" },
      design: { maximum_active_borehole_length_m: 135 },
    };
    const document = blankDocument();
    document.ground_heat_exchangers = { ghe_1: ghe };

    for (const mode of ["g_function", "district_simulation"] as const) {
      expect(applyWorkflow(document, mode).ground_heat_exchangers?.ghe_1).toEqual({
        fixed_borefield: ghe.fixed_borefield,
      });
    }
    for (const mode of ["standalone_design", "building_design", "district_design"] as const) {
      expect(applyWorkflow(document, mode).ground_heat_exchangers?.ghe_1).toEqual({
        borefield_layout_constraints: ghe.borefield_layout_constraints,
        design: ghe.design,
      });
    }
  });

  it("keeps ground loads only for standalone sizing and studies only in district workflows", () => {
    const district = applyWorkflow(blankDocument(), "district_design");
    district.parametric_study = { study_type: "enumerate" };
    district.ground_heat_exchangers = { ghe_1: { loads: { value_units: "W" } } };

    expect(applyWorkflow(district, "standalone_design").ground_heat_exchangers?.ghe_1).toHaveProperty("loads");
    for (const mode of ["g_function", "building_design", "district_simulation"] as const) {
      expect(applyWorkflow(district, mode).ground_heat_exchangers?.ghe_1).not.toHaveProperty("loads");
    }
    expect(applyWorkflow(district, "district_simulation")).toHaveProperty("parametric_study");
    for (const mode of ["standalone_design", "g_function", "building_design"] as const) {
      expect(applyWorkflow(district, mode)).not.toHaveProperty("parametric_study");
    }
  });

  it("accepts district inputs without buildings and district sizing with fixed fields", () => {
    const district = applyWorkflow(blankDocument(), "district_design");
    district.network = { stations: [] };
    district.ground_heat_exchangers = {
      sized: { borefield_layout_constraints: { method: "near_square" }, design: {} },
      fixed: { fixed_borefield: { arrangement: "manual" } },
      empty: {},
    };

    const messages = workflowDiagnostics(district, "district_design").map((diagnostic) => diagnostic.message);
    expect(messages).toEqual([
      "District design requires geometric constraints and design limits, or a pre-designed borefield, for every GHE.",
    ]);
    delete district.ground_heat_exchangers.empty;
    expect(workflowDiagnostics(district, "district_design")).toEqual([]);

    const simulation = applyWorkflow(district, "district_simulation");
    simulation.ground_heat_exchangers = { fixed: { fixed_borefield: { arrangement: "manual" } } };
    expect(workflowDiagnostics(simulation, "district_simulation")).toEqual([]);
  });

  it("lists the inputs a workflow switch removes", () => {
    const district = applyWorkflow(blankDocument(), "district_design");
    district.network = { stations: [] };
    district.ground_heat_exchangers = {
      ghe_1: { borefield_layout_constraints: { method: "rectangle" }, design: {}, loads: { value_units: "W" } },
    };
    district.buildings = { building_1: { total_load_source: { value_units: "W" } } };

    expect(workflowRemovals(district, "district_design")).toEqual(["ground_heat_exchangers.ghe_1.loads"]);
    expect(workflowRemovals(district, "standalone_design")).toEqual(["network", "buildings.building_1"]);
    expect(workflowRemovals(district, "district_simulation")).toEqual([
      "ground_heat_exchangers.ghe_1.borefield_layout_constraints",
      "ground_heat_exchangers.ghe_1.design",
      "ground_heat_exchangers.ghe_1.loads",
    ]);
  });

  it("removes unused per-GHE circulation pumps when leaving a district workflow", () => {
    const district = applyWorkflow(blankDocument(), "district_design");
    district.ground_heat_exchangers = {
      ghe_1: { circulation_pump: { reference_pressure_drop_pa: 1000 } },
    };

    expect(applyWorkflow(district, "standalone_design").ground_heat_exchangers).toEqual({ ghe_1: {} });
  });

  it("shows the seasonal soil model last and only when horizontal simulation requires it", () => {
    const document = applyWorkflow(blankDocument(), "district_simulation");

    expect(seasonalGroundTemperatureRequired(document)).toBe(false);
    expect(soilFields(document)).toEqual([
      "thermal_conductivity_w_per_m_k",
      "volumetric_heat_capacity_j_per_m3_k",
      "undisturbed_ground_temperature_c",
    ]);

    document.horizontal_piping = { buried_pipe: {} };
    expect(seasonalGroundTemperatureRequired(document)).toBe(false);
    if (document.simulation_control) document.simulation_control.horizontal_simulation_considered = true;

    expect(seasonalGroundTemperatureRequired(document)).toBe(true);
    expect(soilFields(document)).toEqual([
      "thermal_conductivity_w_per_m_k",
      "volumetric_heat_capacity_j_per_m3_k",
      "undisturbed_ground_temperature_c",
      "ground_temperature_model",
    ]);
    expect(workflowDiagnostics(document, "district_simulation")).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ pointer: "/soil/ground_temperature_model" }),
      ]),
    );
  });

  it("does not report an empty district draft as runnable", () => {
    const document = applyWorkflow(blankDocument(), "district_design");

    // Buildings are optional in a network; server validation reports sizing without one.
    expect(workflowDiagnostics(document, "district_design").map((issue) => issue.pointer)).toEqual([
      "/ground_heat_exchangers",
      "/network",
    ]);
  });
});
