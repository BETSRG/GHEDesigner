import { describe, expect, it } from "vitest";

import { createCompactNetwork, rebuildSegments, renameComponent, updateCompactStations } from "./networkUtils";
import type { InputDocument } from "./types";

const document: InputDocument = {
  schema_version: 3,
  buildings: { building_1: {} },
  ground_heat_exchangers: { ghe_1: {} },
};

describe("compact network editing", () => {
  it("builds a closed one-pipe ring", () => {
    const network = createCompactNetwork(document, "one_pipe");

    expect(network.stations).toEqual([{ component_id: "building_1" }, { component_id: "ghe_1" }]);
    expect(network.segments).toHaveLength(2);
    expect(network.component_pumps).toEqual({ building_1: "pump_building_1" });
    expect(network).not.toHaveProperty("distribution_pipe_defaults");
    expect(network.segments).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          diameter_m: 0.1,
          surface_roughness_m: 0.000001,
          minor_loss_coefficient: 0,
        }),
      ]),
    );
    expect(network).not.toHaveProperty("passive_components");
    expect(network).not.toHaveProperty("bypass_components");
  });

  it("preserves segment properties when station order is unchanged", () => {
    const network = rebuildSegments({
      type: "two_pipe",
      stations: [{ component_id: "building_1" }, { component_id: "ghe_1" }],
      segments: [
        {
          id: "supply",
          from_component_id: "building_1",
          to_component_id: "ghe_1",
          length_m: 44,
          diameter_m: 0.08,
        },
      ],
    });

    expect(network.segments).toEqual([
      {
        id: "supply",
        from_component_id: "building_1",
        to_component_id: "ghe_1",
        length_m: 44,
        diameter_m: 0.08,
        surface_roughness_m: 0.000001,
        minor_loss_coefficient: 0,
      },
    ]);
  });

  it("removes controls for stations removed from the compact network", () => {
    const withNetwork = { ...document, network: createCompactNetwork(document, "one_pipe") };
    const updated = updateCompactStations(withNetwork, ["ghe_1"]);

    expect(updated.network?.component_pumps).toEqual({});
    expect(updated.network?.stations).toEqual([{ component_id: "ghe_1" }]);
  });

  it("renames station, pump-map and study references while preserving segment properties", () => {
    const input = {
      ...document,
      network: createCompactNetwork(document, "one_pipe"),
      parametric_study: {
        ground_heat_exchanger_ids_to_modify: ["ghe_1"],
        updated_topology: [[["building_1", "ghe_1"]]],
      },
    };
    const renamed = renameComponent(
      renameComponent(input, "buildings", "building_1", "East"),
      "ground_heat_exchangers",
      "ghe_1",
      "West",
    );
    expect(renamed.network?.stations).toEqual([{ component_id: "East" }, { component_id: "West" }]);
    expect(renamed.network?.component_pumps).toEqual({ East: "pump_building_1" });
    expect(renamed.network?.segments).toEqual([
      { ...(input.network.segments as object[])[0], from_component_id: "East", to_component_id: "West" },
      { ...(input.network.segments as object[])[1], from_component_id: "West", to_component_id: "East" },
    ]);
    expect(renamed.parametric_study).toEqual({
      ground_heat_exchanger_ids_to_modify: ["West"],
      updated_topology: [[["East", "West"]]],
    });
    expect(input.buildings).toHaveProperty("building_1");
  });

  it("updates heat pump and coupled pipe references only in their own scopes", () => {
    const input = {
      heat_pumps: { supply: {} },
      buildings: { supply: { total_load_source: { heat_pump_id: "supply", file_path: "supply" } } },
      horizontal_piping: { supply: { coupled_to_id: "return" }, return: { coupled_to_id: "SUPPLY" } },
      network: {
        stations: [{ component_id: "supply" }],
        segments: [{ thermal_model_id: "supply" }, { thermal_model_id: "return" }],
      },
    };
    const renamed = renameComponent(
      renameComponent(input, "heat_pumps", "supply", "HP"),
      "horizontal_piping",
      "supply",
      "Pipe",
    );
    expect(renamed.buildings).toEqual({
      supply: { total_load_source: { heat_pump_id: "HP", file_path: "supply" } },
    });
    expect(renamed.horizontal_piping).toEqual({
      Pipe: { coupled_to_id: "return" },
      return: { coupled_to_id: "Pipe" },
    });
    expect(renamed.network).toEqual({
      stations: [{ component_id: "supply" }],
      segments: [{ thermal_model_id: "Pipe" }, { thermal_model_id: "return" }],
    });
  });
});
