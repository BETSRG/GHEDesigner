# Input schema

GHEDesigner accepts JSON input files that conform to schema version 3. The authoritative schema is
`ghedesigner/schemas/ghedesigner.schema.json`; the documentation build also publishes a generated **Schema** reference
containing every public property and constraint. Simulation inputs are fully explicit: the schema does not supply
numerical or behavioral defaults.

Validate an input without running a design or simulation:

```bash
ghedesigner --validate-only path/to/input.json
```

Version 3 does not accept legacy field names. Objects generally reject unknown properties, enum values are lowercase,
and physical quantities include their units in the property name. Common suffixes include `_m`, `_m2`, `_kg_per_s`,
`_l_per_s`, `_pa`, `_w`, `_c`, `_w_per_m_k`, and `_j_per_m3_k`. Fractions use `_fraction`; dimensionless coefficients
have no unit suffix.

Numbers must be finite and fit in a double-precision float, so the JSON readers' `NaN`, `Infinity`, `1e400` and
integers of hundreds of digits are rejected. Integer fields, such as column numbers and study sample counts, require
whole numbers written without a decimal point, `2`, not `2.0`, within the range of a 64-bit integer.

## Top-level sections

| Property                      | Purpose                                                                                             |
| ----------------------------- | --------------------------------------------------------------------------------------------------- |
| `schema_version`              | Required integer with the value `3`.                                                                |
| `fluid`                       | Required loop-fluid type, concentration, and property evaluation temperature.                       |
| `soil`                        | Required ground thermal properties shared by all vertical GHEs and horizontal pipes.                |
| `ground_heat_exchangers`      | Required collection of vertical GHE definitions.                                                    |
| `simulation_control`          | Simulation duration, sizing duration, load method, search method, and optional horizontal settings. |
| `buildings`                   | Building heating, cooling, or combined-load components.                                             |
| `heat_pumps`                  | Heat pump performance-map library referenced by building load sources.                              |
| `network`                     | Ordered one-pipe or two-pipe district network.                                                      |
| `source_sink_heat_exchangers` | Controlled external source or sink heat exchangers.                                                 |
| `horizontal_piping`           | Thermal models that distribution segments can reference.                                            |
| `parametric_study`            | Optional network-design parametric study controls.                                                  |

The first four sections are required by the JSON schema. Other sections become operationally required when the selected
design or simulation workflow uses them.

## Fluid and soil

The `fluid` object requires:

- `fluid_type`: `water`, `ethyl_alcohol`, `ethylene_glycol`, `methyl_alcohol`, or `propylene_glycol`.
- `concentration_percent`: antifreeze concentration by mass, from 0 through 60.
- `property_evaluation_temperature_c`: temperature used to evaluate fluid properties, in C.

The `soil` object requires:

- `thermal_conductivity_w_per_m_k`.
- `volumetric_heat_capacity_j_per_m3_k`.
- `undisturbed_ground_temperature_c`.

BHResist evaluates each borehole's fluid film resistance and effective borehole resistance at
`undisturbed_ground_temperature_c`. `property_evaluation_temperature_c` sets the fluid properties that GHEDesigner
uses directly, such as the density that converts volumetric flow to mass flow.

Horizontal pipe heat transfer additionally uses `soil.ground_temperature_model`, which contains
`annual_temperature_amplitude_c`, `semiannual_temperature_amplitude_c`, `annual_phase_lag_days`, and
`semiannual_phase_lag_days`. Validation requires it when `simulation_control.horizontal_simulation_considered` is true
and the input defines `horizontal_piping`.

## Simulation controls

`simulation_control` uses unit-explicit duration fields and lowercase enum values:

| Property                           | Accepted values or meaning                                                                  |
| ---------------------------------- | ------------------------------------------------------------------------------------------- |
| `simulation_years`                 | District simulation duration in years.                                                      |
| `sizing_years`                     | GHE sizing duration in years.                                                               |
| `load_method`                      | `hybrid`, `hourly`, or `load_aggregation_hourly`.                                           |
| `search_method`                    | `global_bupcrs`, `global_bupcrs_br`, `global_rowwise`, `nelder_mead`, or `simulation_only`. |
| `constant_cop`                     | Use fixed-COP load conversion instead of full performance-map calculations.                 |
| `exhaustive_search`                | Search all applicable GHE design candidates, then keep the best one.                        |
| `horizontal_simulation_considered` | Include thermal effects from `horizontal_piping`.                                           |
| `horizontal_segments`              | Positive integer number of calculation segments per horizontal pipe.                        |

A district input with a `network` requires `simulation_control.simulation_years` and every non-duration control in
the table, even when a feature is disabled. Standalone sizing requires `simulation_control.sizing_years` whenever
at least one GHE needs sizing. Standalone sizing uses `hybrid`; omit `load_method` or set it to `hybrid`.
A standalone g-function export with only fixed fields can omit `simulation_control`.
When supplying controls, provide exactly one duration. `simulation_only` requires every network GHE to have a
`fixed_borefield`; a district with a field to size must use one of the search methods. Each search method sizes
only certain layout methods, so every field to size must use one of them:

| `search_method`                       | Layout methods it can size                                                      |
| ------------------------------------- | ------------------------------------------------------------------------------- |
| `global_bupcrs` or `global_bupcrs_br` | `bi_rectangle_constrained`, with one grid at least the largest minimum spacing  |
| `global_rowwise`                      | `rowwise`, with borehole spacing ranges that overlap, since one spacing is used |
| `nelder_mead`                         | `near_square` or `bi_rectangle_constrained`                                     |

District searches size `bi_rectangle_constrained` fields from `minimum_borehole_spacing_m` alone, so they reject
`maximum_borehole_spacing_x_m` and `maximum_borehole_spacing_y_m`. Standalone sizing applies the two maximums only as a
pair, so a standalone field sets both or neither.

## Loads and buildings

For sizing, either supply building loads or provide a `loads` entry on every unsized GHE. When buildings supply the
loads, omit `loads` from each unsized GHE.

A load source supplies values in one of three ways:

- Inline values: `heat_transfer_rate_values_w`.
- To select a CSV column by name, supply `file_path` and a `column_name` that appears exactly once in the header.
- CSV column by zero-based number: `file_path` and `column_number`.

Each load column and inline `heat_transfer_rate_values_w` list must contain exactly 8,760 finite numeric values, one
per hour of a 365-day year. Validation rejects inline values that a JSON reader turns into infinity or NaN, such as
`1e400`.
The header and empty lines do not count. For leap-year data, remove the 24 values for February 29.
`--validate-only` checks the load CSVs used by the run, resolving relative paths from the input JSON's directory.
A `file_path` beginning with `~/` is relative to the user's home directory in both the CLI and GUI.

With `column_number`, a numeric value in the selected column of the first row is the first hourly load.
A text label in that cell is skipped as a header. If the column label itself is numeric, select it by
name (for example, `"column_name": "2025"`) to treat the first row as a header.

Every form also requires `value_units: "W"`. A source may include either `heat_pump_id`, which references an entry in
the top-level `heat_pumps` collection, or `heat_pump_cop` for fixed-COP conversion. Do not provide both.
For district building loads, `--validate-only` checks that each supplied ID matches a heat pump name exactly.
When `simulation_control.constant_cop` is false, every district load source needs a `heat_pump_id`. When it is true,
each source needs either `heat_pump_cop` or `heat_pump_id`.
Fixed COPs must be finite. Heating and signed combined load sources require a COP of at least 1, and above 1 with the
`hybrid` load method, which recovers heating loads from ground heat extraction. Cooling-only sources accept any COP
greater than zero. The `hybrid` method evaluates a `heat_pump_id` map once per building, at its COP evaluation
temperature, so the map's heating heat transfer ratio must be between 0 and 1 there, and its cooling ratio above 1.
For the district simulation, a map must give a heating ratio of at least 0 and below 1, and a cooling ratio above 1.
Validation checks the constant-COP evaluation temperature or the entire fitted temperature interval for variable COP.

A fixed-COP source may also include `design_pressure_drop_pa` and `pump_efficiency_fraction`, which must be given
together. They specify the equipment pressure loss while that mode operates and the efficiency of the one-pipe local
pump. Omitting them gives zero equipment loss. A two-pipe building pump still supplies the network head and uses the
efficiency of its mapped network pump.

Each building can supply `heating_load_source`, `cooling_load_source`, or both. To supply a signed combined load,
use `total_load_source` alone. Combining it with either separate source is a validation error.

Standalone one-building sizing requires `heat_pump_cop` on each supplied load source. When heating and
cooling occur in the same hour, sizing applies each mode's COP before combining ground heat extraction and rejection.

Separate heating and cooling series must contain non-negative values. For a signed `total_load_source` or direct GHE
`loads`, positive values represent heating or heat extraction and negative values represent cooling or heat rejection.
District simulations split a signed building load into heating and cooling before hourly simulation or hybrid aggregation.
The combined source's heat pump parameters, including any fixed-COP pump inputs, apply to both modes.

Each building can set `minimum_entering_fluid_temperature_c`, `maximum_entering_fluid_temperature_c`, or both.
District sizing uses the largest signed excess across the supplied limits. A negative value gives the margin to
the nearest limit. A district that sizes any field requires at least one network building to set a limit; without
one, sizing would select the smallest field. A district that only simulates fixed fields can omit both limits and
reports zero excess. Parametric study offsets apply only to buildings that specify the corresponding limit. The heating and cooling COP evaluation temperatures
are set separately with `heating_cop_evaluation_temperature_c` and `cooling_cop_evaluation_temperature_c`.

## Heat pump performance maps

Each object in `heat_pumps` requires `cooling_performance`, `heating_performance`,
`design_mass_flow_rate_kg_per_s`, `design_pressure_drop_pa`, and `pump_efficiency_fraction`. Design pressure loss
must be nonnegative, design mass flow rate must be positive, and pump efficiency must be above 0 and at most 1.

Both performance objects contain two quadratic curves evaluated against entering fluid temperature in C:

| Curve                       | Coefficients                                                                                    | Result                             |
| --------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------- |
| `heat_transfer_ratio_curve` | `quadratic_coefficient_per_c_squared`, `linear_coefficient_per_c`, `constant_coefficient`       | Dimensionless heat-transfer ratio. |
| `capacity_curve`            | `quadratic_coefficient_w_per_c_squared`, `linear_coefficient_w_per_c`, `constant_coefficient_w` | Heat pump capacity in W.           |

For coefficients `a`, `b`, and `c`, GHEDesigner evaluates `a * T^2 + b * T + c`. The capacity polynomial returns watts
directly; no separate reference-capacity input is used. Optional `minimum_curve_temperature_c` and
`maximum_curve_temperature_c` fields hold a curve at its endpoint value outside the fitted temperature range. An
omitted minimum defaults to 10 °C below the undisturbed ground temperature and an omitted maximum to 15 °C above it,
and the minimum, given or default, may not exceed the maximum.

A performance map represents one heat pump, and a building is modeled as an equivalent bank of identical heat pumps
operating in parallel. For each mode, **Required Part Load Ratio** is the building load divided by one heat pump's
capacity at the entering fluid temperature. It is not capped at 1; a value greater than 1 means that the load exceeds
the capacity of one heat pump. The mode-specific mass flow is the required part load ratio multiplied by
`design_mass_flow_rate_kg_per_s`. When heating and cooling occur during the same timestep, building mass flow is the
larger of the heating and cooling requirements, not their sum.

## Ground heat exchangers

Each GHE requires these fields:

- `grout`, with `thermal_conductivity_w_per_m_k` and `volumetric_heat_capacity_j_per_m3_k`.
- `pipe`, with an `arrangement` and arrangement-specific, unit-explicit geometry and material properties.
- `borehole`, with `top_depth_below_grade_m` and `diameter_m`.
- `design_volumetric_flow_rate_per_borehole_l_per_s`, which is a volumetric design flow for one borehole, not the
  entire field.
- Either `fixed_borefield` for a pre-designed field or both `borefield_layout_constraints` and `design` for sizing,
  not both.

Conductivities, heat capacities, pipe and borehole diameters, and active borehole lengths must be positive. A U-tube's
`inner_diameter_m` must be below its `outer_diameter_m`, and a coaxial pipe's diameters must increase from
`inner_pipe_inner_diameter_m` to `outer_pipe_outer_diameter_m`. Pipes must fit inside the borehole: a U-tube's
`shank_spacing_m`, the outer-wall gap between its pipes, plus two `outer_diameter_m` may not exceed the borehole
`diameter_m`; a double U-tube's four pipes overlap below a shank spacing of (sqrt(2) - 1) outer diameters; and a
coaxial `outer_pipe_outer_diameter_m` may not exceed the borehole diameter. A study's largest outer pipe diameter must
fit each field it changes in the same way. A `design` needs `minimum_active_borehole_length_m` at
or below `maximum_active_borehole_length_m`, and its minimum entering fluid temperature below its maximum, as does a
building that sets both limits.

`fixed_borefield.arrangement` is `manual` or `rectangle`. Manual fields use `active_borehole_length_m` and
`borehole_coordinates_m`. Rectangular fields use `active_borehole_length_m`, `borehole_count_x`, `borehole_count_y`,
`borehole_spacing_x_m`, and `borehole_spacing_y_m`. Fixed fields require the distance between distinct borehole
centers to be at least the borehole radius. An axis with only one borehole can use zero spacing.

Sizing constraints select a lowercase `method`: `bi_rectangle`, `bi_rectangle_constrained`, `bi_zoned_rectangle`,
`near_square`, `rectangle`, or `rowwise`. Geometry, spacing, rotation, and boundary fields use explicit `_m` or
`_degrees` suffixes.
A `rowwise` search tries rotations from `minimum_rotation_degrees` up to, but not including,
`maximum_rotation_degrees` in steps of `rotation_step_degrees`, so the minimum must be below the maximum and the step
above zero. Every spacing used to lay out boreholes, `design_volumetric_flow_rate_per_borehole_l_per_s`, and
`design.minimum_active_borehole_length_m` must be above zero, and a field's minimum spacing may not exceed any of its
maximum spacings. A rectangular `fixed_borefield` needs at least one borehole along each axis.

The optional `design.maximum_borehole_count` is a whole number of at least 1 that caps the boreholes a field may
receive, including that count. Standalone and district sizing apply it to every layout method except `rowwise`, which
sizes by spacing and rejects it. Global BUPCRS keeps only the shared layouts in which every field is within its cap.

`design.continue_if_design_unmet` decides what happens when no available field meets the EFT limits. When it is
true, standalone sizing returns the smallest or largest available field. When it is false, sizing stops with an error.
District sizing applies the flag as described under [District network](#district-network).

### GHE circulation pumps

Every GHE in a one-pipe network requires `circulation_pump` with:

- `reference_pressure_drop_pa`: pressure loss at the full GHE design flow for the borefield and local headers only.
  Distribution piping is excluded.
- `wire_to_water_efficiency_fraction`.
- `pressure_drop_multiplier`.
- `minimum_flow_fraction`.

The GHE design mass flow is derived from `design_volumetric_flow_rate_per_borehole_l_per_s`, fluid density, and the
number of boreholes. The circulation-pump reference pressure drop is applied at that total design flow.

The GHE flow columns distinguish flow provided by the district network from flow maintained locally:

- `Network Branch Mass Flow Rate [kg/s]` is the flow delivered through the GHE station branch by the network.
- `Pump Mass Flow Rate [kg/s]` is the total flow through the borefield after applying the local pump's minimum flow.
- `Local Recirculation Flow Rate [kg/s]` is the additional local flow required when network branch flow is below that
  minimum. It equals pump flow minus non-negative network branch flow and is otherwise zero.

`Pump Mass Flow Rate`, `Pump Power`, and `Local Recirculation Flow Rate` are reported only when the GHE has a configured
`circulation_pump`.

District simulation CSV files report `Total Pressure Loss [Pa]` for each building, GHE, and simulated horizontal pipe.
GHE and horizontal-pipe objects also report `Pressure Loss [Pa/m]`. GHE pressure loss is calculated with BHResist's
smooth-pipe friction model from the actual flow per borehole and the configured pipe geometry, with all boreholes
treated as parallel branches. The total includes the complete down-and-back borehole flow path, and the per-length value
is normalized by borehole depth. This reported borehole-only loss excludes local headers and is separate from
`circulation_pump.reference_pressure_drop_pa`, which represents the borefield and local headers and is used to calculate
local pump power. A parametric change in U-tube diameter changes the reported borehole loss. To study its effect on
pump electricity at a given design flow, supply a reference pressure drop for each diameter that includes the
corresponding borehole loss and local header loss.
Horizontal-pipe loss uses the mapped network segment's Darcy-Weisbach pressure loss, including configured roughness and
minor-loss coefficients, and is normalized by segment length. Building loss is the active mode's configured
`design_pressure_drop_pa`, from the heat pump map or, for a fixed-COP source, from the load source itself. In one-pipe
networks, building `Pump Power [W]` is the building flow multiplied by that loss, divided by fluid density and the
active mode's `pump_efficiency_fraction`.

## District network

`network.type` is `one_pipe` or `two_pipe`. Both use an ordered compact representation:

- `stations`: each physical component exactly once, in distribution order, as a `component_id`. At least one station
  must be a ground heat exchanger.
- `segments`: physical connections with `id`, `from_component_id`, `to_component_id`, `length_m`, and
  `minor_loss_coefficient`. Segments without a horizontal thermal model also require `diameter_m` and
  `surface_roughness_m`.
- `pumps`: pump models keyed by ID, each with `wire_to_water_efficiency_fraction`.
- `component_pumps`: component IDs mapped to IDs in `pumps`.

A segment may set `thermal_model_id` to an object in `horizontal_piping`. That linked model's pipe is the authoritative
source of hydraulic diameter and roughness as well as thermal construction; the segment must not duplicate
`diameter_m` or `surface_roughness_m`. One-pipe networks additionally require
`distribution_pump` and `mass_flow_control`. `distribution_pump` references a pump model through `pump_id`;
`mass_flow_control` requires `distribution_flow_multiplier` and
`minimum_distribution_mass_flow_rate_kg_per_s`.

The compact one-pipe representation automatically creates zero-loss station bypasses. Network flow is prescribed from
building demand rather than allocated from pressure loss. Configured pressure-loss models are used for pump power;
component pressure-loss outputs may also use component-specific calculations described above.

District CSV output identifies physical component pumps by component name. Buildings and configured GHE pumps report
`Pump Mass Flow Rate [kg/s]` and `Pump Power [W]`. One-pipe systems additionally report
`Network: Distribution Pump Mass Flow Rate [kg/s]` and `Network: Distribution Pump Power [W]`. Network totals include
`Aggregate Building Pump Mass Flow Rate [kg/s]`, `Total Building Pump Power [W]`, `Total GHE Pump Power [W]`, and
`Total Network Pump Power [W]`. The total network pump power is the sum of building, GHE, and distribution-pump power;
two-pipe systems omit the distribution-pump columns because they do not have a distribution-pump branch.

In a two-pipe network, each building pump overcomes its operating equipment loss plus the pressure rise from its
supply tap to its return tap. The governing mode is the one requesting more flow, with heating taking precedence on a
tie. Pump power uses the wire-to-water efficiency of the mapped network pump. The mains and active GHE branches set
the tap pressures. When several GHEs operate at prescribed flows, balancing absorbs excess head on lower-loss paths.

A `parametric_study` runs only on a district input with a `network`; validation rejects one in a standalone input.
It explicitly requires `study_type` and `ground_heat_exchanger_ids_to_modify`, which must name GHEs that appear as
network stations. Validation applies each `updated_topology` option to the network and reports unknown stations,
repeated moves, and cycles. `pipe_inner_outer_diameters_m` varies U-tube diameters, so it cannot target a coaxial
field. Studies of other parameters support coaxial fields and leave the pipe-diameter cells of the results blank.
Parameter value specifications also require `parameter_range` to distinguish range expansion from a literal list of
values. A range is `[start, stop, count]`. The inner and outer pipe diameters pair up, so they need the same number of
values. A `combination` study runs every combination of the parameters' values. An `enumerate` study steps through
them together, so each parameter, including the `updated_topology` options, needs the same number of values, or one.
Every value must meet the limits of the input it changes: positive grout conductivities and lengths, a length no
shorter than each sized field's `minimum_active_borehole_length_m` because it replaces the maximum, inner diameters
below their paired outer diameters, and temperature modifications that keep each building's minimum entering fluid
temperature below its maximum in every design.

If a district design exceeds a building temperature limit at maximum borehole height, sizing stops with an error when
any sized field sets `design.continue_if_design_unmet` to false. When every sized field sets it to true, sizing warns
and reports the maximum-height simulation. A parametric study selects the design with the least drilling among those
that meet the temperature limits. If all designs exceed a limit, the study stops with an error when any sized field
sets the flag to false. Otherwise it selects the smallest temperature excess and uses drilling length to break ties.

## Horizontal piping and source/sink heat exchangers

Each `horizontal_piping` object requires `trench_depth_m` and a `pipe` construction definition. Its physical length is
the `length_m` of the network segment that references it. A coupled pair also supplies `coupled_to_id`, `spacing_m`,
and `counter_flow`. With horizontal thermal simulation enabled, assign each active model to a single branch.
Each coupled model must reference its partner, and both must use the same pipe construction, segment length,
trench depth, spacing, and flow direction setting. With thermal simulation disabled, multiple branches may
use the same model for hydraulic diameter and roughness.

Each `source_sink_heat_exchangers` object requires `effectiveness_fraction`, `source_temperature_c`,
`source_mass_flow_rate_kg_per_s`, `cut_in_temperature_c`, and `cut_out_temperature_c`. Optional component `hydraulics`
uses `type: "passive"` and a paired `reference_mass_flow_rate_kg_per_s` and `reference_pressure_drop_pa` design point.
Source/sink heat exchangers are supported only in one-pipe networks, and validation rejects them in a two-pipe input.
