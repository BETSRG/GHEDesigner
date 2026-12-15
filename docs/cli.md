# Command Line Interface

This library comes with a command line interface. Once this library is [pip installed](index.md#quick-start), a new
binary executable is available with the name `ghedesigner`. The command accepts an input JSON file and, for runs that
produce output, an output directory.

```bash
$ ghedesigner --help
Usage: ghedesigner [OPTIONS] INPUT_PATH [OUTPUT_DIRECTORY]

Options:
  --version           Show the version and exit.
  --validate-only     Validate input file and exit.
  -c, --convert TEXT  Convert output to specified format. Options supported:
                      'IDF'.
  --help              Show this message and exit.
```

Run a design or simulation:

```bash
ghedesigner demos/find_design_rectangle_single_u_tube.json ./tmp
```

A single standalone GHE writes its files directly to the output directory. For multiple standalone GHEs, each field
gets a subdirectory numbered in input order. For example, fields named `North Loop` and `South` write to
`1-North_Loop/` and `2-South/`. Each subdirectory contains that field's `SimulationSummary.json`, `Gfunction.csv`,
and any sizing outputs.

For a single fixed borefield without a network, the CLI writes `Gfunction.csv` and `SimulationSummary.json` directly
to the output directory. Adding one building to that input produces the same files without reading its load series.

An input with a `network` always runs as a district and writes `<input name>.csv`, even when its stations contain no
buildings. For example, a network of fixed fields and source/sink heat exchangers is simulated hourly. The `hybrid`
load method needs at least one network building, whose loads set its time steps. Sizing a district field still
requires buildings with entering fluid temperature limits.

In a district sizing run, `Search_Summary.csv` records each BUPCRS layout descriptor or rowwise target spacing
(such as `8.367m`) under `Search: Borefield Layout Selection [-]`. During the layout search,
`Search: Objective Function Value [C]` reports excess temperature. Subsequent borehole-height sizing iterations
report their excess temperature in `Search: Excess Temperature [C]` and record zero in the objective column. The last
row is the selected design, with the excess temperature of its detailed simulation.

Each entry in the district sizing coordinates JSON records the iteration label in `name` and the coordinates
under each field ID. When a field itself is named `name`, its coordinates keep that key and the iteration
label is stored in `__iteration_name`.

The CLI stops before writing results if an output would overwrite the input JSON, any other GHEDesigner input JSON, or
a referenced load CSV, if a directory occupies an output file's path, if an output file is a link to another file, or
if an output file is read-only or its directory is not writable.
For example, choose a separate output directory for standalone sizing if your input is named `SimulationSummary.json`
or your building loads are in `Loadings.csv`.

District runs append `_results` to the input-derived CSV name if it would match another report. For example,
a sizing input named `Search_Summary.json` writes both `Search_Summary_results.csv` and `Search_Summary.csv`.

In parametric-study CSVs, the `Updated Topology` cell contains JSON. Each pair lists the moved component and
its predecessor in order. A baseline with no topology moves is recorded as `[]`, which includes every row of a study
that does not vary the topology.

Validate an input file without creating outputs:

```bash
ghedesigner --validate-only demos/find_design_rectangle_single_u_tube.json
```

Input files must use schema version 3. See the [input schema guide](input-schema.md) for the current field names, units,
and workflow-specific sections.

To convert a GHEDesigner simulation summary to EnergyPlus IDF objects, keep its g-function CSV beside the summary.
Each summary records that file's name in `g_function_file`. Summaries without it use the summary's suffix, so
`SimulationSummary_B.json` reads `Gfunction_B.csv`. The converter accepts g-function CSVs with or without a header.
It preserves the numeric precision of each response factor and requires strictly increasing log time ratios.
The following command creates `./energyplus/out.idf`. Omitting the output directory writes `out.idf` beside the
summary.

Fixed-field and sized summaries support IDF conversion. Coaxial and double-U-tube fields export the equivalent
single-U-tube borehole properties calculated by GHEDesigner, which summaries record in `idf_system`. Regenerate older
summaries without it from the original input; their physical double U-tube or coaxial pipes cannot be exported.

```bash
ghedesigner --convert IDF path/to/SimulationSummary.json ./energyplus
```
