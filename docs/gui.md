# Graphical input editor

Launch the local editor after installing GHEDesigner:

```bash
ghedesigner-gui
```

The command starts a service on the local computer and opens it in the default browser. Use `--no-browser` to suppress
automatic opening, `--port` to select a port, or `--host` to select a network interface.

The service writes a rotating diagnostic log to `~/.ghedesigner/gui.log` and prints the resolved path at startup. The
log includes request identifiers and timings, validation timings, example loads, browser exceptions, failed requests,
and detected browser event-loop stalls. It retains three 5 MB backups. Use `--debug-log` for successful browser events
and detailed validation timings, or `--log-file PATH` to select another location. When reporting an apparent hang,
include the log section from `session_started` through the stalled interaction.

The editor can open, validate, save, and export ordinary
[version 3 GHEDesigner JSON files](input-schema.md). Guided forms cover fluid, soil, simulation controls, and every
field of each physical component. Component collections are edited one item at a time so variant-heavy GHE schemas
remain responsive; changes are staged until **Apply section** or **Apply component** is selected. A complete guarded
raw JSON view remains available for final review. **Apply section**, **Apply component**, and **Apply JSON** save the
staged changes and advance to the next step in the selected workflow.

Suggested starting values used when the GUI creates a document, workflow, component, or network segment are maintained
in a GUI-only versioned defaults file. The GUI writes every selected value into the document. Exported JSON files do
not depend on schema defaults or hidden runtime fallbacks.

Guided forms display the schema's natural-language `title` for every field, including engineering-specific names such
as **Design flow per borehole** and **Volumetric heat capacity**. Exported JSON and the raw JSON view continue to use
the canonical machine-readable property names, so changing a display label never changes the input-file format.
The seasonal ground-temperature model appears last in the Soil form only when horizontal heat transfer is enabled and
at least one horizontal-piping component makes the model necessary.
Every load-file path includes a **Browse…** button that opens the operating system's file chooser on the computer
running `ghedesigner-gui`; the path remains directly editable when a relative or not-yet-created path is preferred.

## Workflow modes

The home page distinguishes five execution paths: standalone GHE design, g-function calculation,
one-building/one-GHE design, district-system sizing, and district-system simulation with pre-designed GHEs. Opening an
existing input selects the matching workflow automatically. Select the combined GHEDesigner logo and title in the
upper-left corner to return home and choose another workflow. The selected workflow is an editor concern and is not
stored as non-schema metadata in the exported JSON.

The district sidebar shows **HP Performance** when variable COP is enabled, a building references a heat pump map,
or the input contains a map library. This includes constant-COP runs that evaluate a map at a fixed temperature. Sizing workflows expose geometry, design
limits, and search controls, while simulation and g-function workflows expose pre-designed borefield geometry.
Choosing another workflow removes the inputs it does not use, after listing them for confirmation: the borefield inputs
of the other kind, since a GHE is either pre-designed or sized; GHE ground loads, which only standalone sizing reads;
and the network, its components and any `parametric_study` when leaving a district workflow.
Workflow readiness checks supplement JSON schema and topology validation so an incomplete but structurally valid draft
cannot be run or exported. As on the command line, a district network may have no buildings, and district sizing may
keep some fields pre-designed. Standalone sizing likewise computes the g-function of a pre-designed field beside the
fields it sizes, and an input whose fields are all pre-designed opens as g-function calculation even with a building,
which the run ignores. The sizing forms edit only sizing inputs, so edit a pre-designed field of such an input in the
raw JSON view.

## Network editing

Compact one-pipe and two-pipe inputs use an ordered station editor. It controls station order, distribution segments,
explicit pipe properties, and the one-pipe distribution flow rule. One-pipe station bypasses are generated
automatically as zero-loss paths. A read-only topology preview shows the physical components and their distribution
order. Solver-only nodes, bypasses, and pump branches are intentionally hidden from this view.

## Validation and export

Schema and topology validation run while the document is edited. Diagnostics include the JSON pointer, source, and
suggested corrections. Drafts may be saved at any time; export is enabled only when the document is valid. The editor
also prevents a simulation from starting until these diagnostics are resolved.

## Running a simulation

Open **Run simulation** at the bottom of the sidebar, enter the output directory on the computer running the GUI or use
**Browse…** to select it, and then select the page's **Run simulation** button. Relative output paths are resolved from
the directory where `ghedesigner-gui` was launched. The run executes in a separate process so the editor remains
responsive. The page shows the current status, elapsed time, process output, exit status, and resolved output path; an
active run can be cancelled. Only one simulation can run from a GUI process at a time.

The editor runs the current input, including unsaved edits. When the run reads load CSVs through relative paths, select
the folder containing the JSON file under **Input JSON directory**. The browser supplies only the filename. GHEDesigner
resolves the paths in its temporary run copy and keeps the relative paths in the editor and exported JSON. A standalone
fixed field does not read load files, so its relative load paths need the folder only when a file shares a name with an
output, such as `Gfunction.csv`: only the folder shows whether the output would replace it. Network results are named
after the input JSON, so a network input saved as `district.json` needs the folder for an unused relative load file
named `district.csv`. A load file may also be a link to an output under another name, so a run that would replace
existing outputs needs the folder whenever the input has relative load paths, or an empty output directory.

The run stops before writing results if an output would replace a load file or any GHEDesigner input JSON, including
one in a field's results folder. For example, a model saved as `SimulationSummary.json` cannot be run with its own
folder as the output directory. An earlier run's `SimulationSummary.json` is not an input, so a repeated run replaces
it.

## Frontend development

The frontend source is in `ghedesigner/gui/frontend`. Install its JavaScript dependencies and build the packaged static
assets with:

```bash
cd ghedesigner/gui/frontend
pnpm install
pnpm build
```

For live development, run `pnpm dev` and launch the Python service on port 5055 with
`ghedesigner-gui --no-browser --port 5055`.
