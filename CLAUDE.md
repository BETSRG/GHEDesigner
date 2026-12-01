# CLAUDE.md

GHEDesigner is a Python package (BSD-3, OSU/ORNL/NLR) for designing and sizing ground heat exchangers (GHEs) for
ground-source heat pump systems, and for simulating/sizing district systems (buildings + 1- or 2-pipe loops + multiple
GHEs). It ships a CLI (`ghedesigner`) and a local browser GUI (`ghedesigner-gui`). User docs:
https://betsrg.github.io/GHEDesigner/ (sources in `docs/`, built with mkdocs).

## Tooling and commands

Uses **uv** (`uv_build` backend; `uv.lock` is authoritative, `poetry.lock` is stale). Python >= 3.11; CI covers
3.11–3.14 on Linux/macOS/Windows.

- Install: `uv sync` (includes the `app`, `dev`, `docs` groups by default)
- All tests: `uv run pytest -n auto` (coverage HTML goes to `htmlcov/` automatically through `addopts`)
- One test: `uv run pytest ghedesigner/tests/test_find_design_rectangle.py -k <name>`
- One demo: `uv run pytest ghedesigner/tests/test_demo_files.py -k "<demo file stem>"`
- Lint/format/type-check (same as CI): `uv run pre-commit run -a`. It runs ruff check + format (line length 120,
  config in `ruff.toml`), mypy on `ghedesigner`, typos, prettier (json/md/toml/yaml), and pyupgrade.
- CLI: `uv run ghedesigner <input.json> <output_dir>`; `--validate-only` checks the input against the schema;
  `-c IDF` converts output.
- GUI: `uv run ghedesigner-gui` (Flask; `--no-browser`, `--port`, `--debug-log`; log at `~/.ghedesigner/gui.log`)
- Docs: `uv run mkdocs serve`

## Architecture

Entry point: `ghedesigner/main.py::run()` validates the input JSON (`validate.py`, using
`schemas/ghedesigner.schema.json`), checks `schema_version == INPUT_VERSION` (`constants.py`, currently 3), and
dispatches on the input contents:

1. **GHE(s) only**: for each GHE, `ghe/manager.py::GroundHeatExchanger.init_from_dictionary` →
   `design_and_size_ghe()`. A GHE with `fixed_borefield` only computes its g-function (`get_g_function`).
2. **1 GHE + 1 building, no network**: building loads come from `heat_pump_fixed_cop.py`, then the GHE is sized as in
   case 1.
3. **`network` present**: `district_system.py::GHEHPSystem` (`size_and_simulate`, `create_output`).
4. **`network` + `parametric_study`**: `district_parametric_study.py::SystemParametricStudySupervisor`.

### Single-GHE design (`ghedesigner/ghe/`)

- `manager.py`: the high-level API. It turns input dicts into geometry constraints, design parameters, and flow
  settings, then `match`es on the geometric-constraint type to build a design object.
- `design/`: one `Design*` + `GeometricConstraints*` pair for each layout (`rectangle`, `near_square`, `birectangle`,
  `birectangle_constrained` (BUPCRS), `bizoned`, `rowwise`). Each extends `DesignBase` and has a `find_design()` that
  returns a search object.
- `search/`: sizing searches. `Bisection1D` (integer bisection over borehole count), `Bisection2D`, `BisectionZD`, and
  `RowWiseModifiedBisectionSearch`.
- `ground_heat_exchangers.py::GHE`: simulation (hybrid/hourly time step) and height sizing against min/max EFT.
- `gfunction.py`: g-functions via pygfunction (equivalent-borehole method), with interpolation over B/H.
- `boreholes/`: borehole heat exchanger models (single U, multi U, coaxial). Use `factory.get_bhe_object`. Resistance
  is computed by the multipole method through `bhresist`.
- `coordinates.py`, `shape.py`, `domains.py`, `rowwise.py`: field layout generation, polygon property boundaries and
  no-drill zones, and the RowWise placement algorithm.
- `ground_loads.py`, `hp_hybrid_loads_processor.py`: load handling and hourly → hybrid time-step conversion.
- Horizontal piping: `horizontal_pipe_heat_exchange.py`, `build_horizontal_pipe_table.py`, and
  `unified_horizontal_library.json`.

### District system

- `district_system.py` (~3.5k lines): components that subclass `BaseSimComp` (`GHX`, `Building`,
  `SourceSinkHeatExchanger`, `IsolatedHorizontalPipe`, `CoupledHorizontalPipe`). Each provides `generate_matrix` and
  `update_post_solve`. `GHEHPSystem` builds and solves the network thermal system at each time step, and handles sizing
  (BUPCRS, RowWise, or an optimizer).
- `network.py`: network graph (nodes, branches, stations), validation, and mass-flow-driven hydraulics.
- `media.py`: `Fluid` (via `secondarycoolantprops`), `Grout`, `Soil`.

### Output

`output/manager.py::OutputManager` writes `SimulationSummary.json`, text and CSV reports, and `Gfunction.csv`. District
runs write `<input stem>.csv`, plus `Search_Summary.csv` and `coordinates.json` when sizing.

### GUI (`ghedesigner/gui/`)

A Flask backend (`server.py` serves the `/api/*` routes and the static bundle; `simulation.py` runs jobs) with a
React + TypeScript + RJSF frontend in `gui/frontend/` (pnpm, Vite, Vitest).

- **The built bundle `gui/frontend/dist/` is committed** and is what the wheel ships. After changing `src/`, rebuild
  with `pnpm build` (runs tsc, vite, and `verify-dist.mjs`) and commit the new `dist/`.
- Frontend dev: `pnpm dev` (port 5173, proxies `/api` to 127.0.0.1:5055). Tests: `pnpm test`.
- GUI defaults live in `gui/frontend/src/inputDefaults.schema-v3.json`. The public schema must not define `default`s,
  and every field needs a `title` (plus units if numeric). `tests/test_gui.py` enforces this.
  `scripts/add_schema_titles.py` helps add titles.
- Bundled examples are in `gui/examples/`.

## Input schema

- `ghedesigner/schemas/ghedesigner.schema.json` (draft 7) is the single source of truth. mkdocs renders it into
  `docs/input-schema.md`.
- When you change the schema, update the demos in `demos/`, the GUI examples, and the GUI defaults to match. If a
  change breaks old inputs, bump `INPUT_VERSION`. `scripts/migrate_network_schema.py` is an example of a migration
  script.

## Tests and regression baselines

- Tests live in `ghedesigner/tests/` and use pytest with `unittest.TestCase` style (`GHEBaseTest` in
  `test_base_case.py` supplies paths and loads such as `get_atlanta_loads()`). Test data is in `tests/test_data/`.
- `test_demo_files.py` runs **every** `demos/*.json` through `main.run()`. Outputs go to
  `demo_outputs/<timestamp>/<stem>/`; the timestamp is shared across xdist workers through `conftest.py`. Results must
  match `tests/expected_demo_results.json` (borehole length within ±0.1 m, exact borehole count). An entry can be a
  list of accepted results, or carry `xfail_run`/`skip_checks`. District demos are also checked against time-series
  CSVs in `tests/test_data/<stem>.csv` (atol 1e-2).
  - A new demo needs an entry in `expected_demo_results.json`.
  - When results change on purpose, regenerate with
    `python scripts/update_demo_results.py demo_outputs/<timestamp> ghedesigner/tests/expected_demo_results.json` and
    review the diff.
- `tests/app.py` and `tests/diff_app.py` are Dash tools for plotting and comparing result CSVs by hand. They are not
  tests.

## Conventions

- SI units throughout (m, W, °C, kg/s). Shared constants are in `constants.py` and enums in `enums.py`.
- Ruff runs with many rule sets (see `ruff.toml`). Tests are allowed magic numbers and `assert`.
- Ignored output folders: `demo_outputs/`, `ghedesigner-output/`, `htmlcov/`.
- Main branch for PRs is `develop`. The PR template asks for linked issues and doc updates.
