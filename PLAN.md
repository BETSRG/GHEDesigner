# Plan: Shallow helical coil GHEs (branch `shallow_helix`)

## Context

GHEDesigner only models vertical U-tube and coaxial boreholes. It assumes a constant undisturbed ground temperature (UGT) and gets g-functions from pygfunction. We need to simulate and size fields of **shallow helical coils**, starting at a fixed 25 ft (7.62 m) length. The four changes are:

1. An **hourly UGT** (8760 values, starting Jan 1 00:00 like the loads, used directly at the borehole wall and repeated every year) replaces the constant UGT.
2. A **COMSOL single-helix g-function** (one length, covering short to long times) replaces pygfunction.
3. A **user-supplied R_b\*** (m·K/W per m of depth) replaces the multipole resistance calculation.
4. **Fixed length.** A fixed field is simulated, and "sizing" means finding the **number of helices** at that length.

Decisions agreed with the user:

- Inputs come through the JSON schema and the CLI.
- Interaction between helices in a field uses the hybrid correction `g_field = g_COMSOL + (g_pyg_field − g_pyg_single)`.
- Sizing searches over borehole count.
- The hourly UGT is used as is.

## Approach

### 1. Hourly UGT (any borehole type; required for helical)

- [media.py](ghedesigner/media.py) `Soil`: add optional `ugt_hourly: np.ndarray | None` (length 8760) and a `ugt_at_hours(hours) -> np.ndarray` method that returns `ugt_hourly[(h-1) % 8760]`, or the constant when the array is absent. `Soil.ugt` stays a scalar (the mean of the hourly data if only that is given) because fluid properties, heat-pump curves, resistance calculations and reports use it.
- [ground_heat_exchangers.py](ghedesigner/ghe/ground_heat_exchangers.py) `_simulate_detailed`: replace `tg = soil.ugt` with a per-step `tg[i]` from `ugt_at_hours(time_values)`, so `T_b(t) = T_ug(t) + ΔT_b(t)`. Superposition still holds because conduction is linear. Also store `self.tb` (absolute wall temperature), `self.tf_mean` and `self.tg_series` for output.
- Time-varying UGT breaks the HYBRID peak-load assumption. If `ugt_hourly` is set and the method is HYBRID, raise a clear error. The helical path always uses HOURLY.
- **Performance:** the hourly convolution in `_simulate_detailed` is O(n²), which is too slow for multi-year sizing searches. Add a constant-time-step branch using `scipy.signal.fftconvolve(dq, g(ln(k·3600/ts)))` (exact for a uniform hourly step) and keep the loop for HYBRID. Unit-test it against the loop on a short series.

### 2. Helical borehole model

- [enums.py](ghedesigner/enums.py): add `BHType.HELICAL`.
- New `ghedesigner/ghe/boreholes/helical_borehole.py::HelicalCoil(GHEDesignerBoreholeBase)`:
  - `calc_effective_borehole_resistance()` returns the user's R_b\*.
  - `to_single()` returns `self`.
  - It has no short-time-step model, since COMSOL covers short times.
  - It sets `t_s = H²/(9α)`.
  - `calc_pressure_loss` raises `NotImplementedError`, because the district path is out of scope.
  - It holds the COMSOL curve (`log_time`, `g`).
- [factory.py](ghedesigner/ghe/boreholes/factory.py): a `HELICAL` branch, with R_b\* and the COMSOL curve passed in through `Pipe` (`Pipe.init_helical(...)` in [pipe.py](ghedesigner/ghe/pipe.py) holding `rb_star`, the g-curve and an optional roughness and diameters for future pressure-drop work).
- `GHE.__init__` and `GHE.simulate`: when helical, skip `calc_sts_g_functions`, skip `HybridLoad` construction and skip `combine_sts_lts`. `grab_g_function` returns the helical field curve (step 3) as an `interp1d` over ln(t/ts) directly. Skip the radius correction, because the COMSOL curve already matches the real helix.

### 3. Helical g-function and field interaction

In [gfunction.py](ghedesigner/ghe/gfunction.py):

- `load_comsol_g_function(path, ...)` reads a CSV with a `ln(t/ts)` column (or time in seconds, converted using ts = H²/9α at the COMSOL length) and a `g` column. It checks that the curve covers ln(1 h/ts) to ln(sim end/ts) and raises an error otherwise (no silent extrapolation).
- `calc_helical_field_g_function(coordinates, H, D, r_b, alpha, comsol_curve)` returns `g_COMSOL + (g_pyg(field) − g_pyg(single))`. _(Superseded: implemented with a uniform heat rate to match the COMSOL boundary condition; see Implementation notes.)_ pygfunction runs with **UBWT** on equivalent vertical boreholes (same H, D, r_b = helix outer radius) at the COMSOL log-times. No pipe model is needed. For one borehole the correction is exactly zero, so the result equals the COMSOL curve. The result is wrapped in the existing `GFunction` (single height key) so downstream code is unchanged.
- Add one dispatcher, `build_g_function(bhe_type, ...)`, that routes helical to the function above and everything else to the existing `calc_g_func_for_multiple_lengths`. Replace the direct calls in [bisection_1d.py](ghedesigner/ghe/search/bisection_1d.py) (×2), [search/rowwise.py](ghedesigner/ghe/search/rowwise.py), [manager.py](ghedesigner/ghe/manager.py) `initialize_pre_designed_ghe`, and `GHE.compute_g_functions` (a no-op for helical).

### 4. Fixed-length simulation and count sizing

- [manager.py](ghedesigner/ghe/manager.py):
  - `init_from_dictionary` parses the helical pipe block and the hourly UGT.
  - Add `simulate_fixed_borefield(ghe_dict, end_month)`. It calls `initialize_pre_designed_ghe` with the loads, then `current_ghe.simulate(HOURLY)`.
  - `design_and_size_ghe` for helical: force `min_height = max_height = fixed length`, pass `method=HOURLY` instead of the hardcoded HYBRID, and **skip** the final `compute_g_functions` and `size()`. The bisection search then only chooses the borehole count.
- [main.py](ghedesigner/main.py): a GHE with `fixed_borefield` **and** `loads` runs `simulate_fixed_borefield` and writes outputs. A GHE with `fixed_borefield` and no loads keeps today's g-function-only behaviour; no current demo has both.
- [output/manager.py](ghedesigner/output/manager.py): add `T_ug [C]`, `T_b [C]` and `T_f,mean [C]` to `TimeDependentValues.csv` next to the existing HP EFT. Add helical R_b\* and the UGT source to `SimulationSummary.json`. The text report says "COMSOL g-function" instead of the pygfunction details.

### 5. Schema, docs, demos

- [ghedesigner.schema.json](ghedesigner/schemas/ghedesigner.schema.json):
  - Add a `helical` pipe arrangement branch with:
    - `effective_borehole_thermal_resistance_m_k_per_w` (required)
    - `g_function`: `{file_path, log_time_column | time_seconds_column, g_column}` (required)
    - optional `outer_diameter_m` (used as r_b for the interaction term; otherwise the borehole diameter)
  - In `soil`, add optional `hourly_undisturbed_ground_temperature: {file_path, column_name | column_number}` (8760 rows, °C), make the scalar UGT optional when that is present, and add `title`s.
  - Add no `default`s; [test_gui.py](ghedesigner/tests/test_gui.py) enforces titles, units and no defaults.
- Validation in [validate.py](ghedesigner/validate.py) and the manager checks:
  - the UGT series has exactly 8760 values
  - a helical GHE requires the hourly UGT
  - helical cannot be used in a `network` (clear error for now)
- Demos:
  - `demos/simulate_helical_single_25ft.json`: 1 helix, `fixed_borefield`, 7.62 m, loads, hourly UGT, COMSOL curve.
  - `demos/find_design_helical_rectangle_25ft.json`: count sizing.
  - Add their data files under `demos/`, entries in `expected_demo_results.json`, and a time-series baseline in `tests/test_data/` once validated.
- Update [docs/input-schema.md](docs/input-schema.md) (auto-generated) and add a short section to [docs/examples.md](docs/examples.md).

## Assumptions to confirm when the COMSOL files arrive

- The COMSOL g is the **borehole-wall-referenced** response per metre of depth, `T_b − T_ug = q'/(2πk)·g`, and R_b\* links the mean fluid temperature to the wall (`T_f = T_b + q'·R_b*`). If COMSOL's g is instead referenced to the fluid temperature, set R_b\* to 0 in the model.
- COMSOL modelled the ground surface as a fixed perturbation temperature (Dirichlet, ΔT = 0), which is consistent with superposing it on T_ug(t).
- ts uses the soil α from the input and the 7.62 m length.

## Execution order and commits (on `shallow_helix`)

First, copy this plan to `PLAN.md` at the repo root. Then commit after each chunk, once ruff and the relevant tests pass for that chunk:

1. `PLAN.md`: add the helical coil implementation plan.
2. Hourly UGT in `Soil`, plus per-step `tg` in `_simulate_detailed` and the HYBRID guard, with tests.
3. FFT convolution for constant-time-step HOURLY simulation, with an equivalence test.
4. `BHType.HELICAL`, `HelicalCoil` BHE, `Pipe.init_helical`, factory branch, and the GHE bypasses for STS and HybridLoad.
5. COMSOL g-function loader, hybrid field-interaction g-function, and the `build_g_function` dispatcher wired into the searches and manager.
6. Manager fixed-borefield simulation, the main.py dispatch, and count-only sizing for helical.
7. Output columns (T_ug, T_b, T_f) and summary fields.
8. Schema, validation, docs, demos and expected results.

## Verification

- **Unit tests** (new `tests/test_helical.py`):
  - The FFT convolution matches the loop within 1e-9 on a 2000 h series.
  - `ugt_at_hours` wraps correctly at 8760.
  - A single-borehole helical field g equals the COMSOL curve, and a 2×2 field g is greater than or equal to it.
  - A constant hourly UGT reproduces the scalar-UGT HOURLY results for an existing U-tube case.
  - Helical with HYBRID raises an error.
- **COMSOL comparison** (the acceptance test): run `uv run ghedesigner demos/simulate_helical_single_25ft.json out/` and compare `TimeDependentValues.csv` HP EFT and T_b hour by hour with the COMSOL export. Report max/mean absolute error and RMSE for each quantity. Once the tolerance is agreed, store COMSOL data as a regression baseline in `tests/test_data/` and turn the comparison into a pytest.
- **Sizing:** run the helical rectangle demo and check that the chosen count is the smallest field whose hourly EFT stays within min/max, by simulating count−1 and count.
- **Regression:** `uv run pytest -n auto` (existing demo baselines unchanged) and `uv run pre-commit run -a`.

## Implementation notes (deviations from the plan)

- No separate `build_g_function` dispatcher: `calc_g_func_for_multiple_lengths` routes `BHType.HELICAL` itself, so
  every existing call site (searches, manager, GHE) works unchanged.
- **Field interaction uses uniform heat rate, not UBWT.** The COMSOL single-coil g-function is computed with a uniform
  heat rate, so the interaction uses the same boundary condition:
  `g_field = g_COMSOL + (1/N) Σᵢ Σⱼ≠ᵢ FLS(t, dᵢⱼ)`. Under uniform heat rates this superposition is exact: the field
  response is each coil's own response plus its neighbors' finite line source responses. The only approximation is
  treating each neighboring coil as an equivalent vertical line source of the same length and burial depth. The
  UBWT difference `g_pyg_field − g_pyg_single` originally planned here would have mixed boundary conditions. It also
  predicts roughly 30–40% less long-time interaction than uniform heat rate, so uniform heat rate is the more
  conservative choice for sizing.
- The finite line source terms come from pygfunction's `finite_line_source_vectorized` (real and image sources). They
  are evaluated directly at the COMSOL time points, grouped by unique coil-to-coil distance, and cached per distance
  across the trial fields of a sizing search. This also avoids pygfunction's g-function solver, which is numerically
  unstable for short (7.6 m) boreholes on dense time grids (values of 1e15 or sign flips). No log-time grid
  interpolation or fallback is needed.
- The single-coil COMSOL comparison cannot validate the interaction term, because it is zero for one coil. A
  multi-coil COMSOL run (even 2 coils) is needed to check it.
- R_b\* and the COMSOL curve sit in the `pipe` block (`arrangement: "helical"`), and the g-function file has its own
  `coil_active_length_m`. Columns are referenced by header name only. The `grout` block is still required by the
  schema even though helical coils do not use it.
- Fixed-borefield simulations run for `simulation_control.sizing_years`.
- The helical demos use synthetic placeholder inputs (finite line source g-function, sinusoidal UGT) until the COMSOL
  data is available.
