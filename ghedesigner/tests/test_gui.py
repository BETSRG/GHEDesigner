from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from ghedesigner.gui.file_picker import PathKind
from ghedesigner.gui.log import LOGGER, configure_gui_logging
from ghedesigner.gui.server import create_app
from ghedesigner.gui.simulation import relative_load_csv_sources, requires_input_directory
from ghedesigner.utilities import get_loads, load_input_file
from ghedesigner.validate import validate_input_data, validate_input_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMOS_DIRECTORY = PROJECT_ROOT / "demos"


def _demo(name: str) -> dict:
    return json.loads((DEMOS_DIRECTORY / name).read_text())


def _successful_simulation_command(_input_path: Path, output_directory: Path) -> list[str]:
    script = (
        "from pathlib import Path; import sys; Path(sys.argv[1], 'result.txt').write_text('done'); print('fake run')"
    )
    return [sys.executable, "-c", script, str(output_directory)]


def _slow_simulation_command(_input_path: Path, _output_directory: Path) -> list[str]:
    return [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]


def _wait_for_job(client, job_id: str, terminal_statuses: set[str] | None = None, timeout: float = 5) -> dict:
    terminal_statuses = terminal_statuses or {"completed", "failed", "cancelled"}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/simulations/{job_id}")
        assert response.status_code == 200
        job = response.get_json()
        if job["status"] in terminal_statuses:
            return job
        time.sleep(0.01)
    pytest.fail("Simulation job did not reach a terminal status.")
    raise AssertionError


def test_validate_input_data_returns_structured_diagnostics() -> None:
    diagnostics = validate_input_data({"version": 4})

    assert diagnostics
    assert diagnostics[0].severity == "error"
    assert diagnostics[0].pointer.startswith("/")
    assert diagnostics[0].source == "schema"


def test_gui_serves_assets_and_api(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<main>GHEDesigner editor</main>")
    app = create_app(tmp_path)
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert b"GHEDesigner editor" in client.get("/network").data
    health = client.get("/api/health")
    assert health.get_json() == {"status": "ok"}
    assert health.headers["X-GHEDesigner-Request-ID"]
    assert "$defs" in client.get("/api/schema").get_json()
    assert client.get("/api/examples/not-an-example.json").status_code == 404


def test_gui_schema_gives_every_field_a_natural_language_title() -> None:
    schema = create_app().test_client().get("/api/schema").get_json()
    missing: list[str] = []
    untitled_variants: list[str] = []
    titles: list[str] = []

    def inspect(value: object, path: str = "") -> None:
        if isinstance(value, dict):
            properties = value.get("properties")
            if isinstance(properties, dict):
                for name, field_schema in properties.items():
                    field_path = f"{path}/properties/{name}"
                    if not isinstance(field_schema, dict) or not isinstance(field_schema.get("title"), str):
                        missing.append(field_path)
                    else:
                        titles.append(field_schema["title"])
            for keyword in ("oneOf", "anyOf"):
                variants = value.get(keyword)
                if isinstance(variants, list):
                    for index, variant in enumerate(variants):
                        if isinstance(variant, dict) and not isinstance(variant.get("title"), str):
                            untitled_variants.append(f"{path}/{keyword}/{index}")
            for name, child in value.items():
                inspect(child, f"{path}/{name}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, f"{path}/{index}")

    inspect(schema)

    assert schema["title"] == "GHEDesigner input file"
    assert all(definition.get("title") for definition in schema["$defs"].values())
    assert missing == []
    assert untitled_variants == []
    assert all("_" not in title for title in titles)
    assert schema["$defs"]["volumetric_heat_capacity_j_per_m3_k"]["title"] == "Volumetric heat capacity"
    assert (
        schema["properties"]["ground_heat_exchangers"]["additionalProperties"]["properties"][
            "design_volumetric_flow_rate_per_borehole_l_per_s"
        ]["title"]
        == "Design flow per borehole"
    )
    assert schema["properties"]["fluid"]["properties"]["concentration_percent"]["title"] == ("Antifreeze concentration")
    assert schema["$defs"]["file_path"]["format"] == "file-path"


def test_public_input_schema_does_not_define_defaults() -> None:
    schema = create_app().test_client().get("/api/schema").get_json()
    default_paths: list[str] = []

    def inspect(value: object, path: str = "") -> None:
        if isinstance(value, dict):
            if "default" in value:
                default_paths.append(path or "/")
            for name, child in value.items():
                inspect(child, f"{path}/{name}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, f"{path}/{index}")

    inspect(schema)

    assert default_paths == []


def test_gui_schema_gives_every_numeric_field_units() -> None:
    schema = create_app().test_client().get("/api/schema").get_json()
    missing: list[str] = []

    def is_numeric(field_schema: dict) -> bool:
        field_type = field_schema.get("type")
        if field_type in {"integer", "number"}:
            return True
        items = field_schema.get("items")
        return field_type == "array" and isinstance(items, dict) and is_numeric(items)

    def inspect(value: object, path: str = "") -> None:
        if isinstance(value, dict):
            if isinstance(value.get("title"), str) and is_numeric(value):
                description = value.get("description")
                if not isinstance(description, str) or "Units:" not in description:
                    missing.append(path)
            for name, child in value.items():
                inspect(child, f"{path}/{name}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect(child, f"{path}/{index}")

    inspect(schema)

    assert missing == []
    assert schema["$defs"]["volumetric_heat_capacity_j_per_m3_k"]["description"].endswith(
        "Units: joules per cubic meter-kelvin (J/m³·K)."
    )
    assert schema["$defs"]["ground_temperature_model"]["properties"]["annual_phase_lag_days"]["description"].endswith(
        "Units: days."
    )
    assert schema["$defs"]["network_pump"]["required"] == ["wire_to_water_efficiency_fraction"]


def test_gui_schema_exposes_only_prescribed_flow_network_inputs() -> None:
    schema = create_app().test_client().get("/api/schema").get_json()

    assert "hydraulic_mode" not in schema["$defs"]["compact_network"]["properties"]
    assert "control" not in schema["$defs"]["pump_hydraulics"]["properties"]
    assert "maximum_pressure" not in schema["$defs"]["network_pump"]["properties"]
    assert "pressure_curve" not in schema["$defs"]["network_pump"]["properties"]
    assert "minimum_speed_fraction" not in schema["$defs"]["network_pump"]["properties"]
    assert "maximum_speed_fraction" not in schema["$defs"]["network_pump"]["properties"]
    assert "passive_components" not in schema["$defs"]["compact_network"]["properties"]
    assert "bypass_components" not in schema["$defs"]["compact_network"]["properties"]
    assert "graph_network" not in schema["$defs"]
    assert "network_pipe" not in schema["properties"]
    assert "circulation_pump" not in schema["properties"]
    assert "bypass" not in schema["properties"]


def test_single_u_tube_schema_omits_redundant_pipe_count() -> None:
    schema = create_app().test_client().get("/api/schema").get_json()
    single_u_tube = next(
        option
        for option in schema["$defs"]["pipe"]["oneOf"]
        if option["properties"]["arrangement"].get("const") == "single_u_tube"
    )

    assert "num_pipes" not in single_u_tube["properties"]


def test_gui_chooses_files_and_directories_on_the_local_computer() -> None:
    calls: list[tuple[PathKind, str | None]] = []

    def choose(kind: PathKind, initial_path: str | None = None) -> str | None:
        calls.append((kind, initial_path))
        return "/data/loads.csv" if kind == "file" else None

    client = create_app(path_chooser=choose).test_client()

    selected = client.post("/api/choose-path", json={"kind": "file", "initial_path": "/data/old.csv"})
    cancelled = client.post("/api/choose-path", json={"kind": "directory", "initial_path": "/output"})

    assert selected.status_code == 200
    assert selected.get_json() == {"path": "/data/loads.csv"}
    assert cancelled.status_code == 200
    assert cancelled.get_json() == {"path": None}
    assert calls == [("file", "/data/old.csv"), ("directory", "/output")]


def test_gui_rejects_remote_path_chooser_requests() -> None:
    client = create_app().test_client()

    response = client.post(
        "/api/choose-path",
        json={"kind": "file"},
        environ_base={"REMOTE_ADDR": "192.0.2.10"},
    )

    assert response.status_code == 403


def test_gui_opens_the_selected_output_directory(tmp_path: Path) -> None:
    opened: list[Path] = []
    output_directory = tmp_path / "new-output"

    def open_selected_directory(directory: Path) -> None:
        opened.append(directory)

    client = create_app(directory_opener=open_selected_directory).test_client()

    response = client.post("/api/open-directory", json={"path": str(output_directory)})

    assert response.status_code == 200
    assert response.get_json() == {"path": str(output_directory)}
    assert output_directory.is_dir()
    assert opened == [output_directory]


def test_gui_rejects_remote_directory_open_requests(tmp_path: Path) -> None:
    client = create_app(directory_opener=lambda _path: None).test_client()

    response = client.post(
        "/api/open-directory",
        json={"path": str(tmp_path)},
        environ_base={"REMOTE_ADDR": "192.0.2.10"},
    )

    assert response.status_code == 403


def test_gui_includes_packaged_examples() -> None:
    client = create_app().test_client()

    response = client.get("/api/examples/pre_designed_manual.json")

    assert response.status_code == 200
    assert response.get_json()["schema_version"] == 3


def test_packaged_examples_resolve_to_packaged_load_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ghedesigner.gui.server.DEMOS_DIRECTORY", Path("/not-installed"))
    client = create_app().test_client()

    for name in (
        "simulate_1_pipe_1_ghe_1_bldg_district.json",
        "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json",
    ):
        response = client.get(f"/api/examples/{name}")

        assert response.status_code == 200
        first_building = next(iter(response.get_json()["buildings"].values()))
        load_path = Path(first_building["heating_load_source"]["file_path"])
        assert load_path.is_absolute()
        assert load_path.is_file()


def test_gui_resolves_example_load_paths_before_returning_document() -> None:
    client = create_app().test_client()

    response = client.get("/api/examples/Network_Sizing_3GHE_6HP_RowWise.json")

    assert response.status_code == 200
    document = response.get_json()
    load_path = Path(document["buildings"]["bldg_1_zone_1"]["heating_load_source"]["file_path"])
    assert load_path.is_absolute()
    assert load_path == (DEMOS_DIRECTORY / "../ghedesigner/tests/test_data/Test_Case_1_Loads.csv").resolve()
    assert load_path.is_file()
    stored_path = _demo("Network_Sizing_3GHE_6HP_RowWise.json")["buildings"]["bldg_1_zone_1"]["heating_load_source"][
        "file_path"
    ]
    assert not Path(stored_path).is_absolute()


def test_gui_classifies_examples_by_workflow() -> None:
    examples = create_app().test_client().get("/api/examples").get_json()
    workflows = {example["name"]: example["workflow_mode"] for example in examples}

    assert workflows["pre_designed_manual.json"] == "g_function"
    assert workflows["find_design_rectangle_single_u_tube.json"] == "standalone_design"
    assert workflows["simulate_1_pipe_1_ghe_1_bldg_district.json"] == "district_simulation"
    assert workflows["simulate_1_pipe_1_ghe_1_bldg_medium_constant_load_district.json"] == "district_simulation"


def test_packaged_gui_has_pre_module_startup_diagnostics() -> None:
    response = create_app().test_client().get("/")

    assert response.status_code == 200
    assert b"browser_startup_failed" in response.data


def test_gui_disables_browser_caching_for_frontend_assets(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<main>Editor</main>")
    (tmp_path / "application.js").write_text("console.log('loaded');")
    (tmp_path / "asset.unknown").write_text("uncategorized asset")
    client = create_app(tmp_path).test_client()

    assert client.get("/").headers["Cache-Control"] == "no-store"
    assert client.get("/application.js").headers["Cache-Control"] == "no-store"
    assert client.get("/asset.unknown").headers["Cache-Control"] == "no-store"


def test_gui_validation_reports_bad_request() -> None:
    client = create_app().test_client()

    response = client.post("/api/validate", data="[]", content_type="application/json")

    assert response.status_code == 400
    assert response.get_json()["valid"] is False


def test_gui_accepts_browser_diagnostics() -> None:
    client = create_app().test_client()

    response = client.post(
        "/api/client-log",
        json={"level": "warning", "event": "browser_event_loop_stall", "details": {"delay_ms": 4200}},
    )

    assert response.status_code == 204


def test_gui_runs_simulation_without_blocking_request_thread(tmp_path: Path) -> None:
    app = create_app(simulation_command_factory=_successful_simulation_command)
    client = app.test_client()

    started = client.post(
        "/api/simulations",
        json={
            "document": _demo("pre_designed_manual.json"),
            "output_directory": str(tmp_path / "output"),
            "input_name": "edited-input.json",
        },
    )

    assert started.status_code == 202
    assert started.get_json()["status"] in {"queued", "running"}
    job = _wait_for_job(client, started.get_json()["id"])
    assert job["status"] == "completed"
    assert job["return_code"] == 0
    assert "fake run" in job["output"]
    assert (tmp_path / "output" / "result.txt").read_text() == "done"
    app.extensions["ghedesigner_simulations"].shutdown()


@pytest.mark.parametrize(
    ("demo", "collection", "key"),
    [
        ("find_design_bi_rectangle_constrained_single_u_tube_loads_path.json", "ground_heat_exchangers", "loads"),
        ("find_design_rectangle_single_u_tube_bldg_loads.json", "buildings", "total_load_source"),
        ("simulate_1_pipe_1_ghe_1_bldg_district.json", "buildings", "heating_load_source"),
    ],
)
def test_gui_resolves_relative_loads_in_run_copy(tmp_path: Path, demo: str, collection: str, key: str) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    document = _demo(demo)
    component = next(iter(document[collection].values()))
    component.setdefault(key, {"column_number": 0, "value_units": "W"})["file_path"] = "../loads.csv"
    if "cooling_load_source" in component:
        component["cooling_load_source"]["file_path"] = str(tmp_path / "cooling.csv")
    staged = {}

    def capture_input(input_path: Path, output_directory: Path) -> list[str]:
        staged.update(json.loads(input_path.read_text()))
        return _successful_simulation_command(input_path, output_directory)

    client = create_app(simulation_command_factory=capture_input).test_client()
    assert client.post("/api/validate", json=document).get_json()["requires_input_directory"]
    request = {"document": document, "output_directory": str(tmp_path / "output")}
    for base in (None, str(tmp_path / "missing")):
        rejected = client.post("/api/simulations", json={**request, "input_directory": base})
        assert rejected.status_code == 422
        assert "input json directory" in rejected.get_json()["error"].lower()
    assert not (tmp_path / "output").exists()

    started = client.post("/api/simulations", json={**request, "input_directory": str(model_dir)})
    assert started.status_code == 202
    assert _wait_for_job(client, started.get_json()["id"])["status"] == "completed"
    expected = json.loads(json.dumps(document))
    next(iter(expected[collection].values()))[key]["file_path"] = str(tmp_path / "loads.csv")
    assert staged == expected
    assert not client.post("/api/validate", json=staged).get_json()["requires_input_directory"]


def _set_unused_loads(document: dict, collection: str, file_path: str) -> None:
    source = {"file_path": file_path, "column_number": 0, "value_units": "W"}
    if collection == "buildings":
        document["buildings"] = {"building1": {"total_load_source": source}}
    else:
        next(iter(document["ground_heat_exchangers"].values()))["loads"] = source


@pytest.mark.parametrize("collection", ["ground_heat_exchangers", "buildings"])
def test_gui_runs_fixed_field_without_resolving_unused_loads(tmp_path: Path, collection: str) -> None:
    document = _demo("pre_designed_manual.json")
    _set_unused_loads(document, collection, "loads.csv")
    app = create_app()
    client = app.test_client()
    assert not client.post("/api/validate", json=document).get_json()["requires_input_directory"]

    results = tmp_path / "results"
    started = client.post("/api/simulations", json={"document": document, "output_directory": str(results)})
    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 0, job["output"]
    assert (results / "Gfunction.csv").is_file()
    app.extensions["ghedesigner_simulations"].shutdown()


@pytest.mark.parametrize("collection", ["ground_heat_exchangers", "buildings"])
def test_gui_protects_unused_load_file_named_like_an_output(tmp_path: Path, collection: str) -> None:
    document = _demo("pre_designed_manual.json")
    _set_unused_loads(document, collection, "results/Gfunction.csv")
    project = tmp_path / "project"
    loads = project / "results" / "Gfunction.csv"
    loads.parent.mkdir(parents=True)
    loads.write_text("original\n")
    app = create_app()
    client = app.test_client()
    # The run does not read the file, but only the input JSON directory shows whether an output would replace it.
    assert client.post("/api/validate", json=document).get_json()["requires_input_directory"]
    request = {"document": document, "output_directory": str(loads.parent)}
    rejected = client.post("/api/simulations", json=request)
    assert rejected.status_code == 422
    assert "input json directory" in rejected.get_json()["error"].lower()

    started = client.post("/api/simulations", json={**request, "input_directory": str(project)})
    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 1
    assert "would overwrite input file" in job["output"]
    assert loads.read_text() == "original\n"
    app.extensions["ghedesigner_simulations"].shutdown()


@pytest.mark.parametrize("collection", ["ground_heat_exchangers", "buildings"])
def test_gui_protects_unused_load_file_linked_to_an_output(tmp_path: Path, collection: str) -> None:
    document = _demo("pre_designed_manual.json")
    _set_unused_loads(document, collection, "loads.csv")
    project = tmp_path / "project"
    project.mkdir()
    results = tmp_path / "results"
    results.mkdir()
    # The load file's name differs from the output's, so only the input JSON directory shows that they are one file.
    target = results / "Gfunction.csv"
    target.write_text("original\n")
    (project / "loads.csv").symlink_to(target)
    app = create_app()
    client = app.test_client()
    request = {"document": document, "output_directory": str(results), "input_name": "model.json"}

    rejected = client.post("/api/simulations", json=request)
    assert rejected.status_code == 422
    assert "input json directory" in rejected.get_json()["error"].lower()
    assert target.read_text() == "original\n"
    assert rejected.get_json()["requires_input_directory"] is True

    started = client.post("/api/simulations", json={**request, "input_directory": str(project)})
    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 1
    assert "would overwrite input file" in job["output"]
    assert target.read_text() == "original\n"

    # An empty output directory holds nothing the run could replace.
    started = client.post("/api/simulations", json={**request, "output_directory": str(tmp_path / "fresh")})
    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 0, job["output"]
    app.extensions["ghedesigner_simulations"].shutdown()


def test_network_results_named_after_input_may_share_an_unused_load_file_name() -> None:
    document = _demo("simulate_1_pipe_1_ghe_1_bldg_district.json")
    for building in document["buildings"].values():
        for key in ("heating_load_source", "cooling_load_source", "total_load_source"):
            if key in building:
                building[key]["file_path"] = str(DEMOS_DIRECTORY / building[key]["file_path"])
    _set_unused_loads(document, "ground_heat_exchangers", "district.csv")
    assert not any(relative_load_csv_sources(document))
    assert requires_input_directory(document)
    assert requires_input_directory(document, "district.json")
    assert not requires_input_directory(document, "other.json")


@pytest.mark.parametrize(
    ("query", "required"),
    [
        ("", True),
        ("?input_name=district.json", True),
        ("?input_name=district", True),
        ("?input_name=other.json", False),
    ],
)
def test_gui_validation_uses_input_name_to_find_unused_load_conflicts(query: str, required: bool) -> None:
    document = _demo("simulate_1_pipe_1_ghe_1_bldg_district.json")
    for building in document["buildings"].values():
        for key in ("heating_load_source", "cooling_load_source", "total_load_source"):
            if key in building:
                building[key]["file_path"] = str(DEMOS_DIRECTORY / building[key]["file_path"])
    # The run does not read this file, which only the network results of an input named district.json replace.
    _set_unused_loads(document, "ground_heat_exchangers", "district.csv")
    client = create_app().test_client()

    result = client.post(f"/api/validate{query}", json=document).get_json()

    assert result["valid"], result["diagnostics"]
    assert result["requires_input_directory"] is required


def test_home_relative_load_path_works_from_gui_run_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    document = _demo("find_design_rectangle_single_u_tube_bldg_loads.json")
    building = next(iter(document["buildings"].values()))
    source = building["total_load_source"]
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("USERPROFILE" if os.name == "nt" else "HOME", str(home_dir))
    csv_path = home_dir / "loads.csv"
    csv_path.write_bytes((DEMOS_DIRECTORY / source["file_path"]).read_bytes())
    source["file_path"] = "~/loads.csv"

    def check_input(input_path: Path, output_directory: Path) -> list[str]:
        validate_input_file(input_path)
        run_source = next(iter(load_input_file(input_path)["buildings"].values()))["total_load_source"]
        assert Path(run_source["file_path"]).samefile(csv_path)
        assert len(get_loads("building", "total_load_source", run_source)) == 8760
        return _successful_simulation_command(input_path, output_directory)

    client = create_app(simulation_command_factory=check_input).test_client()
    assert not client.post("/api/validate", json=document).get_json()["requires_input_directory"]
    started = client.post("/api/simulations", json={"document": document, "output_directory": str(tmp_path)})
    assert started.status_code == 202
    assert _wait_for_job(client, started.get_json()["id"])["status"] == "completed"


# A folder name may contain the platform's path-list separator, such as "project:site" on macOS.
@pytest.mark.parametrize("folder", ["project", f"project{os.pathsep}site"])
def test_gui_run_does_not_overwrite_original_input_json(tmp_path: Path, folder: str) -> None:
    document_text = json.dumps(_demo("pre_designed_manual.json"))
    directory = tmp_path / folder
    directory.mkdir()
    original = directory / "SimulationSummary.json"
    original.write_text(document_text)
    app = create_app()
    client = app.test_client()

    started = client.post(
        "/api/simulations",
        json={"document": json.loads(document_text), "output_directory": str(directory), "input_name": original.name},
    )

    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 1
    assert "would overwrite input file" in job["output"]
    assert original.read_text() == document_text
    assert not (directory / "Gfunction.csv").exists()
    app.extensions["ghedesigner_simulations"].shutdown()


# The GUI opens an input saved with a byte-order mark, since the browser drops the mark when it reads the file.
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_gui_run_does_not_overwrite_input_json_in_a_field_folder(tmp_path: Path, encoding: str) -> None:
    document = _demo("pre_designed_manual.json")
    (field,) = document["ground_heat_exchangers"].values()
    document["ground_heat_exchangers"] = {"North": field, "South": field}
    results = tmp_path / "results"
    # Each field's results go in its own folder, where the user keeps the input.
    original = results / "1-North" / "SimulationSummary.json"
    original.parent.mkdir(parents=True)
    original.write_text(json.dumps(document), encoding=encoding)
    original_bytes = original.read_bytes()
    app = create_app()
    client = app.test_client()

    started = client.post(
        "/api/simulations",
        json={"document": document, "output_directory": str(results), "input_name": original.name},
    )

    assert started.status_code == 202
    job = _wait_for_job(client, started.get_json()["id"], timeout=120)
    assert job["return_code"] == 1
    assert "would overwrite input file 'SimulationSummary.json'" in job["output"]
    assert original.read_bytes() == original_bytes
    assert sorted(path.relative_to(results).as_posix() for path in results.rglob("*")) == [
        "1-North",
        "1-North/SimulationSummary.json",
    ]
    app.extensions["ghedesigner_simulations"].shutdown()


def test_gui_repeats_run_whose_input_shares_an_output_name(tmp_path: Path) -> None:
    document = _demo("pre_designed_manual.json")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    original = inputs / "SimulationSummary.json"
    original.write_text(json.dumps(document))
    results = tmp_path / "results"
    app = create_app()
    client = app.test_client()
    request = {"document": document, "output_directory": str(results), "input_name": original.name}

    # Later runs replace the earlier run's summary, which is not the input.
    for input_directory in (None, None, str(inputs)):
        started = client.post("/api/simulations", json={**request, "input_directory": input_directory})
        assert started.status_code == 202
        job = _wait_for_job(client, started.get_json()["id"], timeout=120)
        assert job["return_code"] == 0, job["output"]
    assert json.loads(original.read_text()) == document
    assert "schema_version" not in json.loads((results / original.name).read_text())
    app.extensions["ghedesigner_simulations"].shutdown()


def test_gui_rejects_invalid_simulation_input(tmp_path: Path) -> None:
    client = create_app(simulation_command_factory=_successful_simulation_command).test_client()

    response = client.post(
        "/api/simulations",
        json={"document": {"version": 4}, "output_directory": str(tmp_path)},
    )

    assert response.status_code == 422
    assert response.get_json()["diagnostics"]


def test_gui_cancels_active_simulation(tmp_path: Path) -> None:
    app = create_app(simulation_command_factory=_slow_simulation_command)
    client = app.test_client()
    started = client.post(
        "/api/simulations",
        json={"document": _demo("pre_designed_manual.json"), "output_directory": str(tmp_path)},
    ).get_json()

    _wait_for_job(client, started["id"], {"running"})
    response = client.delete(f"/api/simulations/{started['id']}")

    assert response.status_code == 200
    assert _wait_for_job(client, started["id"])["status"] == "cancelled"
    app.extensions["ghedesigner_simulations"].shutdown()


def test_gui_writes_rotating_diagnostic_log(tmp_path: Path) -> None:
    log_path = configure_gui_logging(tmp_path / "gui.log", debug=True)

    LOGGER.info("test_diagnostic_event")
    for handler in LOGGER.handlers:
        handler.flush()

    assert log_path.is_file()
    assert "test_diagnostic_event" in log_path.read_text()


@pytest.mark.parametrize(
    "name",
    [
        "simulate_1_pipe_1_ghe_1_bldg_district.json",
        "simulate_2_pipe_3_ghe_6_bldg_district_HOURLY.json",
    ],
)
def test_gui_compiles_representative_networks(name: str) -> None:
    document = _demo(name)
    client = create_app().test_client()

    response = client.post("/api/compile-network", json=document)

    assert response.status_code == 200
    preview = response.get_json()
    assert preview["nodes"]
    assert preview["branches"]
