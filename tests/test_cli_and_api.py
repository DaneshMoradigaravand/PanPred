"""The command line interface and the HTTP API behind the graphical interface."""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from panpred import gui
from panpred.cli import main


@pytest.fixture()
def model_dir(collection_files, tmp_path):
    """A directory holding one trained model, as the GUI expects to find."""
    target = tmp_path / "models"
    code = main(
        [
            "train",
            "--metadata", str(collection_files["metadata"]),
            "--genes", str(collection_files["genes"]),
            "--drug", "CIP",
            "--input-model", "G",
            "--model", "rf",
            "--n-estimators", "30",
            "--output", str(target),
            "--json",
        ]
    )
    assert code == 0
    assert list(target.glob("*.panpred"))
    return target


# ---------------------------------------------------------------------- cli
def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "PanPred" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "preprocess" in capsys.readouterr().out


def test_info_lists_algorithms(capsys):
    assert main(["info", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["available_algorithms"]) == {"lr", "rf", "gb", "dl"}
    assert payload["amr_catalogue_genes"] > 50
    assert "CIP" in payload["antibiotics"]


def test_train_then_predict_from_a_feature_table(model_dir, collection, tmp_path, capsys):
    features = tmp_path / "new_isolates.csv"
    collection["genes"].iloc[:3].to_csv(features)
    output = tmp_path / "predictions.csv"

    code = main(
        [
            "predict",
            "--features", str(features),
            "--model-dir", str(model_dir),
            "--output", str(output),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["predictions"]) == 3
    row = payload["predictions"][0]
    assert row["prediction"] in ("R", "S")
    assert 0.0 <= row["probability_resistant"] <= 1.0
    assert row["probability_low"] <= row["probability_high"]
    assert output.is_file()
    assert "probability_resistant" in output.read_text().splitlines()[0]


def test_predict_from_fasta(model_dir, panel_file, assembly_file, capsys):
    code = main(
        [
            "predict",
            "--fasta", str(assembly_file),
            "--panel", str(panel_file),
            "--model-dir", str(model_dir),
            "--qc", "off",
            "--explain",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["predictions"]) == 1
    assert payload["predictions"][0]["sample"] == assembly_file.name
    # The assembly carries blaTEM, so the explanation should name it.
    genes = [
        entry["gene"]
        for entries in payload["sample_explanations"].values()
        for entry in entries
    ]
    assert "blaTEM" in genes


def test_predict_from_fasta_falls_back_to_the_shipped_panel(model_dir, assembly_file, capsys):
    """An assembly alone is enough: PanPred ships a panel to call genes against.

    The models in this fixture are trained on synthetic clusters the shipped
    panel has never heard of, so the prediction itself is meaningless here --
    what matters is that the panel is found and used rather than demanded.
    """
    from panpred.genecalling import default_panel_path

    assert default_panel_path() is not None, "the shipped panel did not travel with the package"
    main(["predict", "--fasta", str(assembly_file), "--model-dir", str(model_dir), "--qc", "off"])
    assert "panel shipped with PanPred" in capsys.readouterr().out


def test_qc_blocks_a_bad_assembly(model_dir, panel_file, tmp_path, capsys):
    bad = tmp_path / "tiny.fasta"
    bad.write_text(">contig\n" + "ACGT" * 500 + "\n")
    code = main(
        [
            "predict",
            "--fasta", str(bad),
            "--panel", str(panel_file),
            "--model-dir", str(model_dir),
        ]
    )
    assert code == 2
    assert "quality control" in capsys.readouterr().err


def test_qc_command_reports_failures(tmp_path, capsys):
    bad = tmp_path / "tiny.fasta"
    bad.write_text(">contig\n" + "ACGT" * 500 + "\n")
    code = main(["qc", str(bad), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fail"


def test_preprocess_create_writes_a_curated_table(collection_files, tmp_path, capsys):
    output = tmp_path / "curated.csv"
    code = main(
        [
            "preprocess", "create",
            "--metadata", str(collection_files["metadata"]),
            "--genes", str(collection_files["genes"]),
            "--drug", "CIP",
            "--input-model", "G",
            "--output", str(output),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 120
    assert output.is_file()
    assert output.read_text().splitlines()[0].startswith("Isolate,CIP,")


def test_preprocess_dedup_collapses_identical_patterns(collection, tmp_path, capsys):
    rtab = tmp_path / "genes.Rtab"
    table = collection["genes"].transpose()
    table.index.name = "Gene"
    table.to_csv(rtab, sep="\t")
    output = tmp_path / "curated_genes.csv"
    code = main(["preprocess", "dedup", "--rtab", str(rtab), "--output", str(output), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    # group_0 was created as a copy of blaTEM, so at least one is collapsed.
    assert any("duplicate patterns" in note for note in payload["notes"])
    assert output.is_file()


def test_legacy_command_name_is_translated(capsys):
    """PanPred 0.1's 'predict_GB' still works and says what it now means."""
    with pytest.raises(SystemExit):
        main(["predict_GB", "--help"])
    captured = capsys.readouterr()
    assert "PanPred 0.1 spelling" in captured.err


def test_unknown_model_is_a_clean_error(collection_files, capsys):
    code = main(
        [
            "train",
            "--metadata", str(collection_files["metadata"]),
            "--genes", str(collection_files["genes"]),
            "--drug", "CIP",
            "--model", "magic",
        ]
    )
    assert code == 2
    assert "Unknown model" in capsys.readouterr().err


# ---------------------------------------------------------------------- api
@pytest.fixture()
def client(model_dir):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from panpred.server.app import create_app

    return fastapi_testclient.TestClient(create_app(model_dir=model_dir))


def test_api_status_lists_models(client, model_dir):
    response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["models"]
    assert payload["models"][0]["drug"] == "CIP"
    assert payload["model_dir"] == str(model_dir)


def test_api_serves_the_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "PanPred" in response.text
    assert client.get("/assets/app.js").status_code == 200


def test_api_qc_endpoint(client, assembly_file):
    with assembly_file.open("rb") as handle:
        response = client.post("/api/qc", files={"files": (assembly_file.name, handle)})
    assert response.status_code == 200
    payload = response.json()
    assert payload["reports"][0]["sample"] == assembly_file.name
    assert payload["status"] in ("pass", "warn", "fail")


def test_api_predicts_from_an_upload(client, panel_file, assembly_file):
    with assembly_file.open("rb") as fasta, panel_file.open("rb") as panel:
        response = client.post(
            "/api/predict",
            files={
                "files": (assembly_file.name, fasta),
                "panel": (panel_file.name, panel),
            },
            data={"qc_mode": "off", "explain": "true"},
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["predictions"]) == 1
    assert payload["predictions"][0]["antibiotic"] == "CIP"
    assert "probability_resistant" in payload["csv"].splitlines()[0]
    assert payload["explanations"]


def test_api_uses_the_shipped_panel_when_none_is_uploaded(client, assembly_file):
    """Uploading an assembly on its own works; the page needs no panel file."""
    with assembly_file.open("rb") as handle:
        response = client.post(
            "/api/predict",
            files={"files": (assembly_file.name, handle)},
            data={"qc_mode": "off"},
        )
    assert response.status_code == 200
    assert any("shipped with PanPred" in note for note in response.json()["notes"])


def test_api_predicts_from_pasted_sequences(client, panel_file, assembly_file):
    """Sequences pasted into the page take the same path as an upload."""
    with panel_file.open("rb") as panel:
        response = client.post(
            "/api/predict",
            files={"panel": (panel_file.name, panel)},
            data={
                "pasted": assembly_file.read_text(),
                "qc_mode": "off",
                "explain": "false",
            },
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["predictions"]) == 1
    assert payload["predictions"][0]["sample"] == "pasted sequence"


def test_api_rejects_pasted_text_that_is_not_fasta(client):
    response = client.post(
        "/api/predict", data={"pasted": "ACGTACGTACGT", "qc_mode": "off"}
    )
    assert response.status_code == 400
    assert "FASTA" in response.json()["detail"]


def test_api_runs_the_bundled_example(client):
    from panpred.server.app import example_features

    if example_features() is None:
        pytest.skip("the bundled example is not present in this checkout")
    response = client.post("/api/predict", data={"use_example": "true", "qc_mode": "off"})
    assert response.status_code == 200, response.text
    payload = response.json()
    # Five isolates ship with the example.
    assert len(payload["predictions"]) == 5
    assert {row["prediction"] for row in payload["predictions"]} <= {"R", "S"}


def test_api_status_reports_the_example(client):
    assert "example_available" in client.get("/api/status").json()


def test_qc_summary_counts_each_verdict(client, assembly_file, tmp_path):
    bad = tmp_path / "tiny.fasta"
    bad.write_text(">contig\n" + "ACGT" * 500 + "\n")
    with assembly_file.open("rb") as good_handle, bad.open("rb") as bad_handle:
        response = client.post(
            "/api/qc",
            files=[
                ("files", (assembly_file.name, good_handle)),
                ("files", (bad.name, bad_handle)),
            ],
        )
    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["samples"] == 2
    assert summary["unusable"] >= 1


# --- launching the application -------------------------------------------------


def test_log_file_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PANPRED_LOG_FILE", str(tmp_path / "nested" / "panpred.log"))
    assert gui.log_file() == tmp_path / "nested" / "panpred.log"
    assert gui.start_logging() == tmp_path / "nested" / "panpred.log"
    assert (tmp_path / "nested").is_dir()


def test_log_file_defaults_to_a_platform_location(monkeypatch):
    monkeypatch.delenv("PANPRED_LOG_FILE", raising=False)
    assert gui.log_file().name == "panpred.log"
    assert gui.log_file().is_absolute()


def test_readiness_gives_up_when_the_server_thread_has_died():
    """The whole point of the check: no waiting out a timeout on a dead server."""
    started = time.monotonic()
    ready = gui.wait_until_ready("127.0.0.1", 59999, timeout=30.0, alive=lambda: False)
    assert ready is False
    assert time.monotonic() - started < 5.0, "it waited rather than noticing the dead thread"


def test_a_server_that_cannot_start_is_reported_and_logged(monkeypatch, tmp_path, capsys):
    """A windowed bundle has nowhere to print to, so the failure must reach the log."""
    import uvicorn

    monkeypatch.setenv("PANPRED_LOG_FILE", str(tmp_path / "panpred.log"))

    def explode(self):  # noqa: ANN001, ANN202 - stands in for uvicorn's own run
        raise RuntimeError("port already bound by something else")

    monkeypatch.setattr(uvicorn.Server, "run", explode)
    code = gui.launch(port=0, open_browser=False, native=False, headless=True)

    assert code == 1
    message = capsys.readouterr().err
    assert "could not start" in message
    assert str(tmp_path / "panpred.log") in message
    logged = (tmp_path / "panpred.log").read_text(encoding="utf-8")
    assert "port already bound by something else" in logged


def test_headless_launch_serves_the_interface(tmp_path):
    """What the installer test checks on macOS, checked here against the module."""
    port = gui.find_free_port("127.0.0.1", 0)
    result: dict[str, int] = {}
    thread = threading.Thread(
        target=lambda: result.update(
            code=gui.launch(port=port, open_browser=False, native=False, headless=True)
        ),
        daemon=True,
    )
    thread.start()
    assert gui.wait_until_ready("127.0.0.1", port, timeout=30.0), "the server never answered"
    with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
        status = client.get("/api/status")
        page = client.get("/")
    assert status.status_code == 200
    assert "version" in status.json()
    assert page.status_code == 200
    assert "PanPred" in page.text


def test_the_bundled_example_is_found_where_the_app_puts_it(monkeypatch, tmp_path):
    """The app ships examples/ inside the bundle and points at it with this."""
    from panpred.server.app import example_features

    elsewhere = tmp_path / "Contents" / "Resources" / "examples"
    elsewhere.mkdir(parents=True)
    table = elsewhere / "example_gene_presence_absence.csv"
    table.write_text("Gene,a,b\nblaTEM,1,0\n", encoding="utf-8")
    monkeypatch.setenv("PANPRED_EXAMPLE_DIR", str(elsewhere))
    assert example_features() == table
