"""The HTTP API behind PanPred's graphical interface.

The GUI is a local web application rather than a native toolkit: it runs the
same code as the CLI, it needs no platform-specific widget library inside the
macOS app bundle, and the same build works on Linux and Windows. The macOS app
wraps it in a native window (see :mod:`panpred.gui`), so users never see a URL.

It binds to 127.0.0.1 by default and holds no state between requests beyond the
loaded models, because genome assemblies are not something to leave lying in a
server's upload directory: every uploaded file is written to a private temporary
directory and deleted when the request finishes.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from panpred import DRUG_NAMES, __version__, genecalling, workflow
from panpred import qc as qc_module
from panpred.annotate import catalogue_size
from panpred.bundle import ModelBundle, default_model_dir, discover_models, summarise
from panpred.errors import PanPredError
from panpred.genecalling import parse_fasta

STATIC_DIR = Path(__file__).resolve().parent / "static"
#: Largest upload accepted, per file. A 5 Mb genome gzips to ~1.5 MB; 200 MB is
#: generous enough for an uncompressed multi-genome FASTA and small enough that a
#: mistaken upload fails fast.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def create_app(
    *,
    model_dir: str | os.PathLike[str] | None = None,
    panel: str | os.PathLike[str] | None = None,
) -> FastAPI:
    """Build the application, with the models it should offer."""
    app = FastAPI(
        title="PanPred",
        version=__version__,
        description="Prediction of antibiotic resistance in E. coli from pan-genome data.",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    state: dict[str, Any] = {
        "model_dir": Path(model_dir) if model_dir else default_model_dir(),
        "panel": Path(panel) if panel else _default_panel(),
        "cache": {},
    }
    app.state.panpred = state

    # ---------------------------------------------------------------- models
    def load_bundles(names: list[str] | None = None) -> list[ModelBundle]:
        paths = discover_models(state["model_dir"])
        if names:
            wanted = {n.lower() for n in names}
            paths = [p for p in paths if p.name.lower() in wanted or p.stem.lower() in wanted]
        bundles = []
        for path in paths:
            key = (str(path), path.stat().st_mtime)
            if key not in state["cache"]:
                # Drop stale entries for the same file so an edited bundle is
                # reloaded rather than served from memory for ever.
                for old in [k for k in state["cache"] if k[0] == key[0]]:
                    state["cache"].pop(old, None)
                state["cache"][key] = ModelBundle.load(path)
            bundles.append(state["cache"][key])
        return bundles

    def describe_all() -> list[dict]:
        """Describe every model without unpickling pipelines (see summarise)."""
        out = []
        for path in discover_models(state["model_dir"]):
            try:
                summary = dict(summarise(path))
            except (PanPredError, OSError):
                continue
            summary["file"] = path.name
            out.append(summary)
        return out

    # ------------------------------------------------------------- endpoints
    @app.get("/api/status")
    def status() -> dict:
        """Everything the front end needs to render itself."""
        models = describe_all()
        panel_path = state["panel"]
        return {
            "version": __version__,
            "model_dir": str(state["model_dir"]),
            "models": models,
            "antibiotics": DRUG_NAMES,
            "panel": str(panel_path) if panel_path else None,
            "panel_present": bool(panel_path and Path(panel_path).is_file()),
            "amr_catalogue_genes": catalogue_size(),
            "example_available": example_features() is not None,
            "growth_example_available": example_features("growth") is not None,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        }

    @app.post("/api/qc")
    async def run_qc(files: list[UploadFile] = File(...)) -> dict:
        """Quality-check uploaded assemblies without predicting."""
        with _staged(files) as staged:
            reports = []
            for name, path in staged:
                try:
                    records = parse_fasta(path)
                except PanPredError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                reports.append(qc_module.check_assembly(records, sample=name).to_dict())
        return {"status": _worst(reports), "summary": _qc_summary(reports), "reports": reports}

    @app.post("/api/predict")
    async def run_predict(
        files: list[UploadFile] = File(default=[]),
        features: UploadFile | None = File(default=None),
        panel: UploadFile | None = File(default=None),
        models: str = Form(default=""),
        pasted: str = Form(default=""),
        use_example: bool = Form(default=False),
        year: str = Form(default=""),
        threshold: str = Form(default=""),
        identity: float = Form(default=genecalling.DEFAULT_IDENTITY),
        kmer: int = Form(default=31),
        qc_mode: str = Form(default="normal"),
        force: bool = Form(default=False),
        explain: bool = Form(default=True),
    ) -> JSONResponse:
        """Predict resistance for uploaded genomes."""
        selected = [m for m in models.split(",") if m.strip()]
        bundles = load_bundles(selected or None)
        if not bundles:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No trained models are available. Train one with "
                    "'panpred train', or point PanPred at a model directory."
                ),
            )

        uploads = list(files or [])
        if features is not None:
            uploads.append(features)
        if panel is not None:
            uploads.append(panel)

        with _staged(uploads) as staged:
            lookup = {name: path for name, path in staged}
            fasta_paths = [
                lookup[f.filename] for f in (files or []) if f.filename in lookup
            ]
            sample_names = [f.filename for f in (files or []) if f.filename in lookup]

            # Sequences pasted into the page are written to the same private
            # temporary directory as an upload, so they take exactly the same
            # code path from here on.
            if pasted.strip():
                if not pasted.lstrip().startswith(">"):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Pasted text must be FASTA: a '>' header line followed "
                            "by sequence."
                        ),
                    )
                pasted_path = Path(staged[0][1]).parent / "pasted.fasta" if staged else None
                if pasted_path is None:
                    pasted_path = Path(tempfile.mkdtemp(prefix="panpred-paste-")) / "pasted.fasta"
                pasted_path.write_text(pasted)
                fasta_paths.append(pasted_path)
                sample_names.append("pasted sequence")

            feature_path = lookup.get(features.filename) if features is not None else None
            example_note = ""
            if use_example and feature_path is None and not fasta_paths:
                # Which example depends on what was ticked. The two gene tables
                # come from two different Roary runs, so the growth example is
                # only the right one when nothing but growth models is selected;
                # giving it to a resistance model would report a coverage
                # problem that is an artefact of the example, not of the input.
                only_growth = bool(bundles) and all(b.is_regression for b in bundles)
                kind = "growth" if only_growth else "phenotype"
                feature_path = example_features(kind)
                if feature_path is None and kind == "growth":
                    feature_path = example_features("phenotype")
                    kind = "phenotype"
                if feature_path is None:
                    raise HTTPException(
                        status_code=400,
                        detail="The bundled example is not present in this installation.",
                    )
                example_note = (
                    "Used the bundled growth example: five isolates held out of the "
                    "growth models' training collection."
                    if kind == "growth"
                    else "Used the bundled resistance example: five isolates from the "
                    "2018 collection."
                )
            panel_path = lookup.get(panel.filename) if panel is not None else state["panel"]

            try:
                outcome = workflow.predict(
                    bundles=bundles,
                    features=feature_path,
                    fasta=fasta_paths or None,
                    panel=panel_path,
                    year=float(year) if year.strip() else None,
                    k=int(kmer),
                    threshold=float(threshold) if str(threshold).strip() else None,
                    identity=float(identity),
                    qc_mode=qc_mode,
                    force=bool(force),
                    explain_samples_flag=bool(explain),
                    sample_names=sample_names or None,
                    typing=bool(fasta_paths),
                )
            except PanPredError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = {
            "predictions": json.loads(outcome.table.to_json(orient="records")),
            "feature_reports": outcome.reports,
            "assemblies": outcome.assemblies,
            "qc": outcome.qc,
            "qc_summary": _qc_summary(outcome.qc),
            "skipped": outcome.skipped,
            "explanations": outcome.explanations,
            "typing": outcome.typing,
            "notes": ([example_note] if example_note else []) + list(outcome.notes),
            "csv": outcome.table.to_csv(index=False),
        }
        return JSONResponse(payload)

    @app.post("/api/explain")
    async def run_explain(model: str = Form(...), top: int = Form(default=25)) -> dict:
        """Report what a model relies on, as far as it can without training data."""
        bundles = load_bundles([model])
        if not bundles:
            raise HTTPException(status_code=404, detail=f"Model {model} not found.")
        bundle = bundles[0]
        from panpred.annotate import annotate_gene
        from panpred.explain import builtin_importance

        ranking = builtin_importance(bundle.pipeline, list(bundle.space.columns))
        rows = []
        for rank, row in enumerate(ranking.table.head(top).itertuples(index=False), start=1):
            entry = annotate_gene(str(row.feature)).to_dict()
            entry.update({"rank": rank, "importance": float(row.importance)})
            rows.append(entry)
        return {
            "model": bundle.summary(),
            "importance_method": ranking.method,
            "features": rows,
            "note": (
                "Gene-level annotation and linkage/lineage analysis of a model's "
                "features need the training data; run 'panpred explain' on the "
                "command line for the full report."
            ),
        }

    # ------------------------------------------------------------------ static
    if STATIC_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app


def example_features(kind: str = "phenotype") -> Path | None:
    """A bundled example table, wherever this copy of PanPred is installed.

    There are two, because the two kinds of model were trained on two different
    Roary runs and neither table covers the other's genes properly: ``phenotype``
    is the 2018 collection's accessory genome, ``growth`` is five isolates held
    out of the 2021 collection.
    """
    name = (
        "example_growth_genes.csv"
        if kind == "growth"
        else "example_gene_presence_absence.csv"
    )
    candidates = [
        Path(__file__).resolve().parent.parent.parent / "examples" / name,
        Path.cwd() / "examples" / name,
    ]
    # Set by the application bundle, which carries its own copy of examples/.
    frozen = os.environ.get("PANPRED_EXAMPLE_DIR")
    if frozen:
        candidates.insert(0, Path(frozen) / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _default_panel() -> Path | None:
    """The panel the page will use when the user uploads none.

    A panel beside the app or named in the environment wins, because someone who
    put one there meant it. Otherwise the one shipped inside PanPred is used, so
    an assembly can be dropped on the page and predicted with nothing else.
    """
    env = os.environ.get("PANPRED_PANEL")
    if env and Path(env).is_file():
        return Path(env)
    for candidate in (Path.cwd() / "pan_genome_reference.fa", Path.cwd() / "panel.fa"):
        if candidate.is_file():
            return candidate
    return genecalling.default_panel_path()


def _qc_summary(reports: list[dict]) -> dict:
    """Counts for the tiles at the top of the results pane."""
    statuses = [r.get("status", "pass") for r in reports]
    return {
        "samples": len(statuses),
        "usable": sum(1 for s in statuses if s == "pass"),
        "with_warnings": sum(1 for s in statuses if s == "warn"),
        "unusable": sum(1 for s in statuses if s == "fail"),
    }


def _worst(reports: list[dict]) -> str:
    order = {"pass": 0, "warn": 1, "fail": 2}
    return max((r.get("status", "pass") for r in reports), key=lambda s: order.get(s, 0), default="pass")


class _staged:
    """Write uploads to a private temp directory, and remove it afterwards."""

    def __init__(self, uploads: list[UploadFile]):
        self.uploads = [u for u in uploads if u is not None and u.filename]
        self.directory: Path | None = None

    def __enter__(self) -> list[tuple[str, Path]]:
        self.directory = Path(tempfile.mkdtemp(prefix="panpred-upload-"))
        try:
            return self._write()
        except BaseException:
            self.__exit__()
            raise

    def _write(self) -> list[tuple[str, Path]]:
        assert self.directory is not None
        staged: list[tuple[str, Path]] = []
        for upload in self.uploads:
            name = Path(upload.filename).name or "upload"
            target = self.directory / name
            size = 0
            with target.open("wb") as handle:
                while chunk := upload.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"{name} is larger than the "
                                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
                            ),
                        )
                    handle.write(chunk)
            staged.append((upload.filename, target))
        return staged

    def __exit__(self, *exc: object) -> None:
        if self.directory:
            shutil.rmtree(self.directory, ignore_errors=True)
