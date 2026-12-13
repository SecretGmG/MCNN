"""Local, dependency-free HTTP interface for exact integer character models."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from .curation import CollectionStore
from .data import load
from .folded_classifier import FoldedClassifier
from .hybrid import load_hybrid
from .input_processing import reduce_views, view_scores
from .packed import load_model
from .packed.certificate import certificate
from .packed.training import load_teacher
from .review_pool import ReviewPool

LETTERS = Path(__file__).resolve().parents[2]


class LetterApp:
    def __init__(self, registry_path, data_path=None):
        self.registry_path = Path(registry_path).resolve()
        self.data_path = Path(data_path or LETTERS / "data/hex12/preview.pt")
        self._models = {}
        self._data = None
        self._grid_data = None
        self._collection = None
        self._review_pool = None
        self._review_model = None
        self._collection_job = None
        self._lock = threading.RLock()

    def collection(self):
        with self._lock:
            if self._collection is None:
                root = LETTERS / "artifacts/hex12-clean/collection"
                location = Path(self.registry().get("collection_root", root))
                reviews = (
                    self.review_rows if location.resolve() == root.resolve() else None
                )
                self._collection = CollectionStore(location, reviews)
            return self._collection

    def review_rows(self, source):
        with self._lock:
            registry = self.registry()
            model, _ = self.model(registry.get("collection_model", registry["default"]))
            if self._review_model is not model:
                teachers = [
                    load_teacher(LETTERS / f"teachers/teacher-{i}.pt")[0]
                    for i in (0, 1)
                ]
                self._review_pool = ReviewPool(
                    LETTERS / "data/hex12",
                    self.collection().saved_queue(source),
                    model,
                    teachers,
                )
                self._review_model = model
            pool = self._review_pool
        return pool(source)

    def collection_job(self, start=False):
        with self._lock:
            if self._collection_job is not None and self._collection_job.poll() is None:
                return {"running": True}
            if not start:
                result = {
                    "running": False,
                    "exit_code": self._collection_job.returncode
                    if self._collection_job
                    else None,
                }
                status_file = self.collection().root / "last-retrain.json"
                if (
                    self._collection_job
                    and self._collection_job.returncode == 0
                    and status_file.exists()
                ):
                    result.update(json.loads(status_file.read_text()))
                return result
            if not self.collection().export()["answers"]:
                raise ValueError("Save a drawing or a review first")
            root = LETTERS / "artifacts/hex12-clean"
            if self.collection().root.resolve() != (root / "collection").resolve():
                raise ValueError("Training is disabled for isolated test collections")
            if not (root / "models.json").exists():
                raise ValueError("Initial 12px model is still being prepared")
            env = os.environ.copy()
            env.update(
                PYTHONPATH="letters/src:neural/src:binary/src:ternary/src:shared/src",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                CUDA_VISIBLE_DEVICES="",
            )
            registry = self.registry()
            model_id = registry.get("collection_model", registry["default"])
            entry = next(
                model for model in registry["models"] if model["id"] == model_id
            )
            checkpoint = (self.registry_path.parent / entry["checkpoint"]).resolve()
            with (root / "collection/retrain.log").open("ab") as log:
                self._collection_job = subprocess.Popen(
                    [
                        "/usr/bin/python3",
                        str(LETTERS.parent / "neural/experiments/reversi/limited.py"),
                        "--memory-gb",
                        "6",
                        "--",
                        sys.executable,
                        "-m",
                        "mcnn_letters.cli",
                        "train",
                        "--warm-start",
                        str(checkpoint),
                        "--steps",
                        "900",
                        "--validation-every",
                        "150",
                        "--output",
                        str(root / "training/12x12_digits_candidate"),
                        "--result-file",
                        str(root / "collection/last-retrain.json"),
                    ],
                    cwd=LETTERS.parent,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            return {"running": True}

    def registry(self):
        return json.loads(self.registry_path.read_text())

    def schematic_path(self, entry):
        if not entry.get("schematic"):
            return None
        path = (self.registry_path.parent / entry["schematic"]).resolve()
        return path if path.suffix == ".schem" and path.is_file() else None

    def open_schematic_folder(self, model_id):
        entry = next(
            (row for row in self.registry()["models"] if row["id"] == model_id), None
        )
        if entry is None:
            raise ValueError("Unknown model")
        schematic = self.schematic_path(entry)
        if schematic is None:
            raise ValueError("This model has no exported schematic")
        try:
            command = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.run(
                [command, str(schematic.parent)],
                check=True,
                timeout=8,
                capture_output=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(
                "Could not open the schematic folder in the desktop file manager"
            ) from exc
        return {"opened": True}

    def model(self, model_id):
        registry = self.registry()
        entry = next((e for e in registry["models"] if e["id"] == model_id), None)
        if entry is None:
            raise ValueError("Unknown model")
        path = (self.registry_path.parent / entry["checkpoint"]).resolve()
        schematic = self.schematic_path(entry)
        manifest = schematic.with_suffix(".manifest.json") if schematic else None
        revision = (
            manifest.stat().st_mtime_ns if manifest and manifest.exists() else None
        )
        key = (
            str(path),
            path.stat().st_mtime_ns,
            manifest,
            revision,
            entry.get("runtime_seconds"),
        )
        with self._lock:
            for previous in list(self._models):
                if previous[0] == str(path) and previous != key:
                    del self._models[previous]
            if key not in self._models and path.suffix == ".json":
                model = (
                    FoldedClassifier(path, entry["runtime_seconds"])
                    if entry.get("kind") == "folded"
                    else load_hybrid(path)
                )
                description = model.describe()
                if revision and isinstance(model, FoldedClassifier):
                    hardware = json.loads(manifest.read_text())
                    expected = hardware.get("network_sha256")
                    if expected and expected != model.network.fingerprint():
                        description["schematic_stale"] = True
                    elif (
                        hardware.get("last_result_rt_from_first_input_torch")
                        is not None
                    ):
                        description.update(
                            runtime_seconds=hardware[
                                "last_result_rt_from_first_input_torch"
                            ]
                            / 10,
                            facing=hardware.get("facing"),
                            layout_id=hardware.get("layout_id"),
                            variant=hardware.get("variant"),
                        )
                self._models[key] = model, description
            if key not in self._models:
                model, metadata = load_model(path)
                proof = certificate(model)
                if not proof["valid"]:
                    raise ValueError("Model failed physical integer checks")
                cfg = model.config
                stages = []
                for d, t in zip(cfg.layout(), model.timing()["stages"], strict=True):
                    if d["kernel"]:
                        detail = f"{d['kernel'][0]}×{d['kernel'][1]} · stride {d['stride']} · {d['outputs']} channels"
                        output = f"{d['map'][0]}×{d['map'][1]}×{d['outputs']}"
                        kind = (
                            "Convolution"
                            if d.get("kind") != "pool"
                            else d["pool"].title() + " pool"
                        )
                    else:
                        detail = f"{d['inputs']} → {d['outputs']}"
                        output = str(d["outputs"])
                        kind = (
                            "Class scores"
                            if d["final"]
                            else "Binary dense"
                            if d["output_bits"] == 1
                            else "Multilevel dense"
                        )
                    stages.append(
                        {
                            "kind": kind,
                            "detail": detail,
                            "output": output,
                            "bits": d["output_bits"],
                            "output_max": d.get(
                                "output_max", 2 ** d["output_bits"] - 1
                            ),
                            "seconds": t["total_rt"] / 10,
                        }
                    )
                weights = sum(
                    s.weight.numel() for s in model.stages if hasattr(s, "weight")
                )
                self._models[key] = (
                    model,
                    {
                        "id": model_id,
                        "classes": metadata.get(
                            "classes", [chr(65 + i) for i in range(cfg.classes)]
                        ),
                        "image": list(cfg.image),
                        "architecture": stages,
                        "logical_weights": weights,
                        "physical_weight_entries": proof["nonzero_bookshelf_constants"],
                        "runtime_seconds": model.timing()["cold_seconds"],
                        "decision_seconds": cfg.decision_rt / 10,
                        "weight_bits": cfg.weight_bits,
                        "score_bits": cfg.score_bits,
                        "score_max": cfg.score_max
                        if cfg.score_max is not None
                        else 2**cfg.score_bits - 1,
                        "hidden_binary": all(
                            d["output_bits"] == 1
                            for d in cfg.layout()
                            if not d["final"]
                        ),
                        "activation_bits": [
                            d["output_bits"] for d in cfg.layout() if not d["final"]
                        ],
                        "input_threshold": cfg.input_threshold,
                    },
                )
            model, info = self._models[key]
        info = {
            **info,
            "id": model_id,
            "revision": str(key[1]),
            "name": entry["name"],
            "has_schematic": schematic is not None
            and not info.get("schematic_stale", False),
            "validation_scores": entry.get("validation_scores", {}),
            "validation_accuracy": entry.get("validation_accuracy"),
            "validation_label": f"{entry['validation_accuracy']:.2%}"
            if entry.get("validation_accuracy") is not None
            else "Pending",
            "recommended": registry.get("recommended") == model_id,
            "validation_metric_label": entry.get(
                "validation_metric_label", "Checkpoint validation · single pass"
            ),
        }
        return model, info

    def models(self):
        registry = self.registry()
        return {
            "default": registry.get("default", registry["models"][0]["id"]),
            "example_source": registry.get("example_source", "validation"),
            "inference_defaults": registry.get(
                "inference_defaults", {"fusion": "original"}
            ),
            "description": registry.get(
                "description",
                "Draw a character directly on the pixel grid.",
            ),
            "models": [self.model(e["id"])[1] for e in registry["models"]],
            "benchmark": registry.get(
                "benchmark", "Short-run validation; not final accuracy"
            ),
        }

    @staticmethod
    def pixels(value, shape):
        if not isinstance(value, list) or len(value) != shape[0]:
            raise ValueError(f"Expected {shape[0]} rows of binary pixels")
        if any(not isinstance(row, list) or len(row) != shape[1] for row in value):
            raise ValueError(f"Expected {shape[1]} columns")
        if any(
            type(v) not in (int, float, bool) or v not in (0, 1)
            for row in value
            for v in row
        ):
            raise ValueError("Pixels must be 0 or 1")
        return torch.tensor(value, dtype=torch.uint8)[None, None]

    @torch.no_grad()
    def predict(self, model_id, pixels, fusion="original"):
        model, info = self.model(model_id)
        image = self.pixels(pixels, info["image"])
        if fusion not in ("original", "sum", "max"):
            raise ValueError("Unknown view reduction")
        confidence = info.get("confidence_outputs", False)
        if confidence and fusion != "original":
            raise ValueError("Confidence calibration requires the original drawing")
        views = 1 if fusion == "original" else 5
        options = {
            "fusion": fusion,
            "view_count": views,
            "runtime_seconds": info["runtime_seconds"] + (views - 1) * 0.2,
            "runtime_note": info.get(
                "runtime_note",
                "Conditional pipeline estimate. Fusion circuit latency is excluded.",
            ),
            "display_score_divisor": views if fusion == "sum" else 1,
            "score_max": info["score_max"] * (views if fusion == "sum" else 1),
            "score_display_scale": model.config.score_step,
        }

        if not bool(image.any()) and not confidence:
            return {
                "model_id": model_id,
                **options,
                "blank": True,
                "prediction": None,
                "top": [],
                "scores": [],
                "inference_ms": 0,
            }
        start = time.perf_counter()
        scores = (
            model(image)
            if fusion == "original"
            else reduce_views(view_scores(model, image, mode="exact"), fusion)
        )[0]
        elapsed = 1000 * (time.perf_counter() - start)
        order = torch.argsort(scores, descending=True, stable=True).tolist()
        rejected = confidence and int(scores.max()) == 0
        return {
            "model_id": model_id,
            **options,
            "blank": not bool(image.any()),
            "rejected": rejected,
            "confidence_outputs": confidence,
            "prediction": None if rejected else info["classes"][order[0]],
            "leaders": []
            if rejected
            else [info["classes"][i] for i in order if scores[i] == scores[order[0]]],
            "top": [
                {"label": info["classes"][i], "score": int(scores[i])}
                for i in order[:5]
            ],
            "scores": [
                {"label": c, "score": int(scores[i])}
                for i, c in enumerate(info["classes"])
            ],
            "margin": int(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0,
            "inference_ms": elapsed,
        }

    def compare(self, pixels, fusion="original"):
        if (
            not isinstance(pixels, list)
            or not pixels
            or not isinstance(pixels[0], list)
            or not pixels[0]
        ):
            raise ValueError("Expected a rectangular binary pixel grid")
        image = self.pixels(pixels, (len(pixels), len(pixels[0])))
        results = []
        for entry in self.registry()["models"]:
            model, _ = self.model(entry["id"])
            resized = model.config.preprocess(image)[0, 0].int().tolist()
            results.append(self.predict(entry["id"], resized, fusion))
        return results

    @torch.no_grad()
    def sample(self, model_id, label, index=0, source="validation"):
        if source not in ("validation", "grid"):
            raise ValueError("Unknown example source")
        model, info = self.model(model_id)
        with self._lock:
            if source == "grid":
                if self._grid_data is None:
                    self._grid_data = torch.load(
                        LETTERS / "data/hex12/grid_supplement.pt", weights_only=True
                    )
                dataset = self._grid_data
            else:
                if self._data is None:
                    self._data = load(self.data_path, required_splits=("validation",))
                dataset = self._data
        if label is None:
            label = "A" if "A" in info["classes"] else info["classes"][0]
        if label not in info["classes"] or label not in dataset["classes"]:
            raise ValueError("Unknown sample label")
        split = dataset["splits"]["validation"]
        ids = torch.where(split["labels"] == dataset["classes"].index(label))[0]
        if not len(ids):
            raise ValueError("No examples for this class")
        i = int(ids[index % len(ids)])
        image = model.config.preprocess(split["images"][i : i + 1])[0, 0]
        return {
            "pixels": image.int().tolist(),
            "expected": label,
            "index": index,
            "source": "Synthetic grid challenge (validation styles)"
            if source == "grid"
            else "Validation example from the selected dataset",
        }


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, value, mime="application/json"):
            raw = json.dumps(value).encode() if mime == "application/json" else value
            self.send_response(status)
            self.send_header(
                "Content-Type",
                mime
                + (
                    "; charset=utf-8"
                    if mime.startswith("text/") or mime == "application/json"
                    else ""
                ),
            )
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlsplit(self.path)
            try:
                if parsed.path in {"/", "/collect"}:
                    self.send(
                        200,
                        Path(__file__)
                        .with_name("web")
                        .joinpath("index.html")
                        .read_bytes(),
                        "text/html",
                    )
                elif parsed.path in {"/app.js", "/styles.css"}:
                    asset = Path(__file__).with_name("web") / parsed.path[1:]
                    mime = "text/javascript" if asset.suffix == ".js" else "text/css"
                    self.send(200, asset.read_bytes(), mime)
                elif parsed.path == "/teacher":
                    report = LETTERS / "artifacts/hex12-clean/teacher/index.html"
                    if report.exists():
                        self.send(200, report.read_bytes(), "text/html")
                    else:
                        self.send(404, {"error": "Teacher report is not generated yet"})
                elif parsed.path == "/api/teacher-overview":
                    report = LETTERS / "artifacts/hex12-clean/teacher/report.json"
                    if report.exists():
                        self.send(200, json.loads(report.read_text()))
                    else:
                        self.send(404, {"error": "Teacher report is not generated yet"})
                elif parsed.path in {
                    "/teacher/assets/misclassifications.png",
                    "/teacher/assets/confident-errors.png",
                    "/teacher/assets/human-errors.png",
                }:
                    report = (
                        LETTERS
                        / "artifacts/hex12-clean/teacher"
                        / parsed.path.rsplit("/", 1)[1]
                    )
                    if report.exists():
                        self.send(200, report.read_bytes(), "image/png")
                    else:
                        self.send(404, {"error": "Image not found"})
                elif parsed.path == "/api/collection/state":
                    q = parse_qs(parsed.query)
                    self.send(
                        200,
                        app.collection().state(
                            q.get("session", [""])[0],
                            q.get("mode", ["draw"])[0],
                            q.get("source", ["model"])[0],
                        ),
                    )
                elif parsed.path == "/api/collection/export":
                    self.send(200, app.collection().export())
                elif parsed.path == "/api/collection/job":
                    self.send(200, app.collection_job())
                elif parsed.path == "/api/models":
                    self.send(200, app.models())
                elif parsed.path == "/api/sample":
                    q = parse_qs(parsed.query)
                    self.send(
                        200,
                        app.sample(
                            q.get("model", [app.registry()["default"]])[0],
                            q.get("label", [None])[0],
                            int(q.get("index", ["0"])[0]),
                            q.get("source", ["validation"])[0],
                        ),
                    )
                elif parsed.path == "/favicon.ico":
                    self.send(204, b"", "image/x-icon")
                else:
                    self.send(404, {"error": "Not found"})
            except (ValueError, KeyError) as exc:
                self.send(400, {"error": str(exc)})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/collection/start":
                    self.send(
                        200,
                        app.collection().start(
                            body.get("mode", "draw"), body.get("source", "model")
                        ),
                    )
                elif self.path == "/api/collection/answer":
                    self.send(200, app.collection().answer(body))
                elif self.path == "/api/collection/train":
                    self.send(200, app.collection_job(start=True))
                elif self.path == "/api/open-schematic-folder":
                    host = self.headers.get("Host", "")
                    origin = self.headers.get("Origin")
                    if (
                        not ip_address(self.client_address[0]).is_loopback
                        or urlsplit(f"//{host}").hostname
                        not in {"localhost", "127.0.0.1", "::1"}
                        or (origin is not None and origin != f"http://{host}")
                        or self.headers.get_content_type() != "application/json"
                    ):
                        self.send(
                            403,
                            {"error": "Open folder is available from the local app"},
                        )
                        return
                    self.send(200, app.open_schematic_folder(body["model"]))
                elif self.path == "/api/predict":
                    self.send(
                        200,
                        app.predict(
                            body["model"],
                            body["pixels"],
                            body.get("fusion", "original"),
                        ),
                    )
                elif self.path == "/api/compare":
                    self.send(
                        200,
                        {
                            "results": app.compare(
                                body["pixels"],
                                body.get("fusion", "original"),
                            )
                        },
                    )
                else:
                    self.send(404, {"error": "Not found"})
            except (ValueError, KeyError, TypeError) as exc:
                self.send(400, {"error": str(exc)})
            except Exception:
                import traceback

                traceback.print_exc()
                self.send(500, {"error": "Inference failed; see the local server log"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        type=Path,
        default=LETTERS / "artifacts/hex12-clean/models.json",
    )
    parser.add_argument("--data", type=Path, default=LETTERS / "data/hex12/preview.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    app = LetterApp(args.models, args.data)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Pixel Letters: http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()
