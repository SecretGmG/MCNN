import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch

from mcnn_letters.packed import PackedConfig, PackedNetwork
from mcnn_letters.packed.pruning import prune_single_conv
from mcnn_letters.webapp import LetterApp, make_handler


@pytest.fixture
def app(tmp_path):
    torch.set_num_threads(1)
    model = PackedNetwork(
        PackedConfig("web-toy", image=(14, 14), hidden=((8, 2),), classes=3)
    ).compile()
    model.save(tmp_path / "model.pt", {"classes": ["A", "B", "C"]})
    registry = {
        "default": "toy",
        "models": [
            {
                "id": "toy",
                "name": "Test model",
                "checkpoint": "model.pt",
                "validation_accuracy": 0.5,
            }
        ],
    }
    (tmp_path / "models.json").write_text(json.dumps(registry))
    splits = {
        name: {
            "images": torch.randint(2, (6, 1, 28, 28), dtype=torch.uint8),
            "labels": torch.arange(6) % 3,
        }
        for name in ("train", "validation", "test")
    }
    torch.save(
        {
            "format": "mcnn.letters.data.v1",
            "classes": ["A", "B", "C"],
            "splits": splits,
        },
        tmp_path / "data.pt",
    )
    return LetterApp(tmp_path / "models.json", tmp_path / "data.pt")


def test_prediction_is_exact_and_blank_is_not_a_letter(app):
    pixels = torch.randint(2, (14, 14)).tolist()
    result = app.predict("toy", pixels)
    model, info = app.model("toy")
    expected = model(torch.tensor(pixels)[None, None])[0]
    assert [r["score"] for r in result["scores"]] == expected.tolist()
    assert result["prediction"] == info["classes"][int(expected.argmax())]
    assert result["leaders"] == [
        letter
        for letter, value in zip(info["classes"], expected)
        if value == expected.max()
    ]
    assert app.predict("toy", [[0] * 14 for _ in range(14)])["prediction"] is None
    with pytest.raises(ValueError):
        app.predict("toy", [[0]])
    pixels[0][0] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        app.predict("toy", pixels)


def test_http_app_samples_and_comparison(app):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert b"Pixel Letters" in urlopen(base).read()
        for asset, mime in [("app.js", "text/javascript"), ("styles.css", "text/css")]:
            with urlopen(base + "/" + asset) as response:
                assert response.headers.get_content_type() == mime
                assert len(response.read()) > 100
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/webapp.py")
        assert error.value.code == 404
        models = json.load(urlopen(base + "/api/models"))
        assert models["models"][0]["image"] == [14, 14]
        sample = json.load(urlopen(base + "/api/sample?model=toy&label=B"))
        assert sample["expected"] == "B" and len(sample["pixels"]) == 14
        request = Request(
            base + "/api/predict",
            data=json.dumps({"model": "toy", "pixels": sample["pixels"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        response = json.load(urlopen(request))
        assert len(response["scores"]) == 3
        compare = Request(
            base + "/api/compare",
            data=json.dumps({"pixels": sample["pixels"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert len(json.load(urlopen(compare))["results"]) == 1
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/missing")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_structured_pruning_preserves_full_model_when_nothing_removed():
    torch.manual_seed(11)
    cfg = PackedConfig(
        "prune-toy",
        image=(8, 8),
        conv=((4, 4, 2, 4, 2),),
        hidden=((8, 2),),
        classes=3,
        weight_bits=4,
        rail_mode="auto",
        learned_weight_scale=True,
    )
    source = PackedNetwork(cfg)
    x = torch.randint(2, (16, 1, 8, 8)).float()
    source.calibrate(x)
    labels = torch.arange(16) % 3
    same, _ = prune_single_conv(source, x, labels, 4, 8, "same")
    assert torch.equal(source.compile()(x), same.compile()(x))
    smaller, _ = prune_single_conv(source, x, labels, 2, 4, "small")
    assert smaller.compile()(x).shape == (16, 3)
    assert smaller.compile().physicality()["valid"]
    assert (
        smaller.config.timing()["cold_seconds"] < source.config.timing()["cold_seconds"]
    )


def test_shifted_api_fuses_exact_scores_without_narrowing(app):
    from mcnn_letters.input_processing import reduce_views, view_scores

    pixels = torch.randint(2, (14, 14)).tolist()
    model, _ = app.model("toy")
    views = view_scores(model, torch.tensor(pixels)[None, None], mode="exact")
    for fusion in ("sum", "max"):
        result = app.predict("toy", pixels, fusion=fusion)
        expected = reduce_views(views, fusion)[0]
        assert [r["score"] for r in result["scores"]] == expected.tolist()
        assert result["view_count"] == 5
        assert result["runtime_seconds"] == pytest.approx(
            model.timing()["cold_seconds"] + 0.8
        )
    with pytest.raises(ValueError):
        app.predict("toy", pixels, fusion="vote")
    result = app.predict("toy", pixels)
    assert result["view_count"] == 1
    assert [r["score"] for r in result["scores"]] == views[0, 0].tolist()


def test_retired_example_sources_are_rejected(app):
    for source in ("printed", "alphadigits"):
        with pytest.raises(ValueError, match="Unknown example source"):
            app.sample("toy", "A", source=source)


def test_collection_http_keeps_reviews_blind_and_persistent(app, tmp_path):
    registry = json.loads(app.registry_path.read_text())
    collection_root = tmp_path / "collection"
    registry["collection_root"] = str(collection_root)
    app.registry_path.write_text(json.dumps(registry))
    (tmp_path / "review-queue.json").write_text(
        json.dumps(
            [
                {
                    "id": "sample-1",
                    "source_id": 45,
                    "label": "B",
                    "pixels": [[0] * 12] * 12,
                }
            ]
        )
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(path, body):
        return json.load(
            urlopen(
                Request(
                    base + path,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
            )
        )

    try:
        assert b"12" in urlopen(base + "/collect").read()
        state = post("/api/collection/start", {"mode": "review"})
        assert state["task"]["kind"] == "review" and "label" not in state["task"]
        result = post(
            "/api/collection/answer",
            {
                "session": state["session"],
                "task": state["task"]["id"],
                "action": "ambiguous",
                "mode": "review",
            },
        )
        assert result["task"] is None
        exported = json.load(urlopen(base + "/api/collection/export"))
        assert exported["answers"][0]["action"] == "ambiguous"
        assert exported["answers"][0]["label"] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_teacher_report_routes_are_read_only_and_allowlisted(
    app, tmp_path, monkeypatch
):
    import mcnn_letters.webapp as webapp

    monkeypatch.setattr(webapp, "LETTERS", tmp_path)
    audit = tmp_path / "artifacts/hex12-clean/teacher"
    audit.mkdir(parents=True)
    (audit / "index.html").write_text("Teacher overview")
    (audit / "report.json").write_text('{"kept": 123}')
    (audit / "human-errors.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert urlopen(base + "/teacher").read() == b"Teacher overview"
        assert json.load(urlopen(base + "/api/teacher-overview")) == {"kept": 123}
        response = urlopen(base + "/teacher/assets/human-errors.png")
        assert response.headers["Content-Type"] == "image/png"
        assert response.read().startswith(b"\x89PNG")
        for path in (
            "/teacher/assets/report.json",
            "/teacher/assets/confident-errors.png",
        ):
            with pytest.raises(HTTPError) as error:
                urlopen(base + path)
            assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_open_schematic_folder_requires_registered_file_and_local_origin(
    app, monkeypatch
):
    import mcnn_letters.webapp as webapp

    directory = app.registry_path.parent / "exported"
    directory.mkdir()
    (directory / "model.schem").touch()
    registry = app.registry()
    registry["models"][0]["schematic"] = "exported/model.schem"
    app.registry_path.write_text(json.dumps(registry))
    calls = []
    monkeypatch.setattr(
        webapp.subprocess, "run", lambda args, **kwargs: calls.append(args)
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(model, origin):
        return urlopen(
            Request(
                base + "/api/open-schematic-folder",
                data=json.dumps({"model": model}).encode(),
                headers={"Content-Type": "application/json", "Origin": origin},
            )
        )

    try:
        with urlopen(base + "/api/models") as response:
            assert json.load(response)["models"][0]["has_schematic"]
        with pytest.raises(HTTPError) as error:
            post("toy", "http://unrelated.invalid")
        assert error.value.code == 403 and not calls
        with pytest.raises(HTTPError) as error:
            post(str(directory), base)
        assert error.value.code == 400 and not calls
        with post("toy", base) as response:
            assert json.load(response) == {"opened": True}
        assert len(calls) == 1 and calls[0][1:] == [str(directory)]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_confidence_outputs_reject_using_actual_network(tmp_path):
    from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal

    graph = Network(
        Signal(4),
        metadata={"image": [2, 2], "classes": ["A", "B"], "confidence_outputs": True},
    )
    graph.add(BinaryAffine("sums", ((1, 1, 1, 1), (-1, -1, -1, -1)), (-2, 0)))
    graph.add(MonotonicActivation("confidence", (tuple(range(15)),) * 2))
    graph.save(tmp_path / "network.json")
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "default": "toy",
                "models": [
                    {
                        "id": "toy",
                        "name": "Confidence",
                        "kind": "folded",
                        "checkpoint": "network.json",
                        "runtime_seconds": 1,
                    }
                ],
            }
        )
    )
    torch.save({"classes": ["A", "B"], "splits": {}}, tmp_path / "data.pt")
    app = LetterApp(tmp_path / "models.json", tmp_path / "data.pt")
    for pixels in ([[0, 0], [0, 0]], [[1, 0], [0, 0]]):
        result = app.predict("toy", pixels)
        assert result["rejected"] and result["prediction"] is None
        assert [r["score"] for r in result["scores"]] == [0, 0]
    assert app.predict("toy", [[1, 1], [1, 1]])["prediction"] == "A"
    assert app.model("toy")[1]["confidence_outputs"]
    with pytest.raises(ValueError, match="original drawing"):
        app.predict("toy", [[1, 1], [1, 1]], fusion="max")


def test_grid_challenge_examples_are_labelled_as_synthetic(app, tmp_path, monkeypatch):
    import mcnn_letters.webapp as webapp

    monkeypatch.setattr(webapp, "LETTERS", tmp_path)
    folder = tmp_path / "data/hex12"
    folder.mkdir(parents=True)
    torch.save(
        {
            "classes": ["A", "B", "C"],
            "splits": {
                "validation": {
                    "images": torch.ones(3, 1, 14, 14, dtype=torch.uint8),
                    "labels": torch.arange(3),
                }
            },
        },
        folder / "grid_supplement.pt",
    )
    result = app.sample("toy", "B", source="grid")
    assert result["expected"] == "B"
    assert result["source"] == "Synthetic grid challenge (validation styles)"
    assert len(result["pixels"]) == 14
