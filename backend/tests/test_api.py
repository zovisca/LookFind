"""API tests with a fake model, so they run without downloading Grounding DINO."""

import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.boxes import Candidate  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeGrounder:
    name, model_id, device = "fake", "fake-model", "cpu"

    def __init__(self, candidates=None, fail=False):
        self.candidates = candidates if candidates is not None else [Candidate((10, 10, 100, 150), 0.8, "shirt")]
        self.fail = fail
        self.prompts = []

    def predict(self, image, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("boom")
        return self.candidates


def _client(grounder, **settings):
    s = Settings(frontend_dist=__import__("pathlib").Path("/nonexistent"), max_side=400, **settings)
    return TestClient(create_app(s, grounder))


def _img(w=800, h=600, fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(buf, fmt)
    return buf.getvalue()


def _post(c, data=None, query="the white shirt", name="a.jpg"):
    return c.post("/api/ground", files={"file": (name, data if data is not None else _img(), "image/jpeg")},
                  data={"query": query})


def test_health():
    with _client(FakeGrounder()) as c:
        r = c.get("/api/health").json()
    assert r["status"] == "ok" and r["model_id"] == "fake-model"


def test_found_and_boxes_scaled_to_original():
    g = FakeGrounder()
    with _client(g) as c:
        r = _post(c, query="Find the white shirt!")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "found"
    assert g.prompts == ["the white shirt."]
    # Image 800x600 is downscaled to 400x300, so boxes are scaled x2 back to the original.
    assert body["best"]["box"] == {"x1": 20, "y1": 20, "x2": 200, "y2": 300}
    assert (body["image_width"], body["image_height"]) == (800, 600)


def test_not_found():
    with _client(FakeGrounder([Candidate((10, 10, 100, 150), 0.1)])) as c:
        assert _post(c).json()["status"] == "not_found"


@pytest.mark.parametrize(
    "kwargs, status, code",
    [
        ({"query": ""}, 422, "empty_query"),
        ({"data": b"hello"}, 400, "invalid_image"),
        ({"data": b""}, 400, "empty_file"),
    ],
)
def test_errors(kwargs, status, code):
    with _client(FakeGrounder()) as c:
        r = _post(c, **kwargs)
    assert r.status_code == status and r.json()["detail"]["code"] == code


def test_file_too_large():
    with _client(FakeGrounder(), max_upload_mb=0.001) as c:
        r = _post(c)
    assert r.status_code == 413 and r.json()["detail"]["code"] == "file_too_large"


def test_inference_failure_is_reported():
    with _client(FakeGrounder(fail=True)) as c:
        r = _post(c)
    assert r.status_code == 500 and r.json()["detail"]["code"] == "inference_failed"


def test_contrastive_rejects_box_that_matches_another_garment():
    g = FakeGrounder([Candidate((10, 10, 100, 150), 0.53, "shirt")])
    g.name = "grounding-dino"
    with _client(g, contrastive=True) as c:
        body = _post(c, query="the mini skirt").json()
    assert body["status"] == "not_found"
    assert body["prompt"].startswith("the mini skirt. shirt.")


def test_contrastive_keeps_box_that_matches_the_query():
    g = FakeGrounder([Candidate((10, 10, 100, 150), 0.6, "striped shirt")])
    g.name = "grounding-dino"
    with _client(g, contrastive=True) as c:
        assert _post(c, query="the striped shirt").json()["status"] == "found"
