import io

from PIL import Image

import app as app_module


def auth_headers():
    return {"X-API-Key": "replace-me"}


def test_health_endpoint():
    client = app_module.app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_predict_rejects_invalid_api_key(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "replace-me")
    client = app_module.app.test_client()
    response = client.post("/predict")
    assert response.status_code == 401


def test_predict_requires_image(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "replace-me")
    client = app_module.app.test_client()
    response = client.post("/predict", headers=auth_headers())
    assert response.status_code == 400


def test_predict_returns_png(monkeypatch):
    monkeypatch.setattr(app_module, "API_KEY", "replace-me")

    def fake_predict_mask(image):
        return Image.new("L", image.size, 255)

    monkeypatch.setattr(app_module, "predict_mask", fake_predict_mask)
    image = Image.new("RGB", (8, 8), "white")
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    payload.seek(0)

    client = app_module.app.test_client()
    response = client.post(
        "/predict",
        data={"image": (payload, "aerial.png")},
        headers=auth_headers(),
    )

    assert response.status_code == 200
    assert response.mimetype == "image/png"
