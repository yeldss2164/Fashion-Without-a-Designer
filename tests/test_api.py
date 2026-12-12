from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_prediction():
    response = client.post(
        "/predict", json={"pixels": [0.5] * 784}
    )

    assert response.status_code == 200
    assert "prediction" in response.json()


def test_confidence():
    response = client.post(
        "/predict", json={"pixels": [0.5] * 784}
    )

    assert 0 <= response.json()["confidence"] <= 1


def test_wrong_size():
    response = client.post(
        "/predict", json={"pixels": [0.5] * 100}
    )

    assert response.status_code == 422


def test_invalid_pixels():
    response = client.post(
        "/predict", json={"pixels": [2] * 784}
    )

    assert response.status_code == 422