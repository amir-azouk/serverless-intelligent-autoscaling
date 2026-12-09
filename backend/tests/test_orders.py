
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_create_order_successfully():
    response = client.post(
        "/orders",
        json={
            "product_id": "laptop-001",
            "quantity": 2
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == "laptop-001"
    assert data["quantity"] == 2
    assert data["status"] == "completed"
    assert isinstance(data["order_id"], str)
    assert isinstance(data["processing_time_ms"], (int, float))
    assert isinstance(data["timestamp"], str)


def test_order_with_zero_quantity_is_rejected():
    response = client.post(
        "/orders",
        json={
            "product_id": "laptop-001",
            "quantity": 0
        }
    )

    assert response.status_code == 422


def test_order_with_negative_quantity_is_rejected():
    response = client.post(
        "/orders",
        json={
            "product_id": "laptop-001",
            "quantity": -5
        }
    )

    assert response.status_code == 422


def test_order_with_quantity_over_100_is_rejected():
    response = client.post(
        "/orders",
        json={
            "product_id": "laptop-001",
            "quantity": 101
        }
    )

    assert response.status_code == 422


def test_order_with_empty_product_id_is_rejected():
    response = client.post(
        "/orders",
        json={
            "product_id": "",
            "quantity": 2
        }
    )

    assert response.status_code == 422


def test_order_with_missing_product_id_is_rejected():
    response = client.post(
        "/orders",
        json={
            "quantity": 2
        }
    )

    assert response.status_code == 422
