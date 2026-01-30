import httpx
import pytest

def test_health_endpoint():
    """Vérifie que l'API répond bien sur /health"""
    with httpx.Client(base_url="http://127.0.0.1:8000") as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "online"

def test_predict_endpoint_simulation():
    """Simule une requête de prédiction avec des données fictives"""
    url = "http://127.0.0.1:8000/predict"
    
    # Simulation de données brutes (10 points au lieu de 65k pour le test)
    payload = {
        "area": "europe",
        "snapshot_minus_6h": {
            "timestamp": "2026-01-28T10:00:00",
            "data": {"t2m": [280.0] * 10}
        },
        "snapshot_t0": {
            "timestamp": "2026-01-28T16:00:00",
            "data": {"t2m": [281.0] * 10}
        },
        "prediction_steps": 1
    }
    
    with httpx.Client() as client:
        response = client.post(url, json=payload, timeout=30.0)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "T+6h" in data["predictions"]

if __name__ == "__main__":
    print("🚀 Lancement des tests de l'API...")
    test_health_endpoint()
    test_predict_endpoint_simulation()
    print("✅ Tous les tests sont passés !")