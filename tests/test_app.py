from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_page_lists_returns():
    response = client.get("/")
    assert response.status_code == 200
    assert "COST" in response.text

def test_mock_enrichment_is_verified():
    response = client.post("/run", data={"provider": "mock"})
    assert response.status_code == 200
    assert "verified" in response.text
    assert "best performer" in response.text
