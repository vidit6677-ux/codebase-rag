from unittest.mock import MagicMock, patch

import requests
from fastapi.testclient import TestClient

from services.gateway import main as gateway

SOURCE = {
    "file_path": "json.hpp", "start_line": 1, "end_line": 5,
    "kind": "function", "text": "int f() {}", "score": 0.9,
}


def ok(payload):
    resp = MagicMock(status_code=200)
    resp.json.return_value = payload
    return resp


def fake_post(url, json, timeout):
    if url.endswith("/embed"):
        return ok({"embedding": [0.1, 0.2]})
    if url.endswith("/retrieve"):
        return ok({"sources": [SOURCE]})
    return ok({"answer": "It uses basic_json [Source 1]."})


def test_query_happy_path_calls_all_three_services():
    with patch.object(gateway.requests, "post", side_effect=fake_post) as post:
        with TestClient(gateway.app) as client:
            response = client.post("/query", json={"question": "What is basic_json?"})
    assert response.status_code == 200
    assert response.json()["answer"].startswith("It uses basic_json")
    assert response.json()["sources"][0]["file_path"] == "json.hpp"
    assert post.call_count == 3


def test_unreachable_service_returns_502_not_500():
    with patch.object(gateway.requests, "post", side_effect=requests.ConnectionError("down")):
        with TestClient(gateway.app) as client:
            response = client.post("/query", json={"question": "anything"})
    assert response.status_code == 502
    assert "Embedding service unreachable" in response.json()["detail"]


def test_timeout_returns_504():
    with patch.object(gateway.requests, "post", side_effect=requests.Timeout()):
        with TestClient(gateway.app) as client:
            response = client.post("/query", json={"question": "anything"})
    assert response.status_code == 504


def test_overlong_question_is_rejected():
    with TestClient(gateway.app) as client:
        response = client.post("/query", json={"question": "x" * 1001})
    assert response.status_code == 422
