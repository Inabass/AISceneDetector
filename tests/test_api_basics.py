def test_health_response_uses_api_envelope(client) -> None:
    response = client.get("/api/v1/health", headers={"x-request-id": "test-request"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["error"] is None
    assert payload["request_id"] == "test-request"
    assert payload["data"]["status"] == "ok"
    assert response.headers["x-request-id"] == "test-request"


def test_settings_update_and_list(client) -> None:
    response = client.put(
        "/api/v1/settings",
        json={"values": {"default_padding_sec": 1.25}},
    )

    assert response.status_code == 200
    payload = response.json()
    setting = next(
        item for item in payload["data"] if item["key"] == "default_padding_sec"
    )
    assert setting["value"] == 1.25
    assert setting["source"] == "database"


def test_request_validation_error_uses_unified_shape(client) -> None:
    response = client.put("/api/v1/settings", json={"values": "not-an-object"})

    assert response.status_code == 422
    payload = response.json()
    assert payload["data"] is None
    assert payload["error"]["error_code"] == "REQUEST_VALIDATION_ERROR"
    assert payload["error"]["recoverable"] is True
    assert payload["error"]["detail"]["errors"]
