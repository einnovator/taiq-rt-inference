"""Token enforcing HTTP gateway for a private MLServer process."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="TaIQ MLServer Gateway", docs_url=None, redoc_url=None)
origins = [part.strip() for part in os.getenv("TAIQ_CORS_ORIGINS", "").split(",") if part.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"])


def _definitions() -> dict:
    raw = os.getenv("TAIQ_BOOTSTRAP_JSON", "{}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError("Invalid endpoint bootstrap configuration")
    return value


def _auth(endpoint_id: str, authorization: str | None) -> dict:
    row = _definitions().get(endpoint_id)
    if not row:
        raise HTTPException(404, "Endpoint not found")
    value = authorization.removeprefix("Bearer ") if authorization else ""
    digest = hashlib.sha256(value.encode()).hexdigest() if value else ""
    if not digest or not any(hmac.compare_digest(digest, item) and
                             (not row.get("token_expires", {}).get(item) or
                              datetime.fromisoformat(row["token_expires"][item]) >
                              datetime.now(timezone.utc))
                             for item in row.get("token_hashes", [])):
        raise HTTPException(401, "Invalid endpoint token")
    return row


def _control(authorization: str | None) -> None:
    expected = os.getenv("TAIQ_CONTROL_TOKEN", "")
    value = authorization.removeprefix("Bearer ") if authorization else ""
    if not expected:
        raise HTTPException(503, "Control API is disabled")
    if not hmac.compare_digest(value, expected):
        raise HTTPException(401, "Invalid control token")


async def _upstream(path: str, payload: dict | None = None):
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=60) as client:
        response = await client.post(path, json=payload or {})
    try:
        body = response.json()
    except ValueError:
        raise HTTPException(502, "Invalid MLServer response") from None
    if response.is_error:
        raise HTTPException(response.status_code, body)
    return body


@app.get("/health/live")
async def live():
    return {"status": "ok"}


@app.get("/health")
async def health():
    return await ready()


@app.get("/health/ready")
async def ready():
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get("http://127.0.0.1:8080/v2/health/ready")
            if response.status_code == 200:
                for endpoint_id, row in _definitions().items():
                    model = row.get("model_name", endpoint_id)
                    response = await client.get(f"http://127.0.0.1:8080/v2/models/{model}/ready")
                    if response.status_code != 200:
                        break
        if response.status_code != 200:
            raise HTTPException(503, "MLServer is not ready")
    except httpx.HTTPError as exc:
        raise HTTPException(503, "MLServer is not ready") from exc
    return {"status": "ready", "models": len(_definitions())}


@app.post("/endpoints/{endpoint_id}/infer")
async def infer(endpoint_id: str, request: Request, authorization: str | None = Header(default=None),
                x_taiq_endpoint_token: str | None = Header(default=None)):
    row = _auth(endpoint_id, x_taiq_endpoint_token or authorization)
    payload = await request.json()
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise HTTPException(422, "Inputs must be a nonempty object")
    tensors = []
    for name, data in inputs.items():
        if not isinstance(data, list) or not data:
            raise HTTPException(422, "Each input must be a nonempty batch")
        shape = [len(data), len(data[0])] if isinstance(data[0], list) else [len(data)]
        tensors.append({"name": name, "shape": shape, "datatype": "FP32", "data": data})
    body = await _upstream(f"/v2/models/{row.get('model_name', endpoint_id)}/infer", {"inputs": tensors})
    return {"outputs": {item["name"]: item.get("data", []) for item in body.get("outputs", [])}}


@app.post("/v2/models/{endpoint_id}/infer")
async def infer_v2(endpoint_id: str, request: Request, authorization: str | None = Header(default=None),
                   x_taiq_endpoint_token: str | None = Header(default=None)):
    row = _auth(endpoint_id, x_taiq_endpoint_token or authorization)
    return await _upstream(f"/v2/models/{row.get('model_name', endpoint_id)}/infer", await request.json())


@app.post("/control/models/{endpoint_id}/{action}")
async def model_control(endpoint_id: str, action: str, authorization: str | None = Header(default=None)):
    _control(authorization)
    if action not in {"load", "unload"} or endpoint_id not in _definitions():
        raise HTTPException(404, "Model operation not found")
    return await _upstream(f"/v2/repository/models/{endpoint_id}/{action}")
