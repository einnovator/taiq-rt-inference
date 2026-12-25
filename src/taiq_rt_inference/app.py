"""Authenticated ONNX inference with a separate control API."""
from __future__ import annotations

import hmac
import os
import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

@asynccontextmanager
async def lifespan(application):
    from .grpc_server import start_server
    _restore()
    server = start_server()
    try:
        yield
    finally:
        if server:
            server.stop(grace=5)


app = FastAPI(title="TaIQ Inference Runtime", docs_url=None, redoc_url=None,
              lifespan=lifespan)
origins = [value.strip() for value in os.environ.get("TAIQ_CORS_ORIGINS", "").split(",") if value.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"],
                       allow_headers=["Authorization", "Content-Type"], max_age=600)
_lock = RLock()
_sessions: dict[str, ort.InferenceSession] = {}
_definitions: dict[str, dict] = {}


def _state_path() -> Path | None:
    value = os.environ.get("TAIQ_STATE_FILE")
    return Path(value) if value else None


def _persist() -> None:
    path = _state_path()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(_definitions, file)
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def _restore() -> None:
    bootstrap = os.environ.get("TAIQ_BOOTSTRAP_JSON")
    if bootstrap:
        data = json.loads(bootstrap)
        if not isinstance(data, dict):
            raise RuntimeError("Invalid inference bootstrap configuration")
        with _lock:
            for endpoint_id, row in data.items():
                session = ort.InferenceSession(str(_model(row["model_path"])),
                                               providers=["CPUExecutionProvider"])
                _sessions[endpoint_id] = session
                _definitions[endpoint_id] = row
        return
    path = _state_path()
    if path is None or not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    with _lock:
        for endpoint_id, row in data.items():
            try:
                session = ort.InferenceSession(str(_model(row["model_path"])),
                                               providers=["CPUExecutionProvider"])
                _sessions[endpoint_id] = session
                _definitions[endpoint_id] = row
            except Exception:
                continue


def _control(authorization: str | None) -> None:
    expected = os.environ.get("TAIQ_CONTROL_TOKEN") or ""
    if not expected:
        raise HTTPException(503, "Control token is not configured")
    value = authorization.removeprefix("Bearer ") if authorization else ""
    if not hmac.compare_digest(value, expected):
        raise HTTPException(401, "Invalid control token")


def _root() -> Path:
    return Path(os.environ.get("TAIQ_MODEL_ROOT", "/models")).resolve()


def _model(path: str) -> Path:
    root = _root()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or resolved.suffix.lower() != ".onnx" or not resolved.is_file():
        raise HTTPException(422, "Model must be an ONNX file inside the model root")
    return resolved


def _authorized(endpoint_id: str, authorization: str | None) -> dict:
    from datetime import datetime, timezone
    with _lock:
        row = _definitions.get(endpoint_id)
    if row is None:
        raise HTTPException(404, "Endpoint not found")
    value = authorization.removeprefix("Bearer ") if authorization else ""
    digest = hashlib.sha256(value.encode()).hexdigest() if value else ""
    if not digest or not any(hmac.compare_digest(digest, item) and
                             (not row.get("token_expires", {}).get(item) or
                              datetime.fromisoformat(row["token_expires"][item]) >
                              datetime.now(timezone.utc))
                             for item in row["token_hashes"]):
        raise HTTPException(401, "Invalid endpoint token")
    return row


class EndpointConfig(BaseModel):
    model_path: str = Field(min_length=1)
    token_hashes: list[str] = Field(min_length=1)
    token_expires: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def _valid_hash(cls, value: str) -> bool:
        return len(value) == 64 and all(char in "0123456789abcdef" for char in value)

    @field_validator("token_hashes")
    @classmethod
    def _check(cls, hashes: list[str]) -> list[str]:
        if not all(EndpointConfig._valid_hash(value) for value in hashes):
            raise ValueError("Token hashes must be SHA-256 hex digests")
        return hashes

    @field_validator("token_expires")
    @classmethod
    def _check_expirations(cls, expirations: dict[str, str]) -> dict[str, str]:
        from datetime import datetime

        for digest, expiry in expirations.items():
            if not cls._valid_hash(digest) or datetime.fromisoformat(expiry).tzinfo is None:
                raise ValueError("Token expirations need a hash and timezone-aware timestamp")
        return expirations


class InferenceRequest(BaseModel):
    inputs: dict[str, list | dict]


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready():
    expected = os.environ.get("TAIQ_BOOTSTRAP_JSON")
    if expected and not _sessions:
        raise HTTPException(503, "No models loaded")
    return {"status": "ready", "models": len(_sessions)}


@app.put("/control/endpoints/{endpoint_id}")
def configure_endpoint(endpoint_id: str, value: EndpointConfig,
                       authorization: str | None = Header(default=None)):
    _control(authorization)
    if not endpoint_id or "/" in endpoint_id or len(endpoint_id) > 120:
        raise HTTPException(422, "Invalid endpoint ID")
    path = _model(value.model_path)
    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise HTTPException(422, "Could not load ONNX model") from exc
    with _lock:
        _sessions[endpoint_id] = session
        _definitions[endpoint_id] = {"model_path": value.model_path,
                                      "token_hashes": value.token_hashes,
                                      "token_expires": value.token_expires}
        _persist()
    return {"id": endpoint_id, "inputs": [item.name for item in session.get_inputs()],
            "outputs": [item.name for item in session.get_outputs()]}


@app.delete("/control/endpoints/{endpoint_id}", status_code=204)
def remove_endpoint(endpoint_id: str, authorization: str | None = Header(default=None)):
    _control(authorization)
    with _lock:
        _sessions.pop(endpoint_id, None)
        _definitions.pop(endpoint_id, None)
        _persist()


@app.get("/endpoints/{endpoint_id}/ready")
def ready(endpoint_id: str, authorization: str | None = Header(default=None)):
    _authorized(endpoint_id, authorization)
    return {"ready": endpoint_id in _sessions}


@app.post("/endpoints/{endpoint_id}/infer")
def infer(endpoint_id: str, payload: InferenceRequest,
          authorization: str | None = Header(default=None)):
    _authorized(endpoint_id, authorization)
    with _lock:
        session = _sessions.get(endpoint_id)
    if session is None:
        raise HTTPException(503, "Model is not loaded")
    return _run(session, payload.inputs)


def _run(session: ort.InferenceSession, inputs: dict) -> dict:
    expected = {item.name: item for item in session.get_inputs()}
    if set(inputs) != set(expected):
        raise HTTPException(422, f"Expected inputs: {', '.join(expected)}")
    try:
        values = {name: np.asarray(inputs[name], dtype=_dtype(spec.type))
                  for name, spec in expected.items()}
        outputs = session.run(None, values)
    except (ValueError, TypeError, ort.capi.onnxruntime_pybind11_state.InvalidArgument) as exc:
        raise HTTPException(422, "Invalid inference input") from exc
    return {"outputs": {spec.name: value.tolist()
                        for spec, value in zip(session.get_outputs(), outputs)}}


def _dtype(onnx_type: str):
    return {"tensor(float)": np.float32, "tensor(double)": np.float64,
            "tensor(int64)": np.int64, "tensor(int32)": np.int32,
            "tensor(bool)": np.bool_, "tensor(string)": str}.get(onnx_type)
