"""Optional TLS gRPC inference endpoint using a compact JSON wire format."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import grpc
from fastapi import HTTPException

from .app import _authorized, _lock, _run, _sessions


def _predict(request: bytes, context) -> bytes:
    try:
        payload = json.loads(request)
        metadata = dict(context.invocation_metadata())
        endpoint_id = payload["endpoint_id"]
        _authorized(endpoint_id, metadata.get("authorization"))
        with _lock:
            session = _sessions.get(endpoint_id)
        if session is None:
            context.abort(grpc.StatusCode.UNAVAILABLE, "Model is not loaded")
        return json.dumps(_run(session, payload["inputs"])).encode()
    except HTTPException as exc:
        code = grpc.StatusCode.UNAUTHENTICATED if exc.status_code == 401 else \
            grpc.StatusCode.NOT_FOUND if exc.status_code == 404 else grpc.StatusCode.INVALID_ARGUMENT
        context.abort(code, str(exc.detail))
    except (KeyError, ValueError, TypeError):
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid inference request")


def start_server():
    if os.environ.get("TAIQ_GRPC_ENABLED", "").lower() not in {"1", "true", "yes"}:
        return None
    cert_path = os.environ.get("TAIQ_GRPC_CERT", "")
    key_path = os.environ.get("TAIQ_GRPC_KEY", "")
    if not cert_path or not key_path:
        raise RuntimeError("gRPC requires a TLS certificate and private key")
    server = grpc.server(ThreadPoolExecutor(max_workers=8))
    handler = grpc.method_handlers_generic_handler("taiq.inference.v1.Inference", {
        "Predict": grpc.unary_unary_rpc_method_handler(_predict,
            request_deserializer=lambda raw: raw, response_serializer=lambda raw: raw)})
    server.add_generic_rpc_handlers((handler,))
    credentials = grpc.ssl_server_credentials(((Path(key_path).read_bytes(),
                                                 Path(cert_path).read_bytes()),))
    port = server.add_secure_port(os.environ.get("TAIQ_GRPC_BIND", "0.0.0.0:8089"), credentials)
    if not port:
        raise RuntimeError("Could not bind the inference gRPC port")
    server.start()
    return server
