# taiq-rt-inference
TaIQ Runtime for inference endpoints
# TaIQ inference runtime

The `fastapi-onnx` runtime serves ONNX models from a mounted model directory.
It exposes separate control and inference APIs. Every inference endpoint has its
own bearer token; the control API requires `TAIQ_CONTROL_TOKEN`. The control
API accepts only model paths inside `TAIQ_MODEL_ROOT` and never accepts code or
remote URLs. Keep the service behind TLS and restrict control network access.

```bash
uv sync
TAIQ_CONTROL_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  uv run uvicorn taiq_rt_inference.app:app --host 127.0.0.1 --port 8088
```

See `fastapi-onnx/compose.yaml` for a local deployment. The other engine
directories document the planned runtime adapters and their container bases;
they do not yet have a validated authenticated serving implementation.
