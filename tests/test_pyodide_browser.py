"""Run the published SDK in Pyodide against a real local ONNX runtime."""
from __future__ import annotations

import hashlib
import importlib
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import onnx
from onnx import TensorProto, helper
from playwright.sync_api import sync_playwright
import uvicorn


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_published_sdk_in_pyodide(tmp_path, monkeypatch):
    page_port, runtime_port = _port(), _port()
    origin = f"http://127.0.0.1:{page_port}"
    monkeypatch.setenv("TAIQ_CORS_ORIGINS", origin)
    monkeypatch.setenv("TAIQ_MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("TAIQ_CONTROL_TOKEN", "control-secret")
    app = importlib.reload(importlib.import_module("taiq_rt_inference.app")).app
    from fastapi.testclient import TestClient

    model = helper.make_model(helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])], "double",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])]),
        opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, tmp_path / "double.onnx")
    token = "browser-token-with-at-least-32-chars"
    digest = hashlib.sha256(token.encode()).hexdigest()
    with TestClient(app) as client:
        response = client.put("/control/endpoints/browser", json={
            "model_path": "double.onnx", "token_hashes": [digest]},
            headers={"Authorization": "Bearer control-secret"})
        assert response.status_code == 200

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            source = f'''<!doctype html><body data-status="loading"><script type="module">
try {{
  const {{loadPyodide}} = await import('https://cdn.jsdelivr.net/pyodide/v0.29.1/full/pyodide.mjs');
  const py = await loadPyodide();
  await py.loadPackage('micropip');
  await py.runPythonAsync(`import micropip
await micropip.install('https://einnovator-pipy.s3.eu-west-1.amazonaws.com/packages/taiq_lib_py-0.1.1-py3-none-any.whl')
from taiq.ml.inference import AsyncInferenceClient
result = await AsyncInferenceClient('http://127.0.0.1:{runtime_port}', 'browser', '{token}').infer({{'x': [[1, 2], [3, 4]]}})
assert result['y'] == [[2, 4], [6, 8]]`);
  document.body.dataset.status='passed';
}} catch(error) {{document.body.dataset.status='failed';document.body.textContent=String(error);}}
</script></body>'''.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(source)))
            self.end_headers()
            self.wfile.write(source)

        def log_message(self, *args):
            pass

    page_server = ThreadingHTTPServer(("127.0.0.1", page_port), Page)
    page_thread = threading.Thread(target=page_server.serve_forever, daemon=True)
    page_thread.start()
    runtime = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=runtime_port, log_level="error"))
    runtime_thread = threading.Thread(target=runtime.run, daemon=True)
    runtime_thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True,
                executable_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
            page = browser.new_page()
            page.goto(origin, wait_until="domcontentloaded")
            page.wait_for_function("document.body.dataset.status !== 'loading'", timeout=120000)
            assert page.locator("body").get_attribute("data-status") == "passed", page.locator("body").inner_text()
            browser.close()
    finally:
        runtime.should_exit = True
        runtime_thread.join(timeout=10)
        page_server.shutdown()
        page_server.server_close()
