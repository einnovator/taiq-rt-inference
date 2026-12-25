from __future__ import annotations

import hashlib

import onnx
from onnx import TensorProto, helper
from fastapi.testclient import TestClient

from taiq_rt_inference.app import app


def test_isolated_tokens_batch_inference_and_model_root(tmp_path, monkeypatch):
    model = helper.make_model(helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])], "double",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])]),
        opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, tmp_path / "double.onnx")
    monkeypatch.setenv("TAIQ_MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("TAIQ_CONTROL_TOKEN", "control-secret")
    with TestClient(app) as client:
        a_hash = hashlib.sha256(("a" * 32).encode()).hexdigest()
        b_hash = hashlib.sha256(("b" * 32).encode()).hexdigest()
        assert client.put("/control/endpoints/a", json={"model_path": "double.onnx", "token_hashes": [a_hash]}).status_code == 401
        admin = {"Authorization": "Bearer control-secret"}
        assert client.put("/control/endpoints/a", json={"model_path": "../outside.onnx", "token_hashes": [a_hash]}, headers=admin).status_code == 422
        assert client.put("/control/endpoints/a", json={"model_path": "double.onnx", "token_hashes": [a_hash]}, headers=admin).status_code == 200
        assert client.put("/control/endpoints/b", json={"model_path": "double.onnx", "token_hashes": [b_hash]}, headers=admin).status_code == 200
        data = {"inputs": {"x": [[1, 2], [3, 4]]}}
        assert client.post("/endpoints/a/infer", json=data).status_code == 401
        assert client.post("/endpoints/a/infer", json=data, headers={"Authorization": "Bearer " + "b" * 32}).status_code == 401
        response = client.post("/endpoints/a/infer", json=data, headers={"Authorization": "Bearer " + "a" * 32})
        assert response.status_code == 200
        assert response.json()["outputs"]["y"] == [[2, 4], [6, 8]]
        assert client.put("/control/endpoints/a", json={"model_path": "double.onnx",
            "token_hashes": [a_hash], "token_expires": {a_hash: "2000-01-01T00:00:00+00:00"}},
            headers=admin).status_code == 200
        assert client.post("/endpoints/a/infer", json=data,
            headers={"Authorization": "Bearer " + "a" * 32}).status_code == 401
        assert client.delete("/control/endpoints/a", headers=admin).status_code == 204
        assert client.post("/endpoints/a/infer", json=data, headers={"Authorization": "Bearer " + "a" * 32}).status_code == 404
