"""Start MLServer behind the TaIQ token gateway."""
from __future__ import annotations

import os
import base64
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile


def main() -> None:
    source = Path(os.getenv("TAIQ_MODEL_ROOT", "/models")) / "model.zip"
    encoded = os.getenv("TAIQ_MODEL_BUNDLE_B64")
    if encoded:
        source = Path(tempfile.mkdtemp(prefix="taiq-model-")) / "model.zip"
        source.write_bytes(base64.b64decode(encoded, validate=True))
    elif not source.is_file():
        raise RuntimeError("MLServer model bundle is missing")
    destination = Path(tempfile.mkdtemp(prefix="taiq-mlserver-"))
    with ZipFile(source) as bundle:
        for item in bundle.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination):
                raise RuntimeError("Model bundle contains an unsafe path")
        bundle.extractall(destination)
    server = subprocess.Popen(["mlserver", "start", str(destination)],
                              env={**os.environ, "MLSERVER_HTTP_PORT": "8080",
                                   "MLSERVER_GRPC_PORT": "8081", "MLSERVER_METRICS_PORT": "8082"})
    try:
        subprocess.run(["uvicorn", "taiq_rt_inference.mlserver_gateway:app", "--host", "0.0.0.0",
                        "--port", os.getenv("TAIQ_GATEWAY_PORT", "8088")], check=True)
    finally:
        server.terminate()
        server.wait(timeout=20)
        shutil.rmtree(destination, ignore_errors=True)
        if encoded:
            shutil.rmtree(source.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
