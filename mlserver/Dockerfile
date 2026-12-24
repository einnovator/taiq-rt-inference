FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    'mlserver==1.7.1' 'mlserver-sklearn==1.7.1' \
    'mlserver-mlflow==1.7.1' 'fastapi>=0.115,<1' 'httpx>=0.27,<1' 'uvicorn>=0.30,<1'
RUN pip install --no-cache-dir 'uvloop==0.21.0'
RUN pip install --no-cache-dir 'keras==3.16.0' 'jax[cpu]==0.8.2'
RUN pip install --no-cache-dir 'xgboost-cpu==3.2.0' \
    && pip install --no-cache-dir --no-deps 'mlserver-xgboost==1.7.1'
COPY src/taiq_rt_inference/mlserver_gateway.py /opt/taiq/taiq_rt_inference/mlserver_gateway.py
COPY src/taiq_rt_inference/mlserver_launcher.py /opt/taiq/taiq_rt_inference/mlserver_launcher.py
COPY src/taiq_rt_inference/keras_runtime.py /opt/taiq/taiq_rt_inference/keras_runtime.py
RUN touch /opt/taiq/taiq_rt_inference/__init__.py && useradd -u 1000 -M taiq \
    && chown -R taiq:taiq /opt/taiq
ENV PYTHONPATH=/opt/taiq TAIQ_MODEL_ROOT=/models KERAS_BACKEND=jax \
    HOME=/tmp XDG_CACHE_HOME=/tmp/.cache MPLCONFIGDIR=/tmp/.matplotlib
USER 1000
EXPOSE 8088 8296
CMD ["python", "-m", "taiq_rt_inference.mlserver_launcher"]
