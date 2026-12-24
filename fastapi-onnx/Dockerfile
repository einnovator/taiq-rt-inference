FROM python:3.12-slim
RUN groupadd -r taiq && useradd -r -g taiq -d /app taiq
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .
USER taiq
ENV TAIQ_MODEL_ROOT=/models
EXPOSE 8088 8089
CMD ["uvicorn", "taiq_rt_inference.app:app", "--host", "0.0.0.0", "--port", "8088"]
