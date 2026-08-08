FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 app
WORKDIR /home/app/sensevoice-wyoming

ENV HOME=/home/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SENSEVOICE_LANG=yue \
    SENSEVOICE_LANGUAGE_MODE=force

COPY requirements.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt

# Keep the expensive, checksum-verified model layer cacheable when server.py changes.
COPY fetch_models.py models.sha256 ./
RUN python fetch_models.py \
    && MODELS_DIR="$(python -c 'import os, sense_voice_streaming_asr; print(os.path.join(os.path.dirname(sense_voice_streaming_asr.__file__), "models"))')" \
    && cd "$MODELS_DIR" \
    && sha256sum --check /home/app/sensevoice-wyoming/models.sha256 \
    && chmod -R a=rX "$MODELS_DIR"

COPY server.py LICENSE NOTICE ./
RUN chown -R app:app /home/app/sensevoice-wyoming

USER app
EXPOSE 10300

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import socket; s=socket.create_connection(('127.0.0.1', 10300), 5); s.close()"

CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "10300", "--preload"]
