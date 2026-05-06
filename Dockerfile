ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}
ENV PYTHONPATH=/app

ENV HF_HOME=/app/huggingface_models
ENV TRANSFORMERS_CACHE=/app/huggingface_models
ENV PYTHONUNBUFFERED=1 

WORKDIR /app

COPY src/deployment/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && rm -rf /root/.cache \
    && rm -rf /var/lib/apt/lists/* \
    && find /usr/local -type f -name '*.pyc' -delete \
    && find /usr/local -type d -name '__pycache__' -delete


# Cleanup cache to reduce image size
RUN rm -rf ~/.cache ~/.cargo/registry ~/.cargo/git /usr/share/doc /usr/share/man /var/lib/apt/lists/*



COPY src/deployment/ .


CMD ["uvicorn", "maschinenbot_api:app", "--host", "0.0.0.0", "--port", "1419"]
