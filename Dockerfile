# The image Render builds and runs.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Packages first: this layer is reused until requirements.txt changes, so code changes build fast.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

# Never run as root inside the container.
RUN useradd --create-home --uid 10001 rag
USER rag

EXPOSE 8000
# Render sets PORT. --proxy-headers: the app sits behind Render's HTTPS proxy.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*' --timeout-graceful-shutdown 3"]
