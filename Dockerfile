FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
WORKDIR /srv/aislerank
COPY pyproject.toml README.md ./
COPY src ./src
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ".[telemetry,platform,vectors]"
ARG RANK_TORCH=0
RUN if [ "$RANK_TORCH" = 1 ]; then pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6"; fi
RUN mkdir -p /state && chown 65532:65532 /state
ENV RANK_FEEDBACK_DB=/state/feedback.sqlite3
USER 65532:65532
HEALTHCHECK --interval=15s --timeout=3s CMD ["python","-c","import urllib.request;urllib.request.urlopen('http://localhost:8001/healthz',timeout=2)"]
EXPOSE 8001
CMD ["python","-m","uvicorn","aislerank.main:app","--host","0.0.0.0","--port","8001"]
