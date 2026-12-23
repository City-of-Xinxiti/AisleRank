FROM python:3.12-slim
WORKDIR /srv/aislerank
COPY pyproject.toml README.md ./
COPY src ./src
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ".[telemetry,platform,vectors]"
RUN mkdir -p /state && chown 65532:65532 /state
ENV RANK_FEEDBACK_DB=/state/feedback.sqlite3
USER 65532:65532
HEALTHCHECK --interval=15s --timeout=3s CMD ["python","-c","import urllib.request;urllib.request.urlopen('http://localhost:8001/healthz',timeout=2)"]
EXPOSE 8001
CMD ["python","-m","uvicorn","aislerank.main:app","--host","0.0.0.0","--port","8001"]
