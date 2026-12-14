FROM python:3.12-slim
WORKDIR /srv/aislerank
COPY pyproject.toml README.md ./
COPY src ./src
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ".[telemetry,platform,vectors]"
EXPOSE 8001
CMD ["python","-m","uvicorn","aislerank.main:app","--host","0.0.0.0","--port","8001"]
