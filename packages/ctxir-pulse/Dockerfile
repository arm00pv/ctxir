FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

RUN useradd -m -u 10001 pulse && mkdir -p /data && chown -R pulse:pulse /data
USER pulse

EXPOSE 8790
ENTRYPOINT ["ctxir-pulse", "serve", "--host", "0.0.0.0", "--port", "8790", "--db", "/data/ctxir-pulse.db"]
