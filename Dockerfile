# Multi-stage Dockerfile for running `ctxir proxy` as a minimal, non-root
# prefix-cache reverse-proxy sidecar (OpenAI Chat, Responses, & Anthropic).

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH="/usr/local/cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        ca-certificates \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain stable \
    && python -m pip install --no-cache-dir --upgrade pip "maturin>=1.7,<2.0" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock pyproject.toml README.md ./
COPY crates ./crates
COPY python ./python

RUN maturin build --release --out /wheels -i python3.12


FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.source="https://github.com/arm00pv/ctxir" \
      org.opencontainers.image.description="Prefix-cache-safe Context IR and HTTP/HTTPS reverse-proxy sidecar" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CTXIR_HOST=0.0.0.0 \
    CTXIR_PORT=8787 \
    CTXIR_UPSTREAM=http://host.docker.internal:11434

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin ctxir

COPY --from=builder /wheels/*.whl /tmp/wheels/
RUN python -m pip install --no-cache-dir /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

USER ctxir
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)" || exit 1

ENTRYPOINT ["ctxir", "proxy"]
