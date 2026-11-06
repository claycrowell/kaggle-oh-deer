# CPU image: ONNX Runtime only, both models baked in.
# Build from the repo root after downloading the release models into models/:
#   docker build -t oh-deer .
#   docker run --rm -v "$PWD/images:/data" oh-deer /data -o /data/predictions.csv
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

WORKDIR /app
# Dependencies first, so code edits don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY LICENSE NOTICE predict.py ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY models ./models

ENTRYPOINT ["/app/.venv/bin/python", "/app/predict.py", "--model", "/app/models/dinov2_l448", "--detector", "/app/models/mdv6_rtdetr_c"]
CMD ["--help"]
