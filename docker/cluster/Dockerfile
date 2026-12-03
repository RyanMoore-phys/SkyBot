# Supply a reviewed python:3.11-slim image pinned by digest at build time.
ARG PYTHON_IMAGE
FROM ${PYTHON_IMAGE}
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/tmp
RUN groupadd --gid 10001 skybot && useradd --uid 10001 --gid 10001 --no-create-home skybot
COPY developmental_ai/__init__.py /app/developmental_ai/__init__.py
COPY developmental_ai/cluster /app/developmental_ai/cluster
USER 10001:10001
ENTRYPOINT ["python", "-m", "developmental_ai.cluster.cli"]
