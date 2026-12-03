# Use the host-compatible CUDA/PyTorch runtime pinned by digest; no driver installation.
ARG TRAINER_BASE_IMAGE
FROM ${TRAINER_BASE_IMAGE}
USER root
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libopenal1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 skybot && useradd --uid 10001 --gid 10001 --no-create-home skybot
COPY docker/trainer/requirements.txt /tmp/trainer-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/trainer-requirements.txt
COPY developmental_ai /app/developmental_ai
COPY configs /app/configs
COPY scripts/run.py /app/scripts/run.py
COPY tools/compose_run_config.py /app/tools/compose_run_config.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/tmp
USER 10001:10001
ENTRYPOINT ["python", "-m", "developmental_ai.cluster.worker"]
