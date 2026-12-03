# Build the same ZEISS reader revision used by the Windows package.
FROM python:3.12-slim-bookworm AS czi-build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential git libeigen3-dev libssl-dev rapidjson-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

ARG CZI_REVISION=da1d0e5705becbbadaac723d34fb26db4a088367
RUN git clone https://github.com/ZEISS/pylibczirw.git /tmp/pylibczirw \
    && git -C /tmp/pylibczirw checkout --detach "$CZI_REVISION" \
    && git -C /tmp/pylibczirw submodule update --init --recursive \
    && python -m pip install --no-cache-dir 'cmake>=3.26,<4' packaging setuptools wheel \
    && python -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --wheel-dir /wheels /tmp/pylibczirw

FROM python:3.12-slim-bookworm

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 libssl3 libstdc++6 zlib1g \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" torch

RUN --mount=type=bind,from=czi-build,source=/wheels,target=/wheels \
    python -m pip install --no-cache-dir /wheels/*.whl 'cmake>=3.26,<4' \
        lightning matplotlib numpy pandas PyYAML seaborn tensorboard tqdm ipython \
    && python -m pip check


WORKDIR /app
WORKDIR /app/data
WORKDIR /app/counting_results
WORKDIR /app/training_results
WORKDIR /app

