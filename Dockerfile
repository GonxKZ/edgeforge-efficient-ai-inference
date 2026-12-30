# The profile for the processor and nothing else: TensorRT and the CUDA libraries cannot be given away in an image.
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

# This image of Python, unlike the slim one, has the compiler that the native module needs.
FROM python:3.12-trixie@sha256:6a5147c10864953ec4f0bfb231392018cf6eef451f6226a1355f8009864d4a31 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The dependencies go first, because they change less than the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra cpu --no-default-groups --no-install-project
COPY CMakeLists.txt LICENSE README.md ./
COPY cmake cmake
COPY native native
COPY src src
RUN uv sync --locked --extra cpu --no-default-groups --no-editable

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# Nothing is installed from here on, and pip is one more program that can have faults.
RUN pip uninstall --yes --root-user-action ignore pip && useradd --uid 10001 --create-home edgeforge
COPY --from=build /app/.venv /app/.venv
COPY configs /app/configs
USER 10001:10001
WORKDIR /home/edgeforge
ENV PATH=/app/.venv/bin:$PATH
HEALTHCHECK NONE
ENTRYPOINT ["edgeforge"]
CMD ["compare", "/app/configs/experiments/synthetic.toml", "/app/configs/quality/synthetic.toml"]
