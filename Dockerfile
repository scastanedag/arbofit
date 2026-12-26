# The model, the command-line tool and nothing else.
#
#     docker build -t arbofit:1.0.0 .
#     docker run --rm -v "$PWD:/work" -w /work arbofit:1.0.0 \
#         arbofit run examples/tampa_2026/tampa_2026.yaml
#
# The image exists so that a fit run on a cluster, on a laptop and in a reviewer's hands is the
# same fit. OMP_NUM_THREADS is pinned to 1 because the parallelism that matters here is across
# simulations, and letting BLAS spawn threads inside each one makes a run slower and its timing
# unpredictable.
FROM python:3.12-slim

ENV OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential fonts-liberation \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/arbofit
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

ENTRYPOINT []
CMD ["arbofit", "--help"]
