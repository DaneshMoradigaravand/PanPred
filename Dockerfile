# PanPred in a container, with the command line tool and the web interface.
#
#   docker build -t panpred .
#   docker run --rm -v "$PWD:/data" panpred predict --fasta /data/isolate.fasta \
#       --panel /data/pan_genome_reference.fa --model-dir /data/models
#
# For the graphical interface, publish the port and bind to every interface so
# it is reachable from the host:
#
#   docker run --rm -p 8711:8711 -v "$PWD:/data" panpred gui --host 0.0.0.0 \
#       --no-browser --model-dir /data/models
#
FROM python:3.12-slim

LABEL org.opencontainers.image.title="PanPred" \
      org.opencontainers.image.description="Antibiotic resistance prediction for E. coli from pan-genome data" \
      org.opencontainers.image.source="https://github.com/DaneshMoradigaravand/PanPred"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PANPRED_MODEL_DIR=/data/models

WORKDIR /opt/panpred

# Dependencies first, so a code change does not rebuild the scientific stack.
COPY pyproject.toml README.md ./
COPY panpred/_version.py panpred/_version.py
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir "numpy>=1.23" "pandas>=1.5" "scikit-learn>=1.2" \
      "scipy>=1.9" "joblib>=1.2" "fastapi>=0.110" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9"

COPY . .
RUN python -m pip install --no-cache-dir --no-deps -e .

# Run as a normal user: the container reads genome files the user mounts, and
# needs no privileges at all.
RUN useradd --create-home --uid 1000 panpred && chown -R panpred /opt/panpred
USER panpred

WORKDIR /data
EXPOSE 8711
ENTRYPOINT ["panpred"]
CMD ["--help"]
