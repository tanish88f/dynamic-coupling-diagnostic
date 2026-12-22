# Locked container for reproducing the SCP v1.0 numbers from released derived artifacts.
# Build:  docker build -t scp-repro:1.0 -f repro/Dockerfile .
# Run  :  docker run --rm -v "$PWD:/work" -w /work scp-repro:1.0 python repro/run_all_checks.py
FROM python:3.13.7-slim

# TeX is NOT installed here: the container reproduces NUMBERS. To rebuild the PDF use a
# TeX Live 2026 image (see repro/README.md, "Rebuilding the manuscript").
WORKDIR /work
COPY repro/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir -r /tmp/requirements.lock.txt
ENV PYTHONHASHSEED=0
CMD ["python", "repro/run_all_checks.py"]
