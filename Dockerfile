# Wearable Exam Stress — pipeline image.
# Build and run from the repository root:
#   docker build -t wearable-exam-stress .
#   docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/results:/app/results" \
#       -v "$(pwd)/figures:/app/figures" wearable-exam-stress
#
# The dataset is NOT baked into the image: mount a local ./data directory (or
# let the container download it on first run via src/download_data.py).

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# data/, results/ and figures/ are meant to be bind-mounted from the host;
# these empty folders are just fallbacks so the pipeline can create its outputs
# even if the user does not mount them.
RUN mkdir -p data results figures

CMD ["python", "src/run_pipeline.py"]
