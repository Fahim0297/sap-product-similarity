# Use an official Python runtime as a parent image
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

# Install dependencies first, so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the service code and the pre-built search index
# (run `python -m scripts.build_index` before `docker build`)
COPY app.py .
COPY src/ ./src/
COPY artifacts/features.npz artifacts/catalogue.parquet ./artifacts/

# Run as a non-root user (Kubernetes best practice)
RUN useradd --create-home --uid 10001 appuser
USER appuser

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Define environment variable
ENV NAME=ProductSimilarityApp

# Lets `docker run` report the container as healthy (Kubernetes uses its own probes)
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run app.py when the container launches
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
