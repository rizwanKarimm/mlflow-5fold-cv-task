# Base image
FROM python:3.12-slim

# Prevent Python from writing pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install Python packages
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir \
    mlflow==2.9.2 \
    scikit-learn==1.3.2 \
    pandas==2.1.4 \
    numpy==1.26.2 \
    matplotlib==3.8.2 \
    seaborn==0.13.0 \
    joblib==1.3.2 \
    pytest==9.0.2

# Copy project files into container
COPY ../instruction.md ../task.toml ./
COPY ../solution ./solution
COPY ../tests ./tests

# Create empty folders for outputs
RUN mkdir -p workspace/output logs/verifier

# Default command
CMD ["/bin/bash"]
