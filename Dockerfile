# Download and verify the checkpoint once per image build, outside the web root.
FROM python:3.11-slim AS diffusion-assets
COPY scripts/fetch_diffusion_model.py /fetch_diffusion_model.py
RUN python /fetch_diffusion_model.py /opt/diffusion-model

FROM python:3.11-slim AS base

# Set Python to run in unbuffered mode and disable writing .pyc files.
# SDL_*=dummy lets pygame render FrozenLake frames headlessly (no display/audio).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080 \
    SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy

WORKDIR /app

# System deps needed for building scientific stack and OpenCV runtime
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
        libsm6 \
        libxext6 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --from=diffusion-assets /opt/diffusion-model /opt/diffusion-model

# Copy the application code
COPY . .

# Catch incompatible native libraries or a bad graph before a revision is deployed.
RUN python -m scripts.check_diffusion_model

# Cloud Run listens on $PORT (default 8080)
EXPOSE 8080

CMD ["python", "app.py"]

