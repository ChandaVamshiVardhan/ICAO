# Stage 1: Builder with full tools
FROM python:3.10-slim AS builder

# Install necessary build tools for Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    curl \
    unzip \
    libgtk-3-dev \
    libboost-all-dev \
    libopenblas-dev \
    liblapack-dev \
    libx11-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ✅ Download MediaPipe face_landmarker model into /app
RUN wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    -O /app/face_landmarker.task

# Stage 2: Runtime image
FROM python:3.10-slim

# Install only minimal runtime dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgtk-3-0 \
    libgl1 \
    libopenblas-dev \
    liblapack-dev \
    libx11-6 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app


# Copy Python environment and model from builder
COPY --from=builder /usr/local /usr/local
COPY --from=builder /app/face_landmarker.task /app/face_landmarker.task
COPY . .

# Choose mode: ui or api
ARG MODE=api

CMD ["/bin/sh", "-c", "if [ \"$MODE\" = \"ui\" ]; then streamlit run ui.py --server.port=8501 --server.address=0.0.0.0; else uvicorn Passport_Photo_Api:app --host 0.0.0.0 --port 8900; fi"]
