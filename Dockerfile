# Stage 1: Builder with full tools
FROM python:3.10-bullseye AS builder

RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    curl \
    unzip \
    libgtk-3-dev \
    libboost-all-dev \
    libopenblas-dev \
    liblapack-dev \
    libx11-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ✅ Download MediaPipe model into /app
RUN wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    -O /app/face_landmarker.task

# Stage 2: Slim runtime image
FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    libgtk-3-0 \
    libboost-all-dev \
    libopenblas-dev \
    liblapack-dev \
    libx11-6 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed packages and model
COPY --from=builder /usr/local /usr/local
COPY --from=builder /app/face_landmarker.task /app/face_landmarker.task
COPY . .

# Choose API or UI at runtime
ARG MODE=api

CMD ["/bin/sh", "-c", "if [ \"$MODE\" = \"ui\" ]; then streamlit run ui.py --server.port=8501 --server.address=0.0.0.0; else uvicorn Passport_Photo_Api:app --host 0.0.0.0 --port 8000; fi"]
