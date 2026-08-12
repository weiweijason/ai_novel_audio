# Audio Worker - F5-TTS / Whisper 音訊生成
# 硬體需求: RTX 5060 Ti 8GB VRAM

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# 安裝系統依賴
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 建立虛擬環境
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 安裝 Python 依賴
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 複製程式碼
COPY . .

# 模型目錄 (掛載 Volume)
RUN mkdir -p /models/f5-tts /models/whisper /models/musicgen

# 環境變數預設值
ENV API_BASE_URL=http://api:8000
ENV WORKER_ID=audio-01
ENV WORKER_TYPE=audio
ENV WORKER_HOSTNAME=audio-worker
ENV S3_ENDPOINT=http://minio:9000
ENV S3_BUCKET=assets
ENV F5_TTS_MODEL_PATH=/models/f5-tts/model_1250000.safetensors
ENV WHISPER_MODEL_SIZE=medium
ENV MUSICGEN_MODEL_PATH=/models/musicgen
ENV SAMPLE_RATE=44100
ENV AUDIO_FORMAT=wav
ENV VOICE_CLONE_ENABLED=true

# 禁用 Python 輸出緩衝，讓日誌即時顯示
ENV PYTHONUNBUFFERED=1

# 啟動命令
CMD ["python", "-u", "main.py"]
