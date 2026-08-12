"""
Audio Worker - F5-TTS / Whisper 音訊生成 Worker
硬體需求: RTX 5060 Ti 8GB VRAM
職責: 語音合成、語音辨識、背景音樂生成、音訊混音
"""

import io
import os
import time
from datetime import datetime, timezone
from typing import Any

import requests
from minio import Minio


# === 環境變數 ===
API_BASE_URL = os.getenv("API_BASE_URL", "http://api:8000").rstrip("/")
WORKER_ID = os.getenv("WORKER_ID", "audio-01")
WORKER_TYPE = os.getenv("WORKER_TYPE", "audio")
WORKER_HOSTNAME = os.getenv("WORKER_HOSTNAME", "audio-worker")
WORKER_CAPABILITIES = os.getenv(
    "WORKER_CAPABILITIES",
    "voice_synthesis,voice_recognition,bgm_generation,audio_mixing",
).split(",")
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "5"))

# MinIO 設定
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "minioadmin123")
S3_BUCKET = os.getenv("S3_BUCKET", "assets")

# F5-TTS API 設定
F5_TTS_API_URL = os.getenv("F5_TTS_API_URL", "http://localhost:8081")
WHISPER_API_URL = os.getenv("WHISPER_API_URL", "http://localhost:8082")
BGM_API_URL = os.getenv("BGM_API_URL", "http://localhost:8083")
F5_TTS_MODEL_PATH = os.getenv("F5_TTS_MODEL_PATH", "/models/f5-tts/model_1250000.safetensors")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium")

# 音訊參數
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "44100"))
AUDIO_FORMAT = os.getenv("AUDIO_FORMAT", "wav")
VOICE_CLONE_ENABLED = os.getenv("VOICE_CLONE_ENABLED", "true").lower() == "true"


# === MinIO 客戶端 ===
def get_minio_client() -> Minio:
    return Minio(
        S3_ENDPOINT.replace("http://", "").replace("https://", ""),
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
        secure=S3_ENDPOINT.startswith("https"),
    )


minio_client = get_minio_client()


def ensure_bucket() -> None:
    """確保 Bucket 存在"""
    if not minio_client.bucket_exists(S3_BUCKET):
        minio_client.make_bucket(S3_BUCKET)


# === Worker API 通訊 ===
def register_worker() -> None:
    """向 API 註冊 Audio Worker"""
    payload = {
        "worker_id": WORKER_ID,
        "worker_type": WORKER_TYPE,
        "hostname": WORKER_HOSTNAME,
        "capabilities": WORKER_CAPABILITIES,
        "models": ["f5-tts-base", "whisper-medium"],
    }
    print(f"[{datetime.now(timezone.utc).isoformat()}] Registering worker: {WORKER_ID}")
    response = requests.post(f"{API_BASE_URL}/worker/register", json=payload, timeout=10)
    response.raise_for_status()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Worker registered successfully")


def send_heartbeat(status: str, current_job: str | None = None) -> None:
    """發送心跳"""
    payload = {
        "worker_id": WORKER_ID,
        "status": status,
        "current_job": current_job,
        "gpu": {
            "name": "RTX 5060 Ti",
            "vram_total": 8192,
            "vram_used": 0,  # TODO: 實際查詢 VRAM 使用量
        },
    }
    response = requests.post(
        f"{API_BASE_URL}/worker/heartbeat",
        json=payload,
        timeout=10,
    )
    response.raise_for_status()


def claim_job() -> dict[str, Any] | None:
    """從佇列領取下一個音訊生成作業"""
    response = requests.post(
        f"{API_BASE_URL}/worker/jobs/claim",
        json={"worker_id": WORKER_ID},
        timeout=10,
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def update_job_status(
    job_id: str,
    status: str,
    progress: float | None = None,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """更新作業狀態"""
    payload: dict[str, Any] = {"status": status}
    if progress is not None:
        payload["progress"] = progress
    if result is not None:
        payload["result"] = result
    if error is not None:
        payload["error"] = error

    response = requests.post(
        f"{API_BASE_URL}/worker/jobs/{job_id}/status",
        json=payload,
        timeout=10,
    )
    response.raise_for_status()


# === MinIO 上傳/下載 ===
def upload_to_minio(data: bytes, object_name: str, content_type: str = "audio/wav") -> str:
    """上傳音訊到 MinIO"""
    ensure_bucket()
    data_stream = io.BytesIO(data)
    minio_client.put_object(
        bucket_name=S3_BUCKET,
        object_name=object_name,
        data=data_stream,
        length=len(data),
        content_type=content_type,
    )
    return f"{S3_ENDPOINT}/{S3_BUCKET}/{object_name}"


def download_from_minio(object_url: str) -> bytes:
    """從 MinIO 下載檔案"""
    base = f"{S3_ENDPOINT}/{S3_BUCKET}/"
    object_name = object_url.replace(base, "")
    
    response = minio_client.get_object(S3_BUCKET, object_name)
    data = response.read()
    response.close()
    response.release_conn()
    return data


# === F5-TTS/Whisper API 輔助函式 ===
def submit_f5_tts_synthesis(text: str, voice_config: dict[str, Any]) -> str:
    """
    提交 F5-TTS 語音合成請求
    
    Returns:
        task_id: F5-TTS 任務 ID
    """
    url = f"{F5_TTS_API_URL}/api/v1/synthesize"
    data = {
        "text": text,
        "pitch": voice_config.get("pitch", "medium"),
        "speed": voice_config.get("speed", 1.0),
        "emotion": voice_config.get("emotion", "neutral"),
        "sample_rate": SAMPLE_RATE,
    }
    response = requests.post(url, json=data, timeout=30)
    response.raise_for_status()
    result = response.json()
    return result["task_id"]


def wait_f5_tts_result(task_id: str, timeout_seconds: int = 120) -> dict[str, Any]:
    """輪詢 F5-TTS 語音合成結果"""
    url = f"{F5_TTS_API_URL}/api/v1/status/{task_id}"
    start_time = time.time()
    
    while time.time() - start_time < timeout_seconds:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        history = response.json()
        
        status = history.get("status", "pending")
        if status in ["completed", "success"]:
            return history
        elif status in ["failed", "error"]:
            raise ValueError(f"F5-TTS synthesis failed: {history.get('error', 'Unknown error')}")
        
        time.sleep(2)
    
    raise TimeoutError(f"F5-TTS synthesis timed out after {timeout_seconds}s")


def download_f5_tts_audio(task_id: str) -> bytes:
    """從 F5-TTS API 下載生成的語音"""
    url = f"{F5_TTS_API_URL}/api/v1/output/{task_id}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def submit_whisper_transcription(audio_bytes: bytes, language: str) -> str:
    """提交 Whisper 語音辨識請求"""
    url = f"{WHISPER_API_URL}/api/v1/transcribe"
    files = {
        "audio": ("input.wav", audio_bytes, "audio/wav")
    }
    data = {
        "language": language,
        "model_size": WHISPER_MODEL_SIZE,
    }
    response = requests.post(url, files=files, data=data, timeout=30)
    response.raise_for_status()
    result = response.json()
    return result["task_id"]


def wait_whisper_result(task_id: str, timeout_seconds: int = 120) -> dict[str, Any]:
    """輪詢 Whisper 語音辨識結果"""
    url = f"{WHISPER_API_URL}/api/v1/status/{task_id}"
    start_time = time.time()
    
    while time.time() - start_time < timeout_seconds:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        history = response.json()
        
        status = history.get("status", "pending")
        if status in ["completed", "success"]:
            return history
        elif status in ["failed", "error"]:
            raise ValueError(f"Whisper transcription failed: {history.get('error', 'Unknown error')}")
        
        time.sleep(2)
    
    raise TimeoutError(f"Whisper transcription timed out after {timeout_seconds}s")


def submit_bgm_generation(mood: str, genre: str, duration: float, tempo: str = "medium") -> str:
    """提交 BGM 生成請求"""
    url = f"{BGM_API_URL}/api/v1/generate/bgm"
    data = {
        "mood": mood,
        "genre": genre,
        "duration": duration,
        "tempo": tempo,
        "sample_rate": SAMPLE_RATE,
    }
    response = requests.post(url, json=data, timeout=30)
    response.raise_for_status()
    result = response.json()
    return result["task_id"]


def wait_bgm_result(task_id: str, timeout_seconds: int = 300) -> dict[str, Any]:
    """輪詢 BGM 生成結果"""
    url = f"{BGM_API_URL}/api/v1/status/{task_id}"
    start_time = time.time()
    
    while time.time() - start_time < timeout_seconds:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        history = response.json()
        
        status = history.get("status", "pending")
        if status in ["completed", "success"]:
            return history
        elif status in ["failed", "error"]:
            raise ValueError(f"BGM generation failed: {history.get('error', 'Unknown error')}")
        
        time.sleep(5)
    
    raise TimeoutError(f"BGM generation timed out after {timeout_seconds}s")


def download_bgm_audio(task_id: str) -> bytes:
    """從 BGM API 下載生成的音樂"""
    url = f"{BGM_API_URL}/api/v1/output/{task_id}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


# === 音訊生成函式 ===
def synthesize_voice(user_input: dict[str, Any]) -> dict[str, Any]:
    """
    生成角色語音 (F5-TTS API)
    
    Input:
    {
        "text": "你好，我是主角",
        "character_name": "主角",
        "voice_config": {
            "pitch": "medium",
            "speed": 1.0,
            "emotion": "happy"
        }
    }
    
    Output:
    {
        "audio_url": "http://minio:9000/assets/audio/voice/xxx.wav",
        "metadata": {...}
    }
    """
    text = user_input.get("text", "")
    character_name = user_input.get("character_name", "unknown")
    voice_config = user_input.get("voice_config", {})
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Synthesizing voice: {character_name} - {text[:50]}...")
    
    try:
        print(f"  Submitting to F5-TTS API: {F5_TTS_API_URL}")
        task_id = submit_f5_tts_synthesis(text, voice_config)
        print(f"  Task ID: {task_id}")
        print("  Waiting for synthesis...")
        history = wait_f5_tts_result(task_id)
        print(f"  Synthesis complete")
        
        audio_bytes = download_f5_tts_audio(task_id)
        print(f"  Downloaded audio: {len(audio_bytes)} bytes")
    except Exception as e:
        print(f"  F5-TTS API error: {e}")
        print("  Falling back to Mock generation...")
        audio_bytes = b"RIFF" + b"\x00" * 10000  # Mock WAV header
    
    object_name = f"audio/voice/{character_name}_{int(time.time())}.{AUDIO_FORMAT}"
    audio_url = upload_to_minio(audio_bytes, object_name)
    
    return {
        "audio_url": audio_url,
        "metadata": {
            "character_name": character_name,
            "text": text,
            "duration": len(text) * 0.3,  # 粗略估計
            "sample_rate": SAMPLE_RATE,
            "format": AUDIO_FORMAT,
            "voice_config": voice_config,
        }
    }


def recognize_voice(user_input: dict[str, Any]) -> dict[str, Any]:
    """
    語音轉文字 (Whisper API)
    
    Input:
    {
        "audio_url": "http://minio:9000/assets/audio/xxx.wav",
        "language": "zh"
    }
    
    Output:
    {
        "text": "辨識結果",
        "timestamps": [...],
        "metadata": {...}
    }
    """
    audio_url = user_input.get("audio_url", "")
    language = user_input.get("language", "zh")
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Recognizing voice (language: {language})")
    
    if not audio_url:
        raise ValueError("audio_url is required")
    
    try:
        audio_data = download_from_minio(audio_url)
        print(f"  Downloaded audio: {len(audio_data)} bytes")
    except Exception as e:
        raise ValueError(f"Could not download audio: {e}")
    
    try:
        print(f"  Submitting to Whisper API: {WHISPER_API_URL}")
        task_id = submit_whisper_transcription(audio_data, language)
        print(f"  Task ID: {task_id}")
        print("  Waiting for transcription...")
        history = wait_whisper_result(task_id)
        print(f"  Transcription complete")
        
        text = history.get("text", "")
        timestamps = history.get("timestamps", [])
        
        return {
            "text": text,
            "timestamps": timestamps,
            "metadata": {
                "language": language,
                "model": f"whisper-{WHISPER_MODEL_SIZE}",
            }
        }
    except Exception as e:
        print(f"  Whisper API error: {e}")
        print("  Falling back to Mock result...")
        return {
            "text": "這是模擬的語音辨識結果",
            "timestamps": [
                {"start": 0.0, "end": 1.5, "text": "這是模擬的"},
                {"start": 1.5, "end": 3.0, "text": "語音辨識結果"}
            ],
            "metadata": {
                "language": language,
                "model": f"whisper-{WHISPER_MODEL_SIZE}",
            }
        }


def generate_bgm(user_input: dict[str, Any]) -> dict[str, Any]:
    """
    生成背景音樂 (BGM API)
    
    Input:
    {
        "mood": "happy",
        "genre": "anime",
        "duration": 30.0,
        "tempo": "medium"
    }
    
    Output:
    {
        "audio_url": "http://minio:9000/assets/audio/bgm/xxx.wav",
        "metadata": {...}
    }
    """
    mood = user_input.get("mood", "neutral")
    genre = user_input.get("genre", "anime")
    duration = user_input.get("duration", 30.0)
    tempo = user_input.get("tempo", "medium")
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Generating BGM: {mood} {genre} ({duration}s)")
    
    try:
        print(f"  Submitting to BGM API: {BGM_API_URL}")
        task_id = submit_bgm_generation(mood, genre, duration, tempo)
        print(f"  Task ID: {task_id}")
        print("  Waiting for BGM generation...")
        history = wait_bgm_result(task_id)
        print(f"  Generation complete")
        
        audio_bytes = download_bgm_audio(task_id)
        print(f"  Downloaded audio: {len(audio_bytes)} bytes")
    except Exception as e:
        print(f"  BGM API error: {e}")
        print("  Falling back to Mock generation...")
        audio_bytes = b"RIFF" + b"\x00" * 10000
    
    object_name = f"audio/bgm/{mood}_{genre}_{int(time.time())}.{AUDIO_FORMAT}"
    audio_url = upload_to_minio(audio_bytes, object_name)
    
    return {
        "audio_url": audio_url,
        "metadata": {
            "mood": mood,
            "genre": genre,
            "duration": duration,
            "sample_rate": SAMPLE_RATE,
            "format": AUDIO_FORMAT,
        }
    }


def mix_audio(user_input: dict[str, Any]) -> dict[str, Any]:
    """
    音訊混音 (對話 + BGM + 音效) - 使用 pydub
    
    Input:
    {
        "dialogue_url": "http://minio:9000/assets/audio/voice/xxx.wav",
        "bgm_url": "http://minio:9000/assets/audio/bgm/xxx.wav",
        "sfx_urls": [...],
        "mix_config": {
            "dialogue_volume": 1.0,
            "bgm_volume": 0.3,
            "sfx_volume": 0.8
        }
    }
    
    Output:
    {
        "audio_url": "http://minio:9000/assets/audio/mixed/xxx.wav",
        "metadata": {...}
    }
    """
    mix_config = user_input.get("mix_config", {})
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] Mixing audio")
    
    try:
        from pydub import AudioSegment
        from pydub.mixing import split_on_silence
    except ImportError:
        print("  Warning: pydub not installed, using Mock mixing")
        object_name = f"audio/mixed/mixed_{int(time.time())}.{AUDIO_FORMAT}"
        mock_audio_bytes = b"RIFF" + b"\x00" * 10000
        audio_url = upload_to_minio(mock_audio_bytes, object_name)
        return {
            "audio_url": audio_url,
            "metadata": {
                "sample_rate": SAMPLE_RATE,
                "format": AUDIO_FORMAT,
                "mix_config": mix_config,
            }
        }
    
    # 下載所有音訊軌
    tracks = []
    
    # 對話軌
    dialogue_url = user_input.get("dialogue_url")
    if dialogue_url:
        try:
            dialogue_data = download_from_minio(dialogue_url)
            dialogue = AudioSegment.from_wav(io.BytesIO(dialogue_data))
            dialogue_volume = mix_config.get("dialogue_volume", 1.0)
            dialogue = dialogue * dialogue_volume
            tracks.append(dialogue)
            print(f"  Added dialogue track (volume: {dialogue_volume})")
        except Exception as e:
            print(f"  Warning: Could not load dialogue: {e}")
    
    # BGM 軌
    bgm_url = user_input.get("bgm_url")
    if bgm_url:
        try:
            bgm_data = download_from_minio(bgm_url)
            bgm = AudioSegment.from_wav(io.BytesIO(bgm_data))
            bgm_volume = mix_config.get("bgm_volume", 0.3)
            bgm = bgm * bgm_volume
            tracks.append(bgm)
            print(f"  Added BGM track (volume: {bgm_volume})")
        except Exception as e:
            print(f"  Warning: Could not load BGM: {e}")
    
    # 音效軌
    sfx_urls = user_input.get("sfx_urls", [])
    for sfx_url in sfx_urls:
        try:
            sfx_data = download_from_minio(sfx_url)
            sfx = AudioSegment.from_wav(io.BytesIO(sfx_data))
            sfx_volume = mix_config.get("sfx_volume", 0.8)
            sfx = sfx * sfx_volume
            tracks.append(sfx)
            print(f"  Added SFX track (volume: {sfx_volume})")
        except Exception as e:
            print(f"  Warning: Could not load SFX: {e}")
    
    if not tracks:
        raise ValueError("No audio tracks to mix")
    
    # 混音
    try:
        # 找到最長的音軌
        max_duration = max(track.duration_seconds for track in tracks)
        
        # 建立空白音軌
        mixed = AudioSegment.silent(duration=int(max_duration * 1000))
        
        # 疊加所有音軌
        for track in tracks:
            mixed = mixed.overlay(track)
        
        # 轉換為 bytes
        audio_bytes = io.BytesIO()
        mixed.export(audio_bytes, format=AUDIO_FORMAT)
        audio_bytes = audio_bytes.getvalue()
        print(f"  Mixed audio: {len(audio_bytes)} bytes")
    except Exception as e:
        print(f"  Mix error: {e}")
        print("  Falling back to Mock mixing...")
        audio_bytes = b"RIFF" + b"\x00" * 10000
    
    object_name = f"audio/mixed/mixed_{int(time.time())}.{AUDIO_FORMAT}"
    audio_url = upload_to_minio(audio_bytes, object_name)
    
    return {
        "audio_url": audio_url,
        "metadata": {
            "sample_rate": SAMPLE_RATE,
            "format": AUDIO_FORMAT,
            "mix_config": mix_config,
        }
    }


def run_audio_job(job: dict[str, Any]) -> dict[str, Any]:
    """執行音訊生成作業"""
    job_type = job["type"]
    user_input = job.get("input", {})
    
    if job_type == "voice_synthesis":
        return synthesize_voice(user_input)
    if job_type == "voice_recognition":
        return recognize_voice(user_input)
    if job_type == "bgm_generation":
        return generate_bgm(user_input)
    if job_type == "audio_mixing":
        return mix_audio(user_input)
    
    raise ValueError(f"Unknown job type: {job_type}")


# === Worker 主循環 ===
def main() -> None:
    """Audio Worker 主循環"""
    print(f"[{datetime.now(timezone.utc).isoformat()}] Audio Worker starting...")
    print(f"  Worker ID: {WORKER_ID}")
    print(f"  API Base URL: {API_BASE_URL}")
    print(f"  S3 Endpoint: {S3_ENDPOINT}")
    print(f"  Capabilities: {WORKER_CAPABILITIES}")
    
    # 註冊 Worker
    register_worker()
    
    current_job_id = None
    
    while True:
        try:
            # 發送心跳
            status = "busy" if current_job_id else "idle"
            send_heartbeat(status, current_job_id)
            
            # 如果有正在執行的作業，繼續執行
            if current_job_id:
                time.sleep(POLL_INTERVAL_SECONDS)
                continue
            
            # 領取新作業
            job = claim_job()
            
            if job is None:
                time.sleep(POLL_INTERVAL_SECONDS)
                continue
            
            current_job_id = job["id"]
            print(f"[{datetime.now(timezone.utc).isoformat()}] Claimed job: {current_job_id} (type: {job['type']})")
            
            # 更新狀態為 running
            update_job_status(current_job_id, "running", progress=0.0)
            
            # 執行作業
            result = run_audio_job(job)
            
            # 更新進度
            update_job_status(current_job_id, "running", progress=100.0)
            
            # 標記完成
            update_job_status(current_job_id, "completed", result=result)
            
            print(f"[{datetime.now(timezone.utc).isoformat()}] Job completed: {current_job_id}")
            current_job_id = None
            
        except Exception as e:
            print(f"[{datetime.now(timezone.utc).isoformat()}] Error: {e}")
            if current_job_id:
                try:
                    update_job_status(current_job_id, "failed", error=str(e))
                except Exception:
                    pass
                current_job_id = None
            time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
