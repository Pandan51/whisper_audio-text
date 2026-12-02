"""
server.py - FastAPI HTTP server for Whisper speech-to-text service.
Provides REST endpoints:
  POST /transcribe - Queue an audio file for async transcription and POST the JSON result file back
  GET  /health     - Health check
"""

import asyncio
import json
import logging
import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from transcriber import (
    MODELS,
    AudioDecodeError,
    ModelNotAvailableError,
    Transcriber,
    TranscriptionError,
)

log = logging.getLogger("whisper.server")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

transcriber_instance: Optional[Transcriber] = None
active_tasks: set[asyncio.Task] = set()
_worker_semaphore: Optional[asyncio.Semaphore] = None


def get_transcriber() -> Transcriber:
    global transcriber_instance
    if transcriber_instance is None:
        log.info("Initializing Transcriber from environment...")
        transcriber_instance = Transcriber.from_env()
    return transcriber_instance


def _get_worker_semaphore() -> Optional[asyncio.Semaphore]:
    global _worker_semaphore
    max_workers = int(os.environ.get("WHISPER_MAX_WORKERS", "2"))
    if max_workers <= 0:
        return None
    if _worker_semaphore is None:
        _worker_semaphore = asyncio.Semaphore(max_workers)
    return _worker_semaphore


def _validate_callback_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="callback_url must be a valid http or https URL.",
        )
    return url


def _save_upload_to_temp(upload: UploadFile, suffix: str) -> Path:
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_path = Path(temp_file.name)
    try:
        with temp_file as dst:
            shutil.copyfileobj(upload.file, dst)
        return temp_path
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _build_success_payload(job_id: str, result) -> dict:
    return {
        "job_id": job_id,
        "status": "completed",
        "text": result.text,
        "language": result.language,
        "model": result.model,
        "audio_seconds": round(result.audio_seconds, 2),
        "elapsed_seconds": round(result.elapsed_seconds, 2),
        "segments": [
            {
                "start": round(s.start, 2),
                "end": round(s.end, 2),
                "text": s.text,
            }
            for s in result.segments
        ],
    }


def _build_failure_payload(job_id: str, exc: Exception) -> dict:
    return {
        "job_id": job_id,
        "status": "failed",
        "error": str(exc),
    }


async def _post_callback(callback_url: str, job_id: str, payload: dict) -> None:
    timeout = float(os.environ.get("CALLBACK_TIMEOUT_SECONDS", "30.0"))
    max_attempts = max(1, int(os.environ.get("CALLBACK_MAX_ATTEMPTS", "3")))
    base_delay = float(os.environ.get("CALLBACK_RETRY_DELAY", "1.0"))

    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    result_filename = f"{job_id}.json"
    form_data = {"job_id": job_id, "status": payload["status"]}

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.post(
                    callback_url,
                    files={"file": (result_filename, json_bytes, "application/json")},
                    data=form_data,
                )
                if response.status_code < 500:
                    if response.is_success:
                        log.info(
                            "Callback succeeded for job %s -> %s (%d)",
                            job_id,
                            callback_url,
                            response.status_code,
                        )
                    else:
                        log.error(
                            "Callback rejected for job %s -> %s (%d): %s",
                            job_id,
                            callback_url,
                            response.status_code,
                            response.text,
                        )
                    return

                log.warning(
                    "Callback attempt %d/%d for job %s got %d",
                    attempt,
                    max_attempts,
                    job_id,
                    response.status_code,
                )
            except httpx.RequestError as exc:
                log.warning(
                    "Callback attempt %d/%d for job %s failed: %s",
                    attempt,
                    max_attempts,
                    job_id,
                    exc,
                )

            if attempt < max_attempts:
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))

    log.error("All %d callback attempts failed for job %s -> %s", max_attempts, job_id, callback_url)


async def _run_transcription_job(
    temp_path: Path,
    original_filename: str,
    job_id: str,
    model: str,
    language: Optional[str],
    callback_url: Optional[str],
) -> None:
    semaphore = _get_worker_semaphore()
    guard = semaphore if semaphore is not None else nullcontext()

    payload: dict
    try:
        async with guard:
            t = get_transcriber()
            size_bytes = temp_path.stat().st_size if temp_path.exists() else 0
            log.info(
                "Starting async transcription job %s for %s (size: %d bytes, model=%s, language=%s)",
                job_id,
                original_filename,
                size_bytes,
                model,
                language,
            )
            result = await asyncio.to_thread(
                t.transcribe,
                temp_path,
                model=model,
                language=language,
            )
            payload = _build_success_payload(job_id, result)
            log.info(
                "Completed transcription job %s (%s, %.2fs audio in %.2fs)",
                job_id,
                result.language,
                result.audio_seconds,
                result.elapsed_seconds,
            )
    except (AudioDecodeError, ValueError) as exc:
        log.warning("Audio decoding/validation error on job %s (%s): %s", job_id, original_filename, exc)
        payload = _build_failure_payload(job_id, exc)
    except ModelNotAvailableError as exc:
        log.error("Model unavailable on job %s: %s", job_id, exc)
        payload = _build_failure_payload(job_id, exc)
    except TranscriptionError as exc:
        log.error("Transcription error on job %s (%s): %s", job_id, original_filename, exc)
        payload = _build_failure_payload(job_id, exc)
    except Exception as exc:
        log.exception("Unexpected error processing job %s (%s): %s", job_id, original_filename, exc)
        payload = _build_failure_payload(job_id, exc)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass

    if callback_url:
        await _post_callback(callback_url, job_id, payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _worker_semaphore
    _worker_semaphore = None
    log.info("Starting Whisper HTTP server...")
    try:
        get_transcriber()
    except Exception as exc:
        log.warning("Pre-loading transcriber failed (models will load lazily): %s", exc)
    yield
    if active_tasks:
        log.info("Waiting for %d active transcription task(s) to finish...", len(active_tasks))
        await asyncio.gather(*list(active_tasks), return_exceptions=True)
    log.info("Shutting down Whisper HTTP server...")


app = FastAPI(
    title="Whisper Transcription Service",
    description="HTTP API for transcribing audio files to text using Whisper.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health():
    return {"status": "healthy"}


@app.post("/transcribe", status_code=status.HTTP_202_ACCEPTED)
async def transcribe(
    file: UploadFile = File(..., description="The audio file to transcribe"),
    model: str = Form("auto", description="Model: auto, turbo, or czechspeech"),
    language: Optional[str] = Form(None, description="Language code e.g. cs, en"),
    format: str = Form("json", description="Output format (retained for compatibility; callback uses JSON)"),
    callback_url: Optional[str] = Form(None, description="URL to POST the JSON result file to when finished"),
    job_id: Optional[str] = Form(None, description="Optional caller-supplied job identifier"),
):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    if model != "auto" and model not in MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown model '{model}'. Use auto, {', '.join(MODELS)}.",
        )

    resolved_callback = callback_url or os.environ.get("WHISPER_DEFAULT_CALLBACK_URL") or None
    if resolved_callback is not None:
        resolved_callback = _validate_callback_url(resolved_callback)

    resolved_job_id = job_id.strip() if job_id and job_id.strip() else str(uuid.uuid4())
    suffix = Path(file.filename).suffix or ".mp3"
    temp_path = _save_upload_to_temp(file, suffix)

    task = asyncio.create_task(
        _run_transcription_job(
            temp_path=temp_path,
            original_filename=file.filename,
            job_id=resolved_job_id,
            model=model,
            language=language,
            callback_url=resolved_callback,
        )
    )
    active_tasks.add(task)
    task.add_done_callback(active_tasks.discard)

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "job_id": resolved_job_id,
            "status": "accepted",
            "filename": file.filename,
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
