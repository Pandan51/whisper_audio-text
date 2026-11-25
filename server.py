"""
server.py - FastAPI HTTP server for Whisper speech-to-text service.
Provides REST endpoints:
  POST /transcribe - Upload audio file and receive transcript (JSON or plain text)
  GET  /health     - Health check
"""

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from transcriber import (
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


def get_transcriber() -> Transcriber:
    global transcriber_instance
    if transcriber_instance is None:
        log.info("Initializing Transcriber from environment...")
        transcriber_instance = Transcriber.from_env()
    return transcriber_instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting Whisper HTTP server...")
    try:
        get_transcriber()
    except Exception as exc:
        log.warning("Pre-loading transcriber failed (models will load lazily): %s", exc)
    yield
    log.info("Shutting down Whisper HTTP server...")


app = FastAPI(
    title="Whisper Transcription Service",
    description="HTTP API for transcribing audio files to text using Whisper.",
    version="1.0.0",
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


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(..., description="The audio file to transcribe"),
    model: str = Form("auto", description="Model: auto, turbo, or czechspeech"),
    language: Optional[str] = Form(None, description="Language code e.g. cs, en"),
    format: str = Form("json", description="Output format: json or txt"),
):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    suffix = Path(file.filename).suffix or ".mp3"
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_path = Path(temp_file.name)

    try:
        # Stream file to disk
        with temp_file as dst:
            shutil.copyfileobj(file.file, dst)

        t = get_transcriber()
        log.info("Processing transcription for %s (size: %d bytes, model=%s, language=%s)",
                 file.filename, temp_path.stat().st_size, model, language)

        result = t.transcribe(
            temp_path,
            model=model,
            language=language,
        )

        if format.lower() == "txt":
            return PlainTextResponse(
                content=result.text,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{temp_path.stem}.txt"'},
            )

        return JSONResponse(
            content={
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
        )

    except (AudioDecodeError, ValueError) as exc:
        log.warning("Audio decoding error on %s: %s", file.filename, exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except ModelNotAvailableError as exc:
        log.error("Model unavailable: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except TranscriptionError as exc:
        log.error("Transcription error on %s: %s", file.filename, exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except Exception as exc:
        log.exception("Unexpected error processing %s: %s", file.filename, exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
