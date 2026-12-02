import io
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from transcriber import Segment, TranscriptResult, TranscriptionError


class TestWhisperServer(unittest.TestCase):
    def setUp(self):
        with patch("server.get_transcriber") as mock_get:
            self.mock_transcriber = MagicMock()
            mock_result = TranscriptResult(
                text="Ahoj světe",
                segments=[Segment(0.0, 1.2, "Ahoj světe")],
                language="cs",
                model="turbo",
                audio_seconds=1.2,
                elapsed_seconds=0.15,
            )
            self.mock_transcriber.transcribe.return_value = mock_result
            mock_get.return_value = self.mock_transcriber

            from server import app
            self.app = app

    def test_health_endpoint(self):
        with patch("server.get_transcriber", return_value=self.mock_transcriber):
            with TestClient(self.app) as client:
                response = client.get("/health")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"status": "healthy"})

    @patch("server.httpx.AsyncClient")
    @patch("server.get_transcriber")
    def test_transcribe_returns_202_and_posts_json_callback(self, mock_get, mock_async_client_cls):
        mock_t = MagicMock()
        mock_result = TranscriptResult(
            text="Hello world",
            segments=[Segment(0.0, 1.0, "Hello world")],
            language="en",
            model="turbo",
            audio_seconds=1.0,
            elapsed_seconds=0.1,
        )
        mock_t.transcribe.return_value = mock_result
        mock_get.return_value = mock_t

        captured = {}

        async def fake_post(url, files=None, data=None):
            captured["url"] = url
            captured["data"] = data
            filename, file_bytes, content_type = files["file"]
            captured["filename"] = filename
            captured["content_type"] = content_type
            captured["payload"] = json.loads(file_bytes.decode("utf-8"))
            resp = MagicMock()
            resp.status_code = 200
            resp.is_success = True
            return resp

        mock_client = AsyncMock()
        mock_client.post.side_effect = fake_post
        mock_async_client_cls.return_value.__aenter__.return_value = mock_client

        audio_content = b"fake audio bytes"
        with TestClient(self.app) as client:
            response = client.post(
                "/transcribe",
                files={"file": ("test.mp3", io.BytesIO(audio_content), "audio/mpeg")},
                data={
                    "format": "json",
                    "model": "auto",
                    "callback_url": "http://lectora-api:8080/recordings/42/transcription-callback",
                    "job_id": "42",
                },
            )

            self.assertEqual(response.status_code, 202)
            body = response.json()
            self.assertEqual(body["job_id"], "42")
            self.assertEqual(body["status"], "accepted")
            self.assertEqual(body["filename"], "test.mp3")

        # Exiting TestClient context waits for lifespan shutdown & background tasks
        self.assertEqual(captured["url"], "http://lectora-api:8080/recordings/42/transcription-callback")
        self.assertEqual(captured["filename"], "42.json")
        self.assertEqual(captured["content_type"], "application/json")
        self.assertEqual(captured["data"], {"job_id": "42", "status": "completed"})
        self.assertEqual(captured["payload"]["status"], "completed")
        self.assertEqual(captured["payload"]["text"], "Hello world")
        self.assertEqual(captured["payload"]["language"], "en")
        self.assertEqual(len(captured["payload"]["segments"]), 1)
        self.assertEqual(captured["payload"]["segments"][0]["text"], "Hello world")

        # Verify temp audio file was deleted after transcription
        transcribed_path = mock_t.transcribe.call_args[0][0]
        self.assertFalse(transcribed_path.exists())

    @patch("server.httpx.AsyncClient")
    @patch("server.get_transcriber")
    def test_transcribe_failure_posts_failed_callback(self, mock_get, mock_async_client_cls):
        mock_t = MagicMock()
        mock_t.transcribe.side_effect = TranscriptionError("Corrupt audio stream")
        mock_get.return_value = mock_t

        captured = {}

        async def fake_post(url, files=None, data=None):
            captured["url"] = url
            captured["data"] = data
            _, file_bytes, _ = files["file"]
            captured["payload"] = json.loads(file_bytes.decode("utf-8"))
            resp = MagicMock()
            resp.status_code = 200
            resp.is_success = True
            return resp

        mock_client = AsyncMock()
        mock_client.post.side_effect = fake_post
        mock_async_client_cls.return_value.__aenter__.return_value = mock_client

        with TestClient(self.app) as client:
            response = client.post(
                "/transcribe",
                files={"file": ("broken.wav", io.BytesIO(b"bad"), "audio/wav")},
                data={
                    "callback_url": "http://lectora-api:8080/recordings/99/transcription-callback",
                    "job_id": "99",
                },
            )
            self.assertEqual(response.status_code, 202)

        self.assertEqual(captured["data"], {"job_id": "99", "status": "failed"})
        self.assertEqual(captured["payload"]["status"], "failed")
        self.assertIn("Corrupt audio stream", captured["payload"]["error"])

        transcribed_path = mock_t.transcribe.call_args[0][0]
        self.assertFalse(transcribed_path.exists())

    def test_transcribe_rejects_invalid_model_and_callback_url(self):
        with patch("server.get_transcriber", return_value=self.mock_transcriber):
            with TestClient(self.app) as client:
                bad_model = client.post(
                    "/transcribe",
                    files={"file": ("test.mp3", io.BytesIO(b"abc"), "audio/mpeg")},
                    data={"model": "nonexistent"},
                )
                self.assertEqual(bad_model.status_code, 400)

                bad_url = client.post(
                    "/transcribe",
                    files={"file": ("test.mp3", io.BytesIO(b"abc"), "audio/mpeg")},
                    data={"callback_url": "ftp://invalid-scheme/cb"},
                )
                self.assertEqual(bad_url.status_code, 400)


if __name__ == "__main__":
    unittest.main()
