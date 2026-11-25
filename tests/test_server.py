import io
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from transcriber import Segment, TranscriptResult


class TestWhisperServer(unittest.TestCase):
    def setUp(self):
        # Import app after mocking transcriber to avoid downloading models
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
            self.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    @patch("server.get_transcriber")
    def test_transcribe_json(self, mock_get):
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

        audio_content = b"fake audio bytes"
        response = self.client.post(
            "/transcribe",
            files={"file": ("test.mp3", io.BytesIO(audio_content), "audio/mpeg")},
            data={"format": "json", "model": "auto"},
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "Hello world")
        self.assertEqual(data["language"], "en")
        self.assertEqual(len(data["segments"]), 1)
        self.assertEqual(data["segments"][0]["text"], "Hello world")

    @patch("server.get_transcriber")
    def test_transcribe_txt(self, mock_get):
        mock_t = MagicMock()
        mock_result = TranscriptResult(
            text="Plain text result",
            segments=[Segment(0.0, 1.0, "Plain text result")],
            language="cs",
            model="czechspeech",
            audio_seconds=1.0,
            elapsed_seconds=0.1,
        )
        mock_t.transcribe.return_value = mock_result
        mock_get.return_value = mock_t

        audio_content = b"fake audio bytes"
        response = self.client.post(
            "/transcribe",
            files={"file": ("test.wav", io.BytesIO(audio_content), "audio/wav")},
            data={"format": "txt"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "Plain text result")
        self.assertIn("text/plain", response.headers["content-type"])


if __name__ == "__main__":
    unittest.main()
