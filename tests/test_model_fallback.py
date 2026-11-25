import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from transcriber import MODELS, ModelNotAvailableError, Segment, Transcriber, TranscriptResult


class TestModelAvailabilityAndFallback(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.model_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_is_available_returns_false_for_empty_dir_or_gitkeep_only(self):
        (self.model_dir / ".gitkeep").touch()
        with patch.dict(MODELS["czechspeech"].__dict__, {"source": str(self.model_dir)}):
            t = Transcriber()
            self.assertFalse(t.is_available("czechspeech"))

    def test_is_available_returns_true_when_model_bin_exists(self):
        (self.model_dir / "model.bin").write_bytes(b"dummy model")
        with patch.dict(MODELS["czechspeech"].__dict__, {"source": str(self.model_dir)}):
            t = Transcriber()
            self.assertTrue(t.is_available("czechspeech"))

    @patch("transcriber.decode_audio")
    @patch.object(Transcriber, "detect_language")
    @patch.object(Transcriber, "_load")
    def test_transcribe_falls_back_to_turbo_when_czechspeech_missing(
        self, mock_load, mock_detect, mock_decode
    ):
        mock_decode.return_value = [0.0] * 16000
        mock_detect.return_value = ("cs", 0.99)

        mock_whisper_turbo = MagicMock()
        mock_whisper_turbo.transcribe.return_value = (
            [MagicMock(start=0.0, end=1.0, text="Ahoj světe")],
            MagicMock(language="cs"),
        )
        mock_load.return_value = mock_whisper_turbo

        # With czechspeech not having model.bin
        (self.model_dir / ".gitkeep").touch()
        with patch.dict(MODELS["czechspeech"].__dict__, {"source": str(self.model_dir)}):
            t = Transcriber()
            fake_audio = self.model_dir / "test.wav"
            fake_audio.touch()

            result = t.transcribe(fake_audio, model="auto", language="cs")

            # Must use turbo because czechspeech is not available
            self.assertEqual(result.model, "turbo")
            mock_load.assert_called_with("turbo")


if __name__ == "__main__":
    unittest.main()
