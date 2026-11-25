import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from transcriber import (
    AudioDecodeError,
    FolderWatcherService,
    Segment,
    TranscriptResult,
    is_audio_file,
)


class TestFolderWatcherService(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.test_dir) / "input"
        self.output_dir = Path(self.test_dir) / "output"
        self.error_dir = Path(self.test_dir) / "error"
        self.input_dir.mkdir(parents=True)
        self.output_dir.mkdir(parents=True)
        self.error_dir.mkdir(parents=True)

        self.mock_transcriber = MagicMock()
        mock_result = TranscriptResult(
            text="Hello world from Whisper",
            segments=[Segment(0.0, 1.5, "Hello world from Whisper")],
            language="en",
            model="turbo",
            audio_seconds=1.5,
            elapsed_seconds=0.2,
        )
        self.mock_transcriber.transcribe.return_value = mock_result

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_is_audio_file(self):
        self.assertTrue(is_audio_file(Path("speech.m4a")))
        self.assertTrue(is_audio_file(Path("speech.mp3")))
        self.assertTrue(is_audio_file(Path("speech.WAV")))
        self.assertTrue(is_audio_file(Path("speech.flac")))
        self.assertTrue(is_audio_file(Path("speech.opus")))

        # Ignored files
        self.assertFalse(is_audio_file(Path(".gitkeep")))
        self.assertFalse(is_audio_file(Path(".hidden.m4a")))
        self.assertFalse(is_audio_file(Path("audio.tmp")))
        self.assertFalse(is_audio_file(Path("audio.part")))
        self.assertFalse(is_audio_file(Path("audio.crdownload")))
        self.assertFalse(is_audio_file(Path("transcript.json")))
        self.assertFalse(is_audio_file(Path("notes.txt")))

    def test_file_stability_check(self):
        service = FolderWatcherService(
            transcriber=self.mock_transcriber,
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            error_dir=self.error_dir,
            stability_delay=0.1,
        )

        test_file = self.input_dir / "sample.mp3"
        # Zero-byte file is not stable/ready
        test_file.touch()
        self.assertFalse(service._check_file_stability(test_file))

        # Non-empty file
        test_file.write_bytes(b"dummy audio data")
        # First time seen: snapshots size, returns False
        self.assertFalse(service._check_file_stability(test_file))

        # After stability_delay without size change, returns True
        time.sleep(0.15)
        self.assertTrue(service._check_file_stability(test_file))

    def test_successful_transcription_and_cleanup(self):
        service = FolderWatcherService(
            transcriber=self.mock_transcriber,
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            error_dir=self.error_dir,
            output_format="both",
            stability_delay=0.0,
        )

        audio_file = self.input_dir / "recording.m4a"
        audio_file.write_bytes(b"fake audio stream")

        # First scan snapshots file
        service._scan_and_dispatch()
        # Second scan dispatches
        service._scan_and_dispatch()

        # Wait for worker thread to complete
        with service._threads_lock:
            threads = list(service._threads)
        for t in threads:
            t.join(timeout=5.0)

        # 1. Output files created
        out_json = self.output_dir / "recording.json"
        out_txt = self.output_dir / "recording.txt"
        self.assertTrue(out_json.exists(), "JSON output must exist")
        self.assertTrue(out_txt.exists(), "TXT output must exist")

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["text"], "Hello world from Whisper")

        # 2. Input file removed
        self.assertFalse(audio_file.exists(), "Input audio file must be deleted after success")

    def test_failed_audio_moved_to_error_dir(self):
        self.mock_transcriber.transcribe.side_effect = AudioDecodeError("corrupt header")

        service = FolderWatcherService(
            transcriber=self.mock_transcriber,
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            error_dir=self.error_dir,
            stability_delay=0.0,
        )

        corrupt_file = self.input_dir / "bad_file.wav"
        corrupt_file.write_bytes(b"corrupt header")

        service._scan_and_dispatch()
        service._scan_and_dispatch()

        with service._threads_lock:
            threads = list(service._threads)
        for t in threads:
            t.join(timeout=5.0)

        # Input file removed from input folder
        self.assertFalse(corrupt_file.exists())

        # Quarantined into error folder
        error_file = self.error_dir / "bad_file.wav"
        self.assertTrue(error_file.exists(), "Corrupt file must be moved to error directory")

        err_log = self.error_dir / "bad_file.wav.error.txt"
        self.assertTrue(err_log.exists(), "Error log must be generated")
        self.assertIn("corrupt header", err_log.read_text(encoding="utf-8"))

    def test_concurrency_limit(self):
        in_flight = []
        in_flight_lock = threading.Lock()
        max_concurrent = 0

        def slow_transcribe(*args, **kwargs):
            nonlocal max_concurrent
            with in_flight_lock:
                in_flight.append(1)
                if len(in_flight) > max_concurrent:
                    max_concurrent = len(in_flight)
            time.sleep(0.2)
            with in_flight_lock:
                in_flight.pop()
            return TranscriptResult(
                text="done", segments=[], language="en", model="turbo", audio_seconds=1.0, elapsed_seconds=0.1
            )

        self.mock_transcriber.transcribe.side_effect = slow_transcribe

        service = FolderWatcherService(
            transcriber=self.mock_transcriber,
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            error_dir=self.error_dir,
            max_workers=2,
            stability_delay=0.0,
        )

        for i in range(4):
            (self.input_dir / f"track_{i}.mp3").write_bytes(b"audio")

        # Snapshot files
        service._scan_and_dispatch()
        # Dispatch up to max_workers (2)
        service._scan_and_dispatch()

        with service._active_lock:
            self.assertEqual(len(service._active_files), 2)

        # Wait for all threads
        with service._threads_lock:
            threads = list(service._threads)
        for t in threads:
            t.join(timeout=5.0)

        self.assertLessEqual(max_concurrent, 2)


if __name__ == "__main__":
    unittest.main()
