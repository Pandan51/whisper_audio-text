# transcriber-service

Audio file in, transcript out. `transcriber.py` in Docker, two models:
`turbo` (any language) and `czechspeech` (Czech, converted once).

Can run as a **continuous folder-watching service** (spawns threads for each new audio file, writes transcript to output, removes input file) or as a **one-off CLI command**.

## Layout

```
transcriber-service/
  transcriber.py        the code (CLI + folder-watching service)
  requirements.txt      pinned runtime dependencies
  Dockerfile            runtime image
  convert/Dockerfile    one-off image that converts CzechSpeech
  docker-compose.yml    both services + folders mounted into them
  models/               filled on the server (turbo cache, czechspeech-ct2)
  data/input/           drop new audio here for the service
  data/output/          results appear here (.json / .txt)
  data/error/           corrupt / failed files are moved here
```

## Running as a Background Service

1. **Start the service**:
   ```bash
   docker compose up -d transcriber
   ```
2. **Drop audio files into `data/input/`**:
   - The service watches the folder and checks when files have finished writing.
   - A dedicated worker thread is spawned for each audio file.
   - When finished, results are written to `data/output/<filename>.json` (or `.txt`), and the processed audio is removed from `data/input/`.
   - Any unreadable or corrupted audio file is safely moved to `data/error/` with an accompanying `.error.txt` error log.
3. **Monitor logs**:
   ```bash
   docker compose logs -f transcriber
   ```
4. **Stop the service**:
   ```bash
   docker compose stop transcriber
   ```

## Setup & Ad-Hoc CLI Usage

```bash
cd ~/transcriber-service

# 1. Run containers as your own user (skip with rootless Docker)
echo "HOST_UID=$(id -u)" > .env
echo "HOST_GID=$(id -g)" >> .env

# 2. Build both images
docker compose build
docker compose --profile setup build convert

# 3. Convert CzechSpeech once (result: models/czechspeech-ct2/)
docker compose run --rm convert

# 4. One-off CLI transcription
docker compose run --rm transcriber /data/input/input.m4a --out /data/output/input.json
```

## Options & Configuration

Configurable via CLI arguments or environment variables in `.env`:

| Option | Env Var | Default | Description |
|---|---|---|---|
| `--watch` | - | `true` in compose | Runs continuous folder-watching mode |
| `--input-dir` | `WATCH_DIR` | `/data/input` | Directory to watch for incoming audio |
| `--output-dir` | `OUTPUT_DIR` | `/data/output` | Directory where transcripts are saved |
| `--error-dir` | `ERROR_DIR` | `/data/error` | Directory where failed audio files are moved |
| `--format` | `WHISPER_OUTPUT_FORMAT` | `json` | Output format: `json`, `txt`, or `both` |
| `--max-workers` | `WHISPER_MAX_WORKERS` | `2` | Max concurrent worker threads (0 = unbounded) |
| `--poll-interval` | `WATCH_POLL_INTERVAL` | `2.0` | Interval between folder scans in seconds |
| `--model` | `WHISPER_MODEL` | `auto` | `auto`, `turbo`, or `czechspeech` |
| `--language` | `WHISPER_LANGUAGE` | `None` (auto) | Language code (e.g., `cs`, `en`) |
| `--threads` | `WHISPER_CPU_THREADS` | `0` (auto) | CPU threads per Whisper worker |
