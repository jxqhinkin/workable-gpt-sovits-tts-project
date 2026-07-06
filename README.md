# GPT-SoVITS v2Pro TTS Project

Zero-shot voice cloning with GPU acceleration. Web UI + multi-user login + ASR.

## Quick Start

```bash
# 1. Create venv + install
python3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch torchvision torchaudio -f https://mirrors.aliyun.com/pytorch-wheels/cu121
.venv\Scripts\pip install flask openai-whisper

# 2. Download pretrained models (manual, ~2GB total)
#    Place in: GPT_SoVITS/pretrained_models/
#    Required: chinese-hubert-base/ chinese-roberta-wwm-ext-large/
#              s1v3.ckpt v2Pro/s2Gv2Pro.pth sv/*.ckpt

# 3. Add your voice → voice/ folder
#    Trim: python voice/trim.py voice/your-file.mp3 0 5
#    Edit config.json: ref_wav + prompt_text

# 4. Edit users.json (default: admin/hinkin123)
# 5. Start
一键启动.bat
```

## Web UI

`http://localhost:18765` → login → type text → generate → download.

## Features

- GPU-accelerated voice cloning (1-8s)
- Multi-user login with private output folders
- Whisper ASR to auto-transcribe reference audio
- Voice library with auto-duration filter (3-10s only)
- Request queue for concurrent access
- Instant LAN access (same WiFi)

## Files

| File | Purpose |
|------|---------|
| `config.json` | Default voice + prompt_text |
| `users.json` | User accounts & passwords |
| `voice/` | Reference audio + trim.py |
| `output/{user}/` | Per-user generated files |
| `gsv_server.py` | Flask API + Web UI |
| `一键启动.bat` | One-click launcher |

## API

`POST /tts` `{"text":"你好"}` (cookie auth required)

## Notes

- `prompt_text` MUST match spoken words in `ref_wav`
- 3-5s clips best for zero-shot
- 16kHz mono WAV recommended
- Edit `users.json` to add/remove users
