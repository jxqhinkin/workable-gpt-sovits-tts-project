# GPT-SoVITS v2Pro TTS Project

Zero-shot voice cloning with GPU acceleration.

## Quick Start

```bash
# 1. Create venv
python3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch torchvision torchaudio -f https://mirrors.aliyun.com/pytorch-wheels/cu121

# 2. Download pretrained models (manual, ~2GB total)
#    Place in: GPT_SoVITS/pretrained_models/
#    Required:
#      chinese-hubert-base/         (from ModelScope)
#      chinese-roberta-wwm-ext-large/  (from HF mirror)
#      s1v3.ckpt                   (GPT model)
#      v2Pro/s2Gv2Pro.pth          (SoVITS decoder)
#      sv/pretrained_eres2netv2w24s4ep4.ckpt  (speaker verifier)

# 3. Add your voice
#    Put audio in voice/ folder
#    Trim: python voice/trim.py voice/your-file.mp3 0 5
#    Edit config.json with your prompt_text

# 4. Start
一键启动.bat
```

## Web UI

`http://localhost:18765` — type text, click generate.

## Files

| File | Purpose |
|------|---------|
| `config.json` | prompt_text, ref_wav, speed |
| `voice/` | Reference audio + trim tool |
| `output/` | Generated WAV files |
| `一键启动.bat` | One-click launcher |

## Speed

| Model | GPU Time | VRAM |
|-------|----------|------|
| v2Pro | 1-8s | ~400MB |
| Confucius4 | 134s | ~400MB |

## Notes

- `prompt_text` MUST exactly match what's spoken in `ref_wav`
- 3-5 second clips work best for zero-shot
- 16kHz, mono WAV required for reference audio
