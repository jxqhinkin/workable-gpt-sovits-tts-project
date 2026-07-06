# GPT-SoVITS v2Pro TTS Project

> 2026-07-06 | GPU: RTX 4050 Laptop | CUDA: 12.1

---

## Quick Start

```
Double-click:  D:\gpt-sovits-project\一键启动.bat
Web UI:        http://localhost:18765
API:           POST http://localhost:18765/tts
```

---

## File Layout

```
D:\gpt-sovits-project\
  ┌─ 一键启动.bat      Double-click to start
  ├─ gsv_server.py     Flask API server
  ├─ config.json       Edit: prompt_text + ref_wav
  ├─ voice/
  │   ├─ trim.py       Audio trimmer: python trim.py <file> <start> <dur>
  │   ├─ cn-man1-full.mp3  Full original recording
  │   └─ cn-man1.wav   5s reference clip (1-6s)
  ├─ output/           Generated WAV files
  └─ GPT_SoVITS/       Models (do not touch)
```

---

## How to Use

1. Double-click 一键启动.bat
2. Wait ~20s for model to load
3. Open http://localhost:18765 in browser
4. Type text, click "生成语音"

---

## Change Voice

1. Drop your audio file into voice/
2. Trim: python voice/trim.py voice/your-file.mp3 0 5
3. Edit config.json:
   - ref_wav: "voice/your-clip.wav"
   - prompt_text: "exact words spoken in the clip"

---

## Speed Reference

| Text Length | GPU Time |
|-------------|----------|
| Short (~15 chars) | 1-3s |
| Medium (~30 chars) | 3-5s |
| Long (~60 chars) | 5-8s |

---

## GitHub

https://github.com/jxqhinkin/workable-gpt-sovits-tts-project *(private)*
