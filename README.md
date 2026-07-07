# GPT-SoVITS v2Pro TTS — GPU 语音克隆引擎

Zero-shot 语音克隆，支持中文/日文/英文/粤语。配套 VTuber 桌宠项目使用。

> **关联项目**: [桌宠 + VTuber](https://github.com/jxqhinkin/open-vtube-and-confucius4)

---

## 技术栈

| 组件 | 技术 | 作用 |
|------|------|------|
| 语音合成 | GPT-SoVITS v2Pro (CUDA) | 零样本音色克隆，1~8秒生成 |
| BERT 语义 | chinese-roberta-wwm-ext-large | 中文语义理解，提升韵律 |
| 音素特征 | chinese-hubert-base | 音色编码提取 |
| ASR 识别 | OpenAI Whisper (tiny) | 参考音频自动转写 |
| 音频处理 | FFmpeg | 格式转换、降噪、裁剪 |
| Web 框架 | Flask | API + 多用户 Web UI |
| GPU 加速 | PyTorch CUDA 12.1 | 比 CPU 快 30-60 倍 |

## 环境要求

- **系统**: Windows 10/11，Linux 亦可
- **GPU**: NVIDIA ≥6GB VRAM（RTX 4050 测试通过）
- **内存**: ≥16GB（加载 BERT+GPT+SoVITS 三模型约需 4GB）
- **Python**: 3.10
- **CUDA**: 12.1 + cuDNN
- **磁盘**: ~5GB（预训练模型 2GB + 项目文件）
- **FFmpeg**: 路径 `D:\ffmpeg_extracted\ffmpeg.exe` 或系统 PATH

## 快速开始

```bash
# 1. 创建虚拟环境
python3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch torchvision torchaudio -f https://mirrors.aliyun.com/pytorch-wheels/cu121
.venv\Scripts\pip install flask openai-whisper

# 2. 下载预训练模型 → GPT_SoVITS/pretrained_models/
#    - chinese-roberta-wwm-ext-large/ (1.3GB)
#    - chinese-hubert-base/
#    - s1v3.ckpt (GPT)
#    - v2Pro/s2Gv2Pro.pth (SoVITS)

# 3. 放参考音频到 voice/
#    裁剪: python voice/trim.py your.mp3 0 5 --denoise
#    降噪: python voice/denoise.py your.wav

# 4. 启动
一键启动.bat
# → http://localhost:18765 (admin / hinkin123)
```

## 优势

| 优势 | 说明 |
|------|------|
| **速度** | GPU 推理，单句 1~8 秒，比 CPU 方案快 30-60 倍 |
| **零样本** | 3~5 秒参考音频即可克隆音色，无需训练 |
| **优先级队列** | 桌宠请求优先级最高(0)，网页用户排队(9) |
| **多语言** | 中文/日文/英文/粤语/韩文 |
| **多用户** | 各自独立 output 文件夹，互不干扰 |
| **抗杂音** | 内置降噪工具 (afftdn + highpass) |

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `GET /tts?text=...&text_lang=zh` | GET | 桌宠专用，返回 WAV（优先级 0，无登录） |
| `POST /tts {"text":"你好"}` | POST | 网页用户（优先级 9，需 cookie 登录） |
| `POST /asr {"file":"x.wav","lang":"zh"}` | POST | Whisper 自动转写 |
| `GET /voices` | GET | 列出可用音色（3-10s） |
| `GET /health` | GET | 服务状态 |

## 音色管理

预制 prompt 在 `voice/prompts.json`，选音色时自动读取；没有则自动调 ASR 识别并缓存。

## 工具

| 脚本 | 用途 |
|------|------|
| `voice/trim.py input 0 5 --denoise` | 裁剪 + 降噪 |
| `voice/denoise.py input.wav` | 单独降噪 |
| `一键启动.bat` | 启动服务 |
| `config.json` | 默认音色配置 |
