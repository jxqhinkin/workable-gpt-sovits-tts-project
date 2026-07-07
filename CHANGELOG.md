# Changelog — GPT-SoVITS TTS 语音克隆引擎

## v2.3 (2026-07-07)
- 新增 `GET /tts` 端点：桌宠专用，返回 WAV 二进制，无登录
- 新增优先级队列(PriorityQueue)：桌宠=0(最高)，网页=9(排队)
- 新增 `voice/denoise.py`：FFmpeg 降噪工具 (afftdn+highpass)
- 新增 `voice/prompts.json`：音频↔原文预制映射
- 更新 `voice/trim.py`：新增 `--denoise` 参数
- 更新 `gsv_server.py`：ASR 语言映射(zh→中文)，静默日志
- 更新 `README.md`：完整技术栈+环境+API文档

## v2.2 (2026-07)
- 从 Open-VTuber 项目独立出来，定位为独立 TTS 服务

## v2.1 (2026-07)
- 首次发布：Flask Web UI + 多用户登录 + Whisper ASR + 音色库
