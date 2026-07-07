# 音频裁剪工具 — 自包含，无需 venv
# 在 voice/ 目录下运行:
#   python trim.py cn-man1-full.mp3 1 5          → 自动命名
#   python trim.py cn-man1-full.mp3 2 6 my.wav   → 自定义名称
#   python trim.py cn-man1-full.mp3 1 5 --denoise → 裁剪+降噪

import sys, os, subprocess, shutil

def find_ffmpeg():
    """Auto-detect ffmpeg from common locations."""
    # 1. system PATH
    path = shutil.which("ffmpeg")
    if path: return path
    # 2. common Windows paths
    for p in [
        "D:/ffmpeg_extracted/ffmpeg.exe",
        "C:/ffmpeg/bin/ffmpeg.exe",
        "C:/Program Files/ffmpeg/bin/ffmpeg.exe",
    ]:
        if os.path.exists(p): return p
    # 3. winget / chocolatey
    path = shutil.which("ffmpeg.exe")
    if path: return path
    return None

FFMPEG = find_ffmpeg()

def trim(input_path, start, duration, output_path=None, denoise_flag=False):
    # 默认输出名
    if not output_path:
        base = os.path.splitext(os.path.basename(input_path))[0]
        output_path = f"{base}-{int(start)}s-{int(duration)}s.wav"
    
    # 路径解析
    if not os.path.isabs(input_path):
        input_path = os.path.abspath(input_path)
    if not os.path.isabs(output_path):
        output_path = os.path.normpath(output_path)
    
    if not os.path.exists(input_path):
        print(f"[ERROR] 文件不存在: {input_path}")
        return
    
    start_s = float(start)
    dur_s = float(duration)
    
    if start_s < 0:
        print(f"[ERROR] 起始秒不能为负")
        return
    if dur_s <= 0:
        print(f"[ERROR] 时长必须大于0")
        return
    
    # 用 ffprobe 检查音频时长
    cmd_info = [FFMPEG.replace("ffmpeg.exe","ffprobe.exe"), "-v", "error", "-show_entries",
                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", input_path]
    try:
        import subprocess
        probe = subprocess.run(cmd_info, capture_output=True, text=True)  # type: ignore
        total = float(probe.stdout.strip())
        if start_s + dur_s > total:
            print(f"[WARN] 超过音频总长{total:.1f}s，已自动截断")
            dur_s = total - start_s
    except:
        pass
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    
    cmd = [FFMPEG, "-y", "-i", input_path, "-ss", str(start_s), "-t", str(dur_s),
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]
    
    # Add denoise flag
    if denoise_flag:
        cmd.insert(-4, "-af")
        cmd.insert(-4, "afftdn=nr=25:tn=1,highpass=f=80")
    
    cmd.append(output_path)
    
    result = subprocess.run(cmd, capture_output=True)
    
    if result.returncode == 0 and os.path.exists(output_path):
        size_kb = os.path.getsize(output_path) / 1024
        print(f"[OK] {output_path}  ({dur_s:.1f}s, 16kHz, {size_kb:.0f}KB)")
    else:
        print(f"[ERROR] 裁剪失败")
        if result.stderr:
            print(result.stderr.decode()[-200:])

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("在 voice/ 目录下运行:")
        print("  python trim.py cn-man1-full.mp3 1 5")
        print("  python trim.py cn-man1-full.mp3 2 6 my.wav")
        print("  python trim.py cn-man1-full.mp3 1 5 --denoise")
        sys.exit(1)
    
    if not FFMPEG:
        print("[ERROR] 未找到 ffmpeg，请确认已安装并加入 PATH")
        print("  下载: https://www.gyan.dev/ffmpeg/builds/")
        sys.exit(1)
    
    args = sys.argv[1:5]
    denoise_flag = "--denoise" in sys.argv
    if len(args) == 3:
        trim(args[0], args[1], args[2], denoise_flag=denoise_flag)
    else:
        trim(args[0], args[1], args[2], args[3], denoise_flag=denoise_flag)
