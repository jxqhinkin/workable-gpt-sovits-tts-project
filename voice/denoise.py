# 音频降噪工具 — 去除背景杂音
# 在 voice/ 目录下运行:
#   python denoise.py input.wav            → 输出 input_clean.wav
#   python denoise.py input.wav out.wav    → 自定义输出名

import sys, os, subprocess, shutil

def find_ffmpeg():
    for p in [
        shutil.which("ffmpeg"),
        "D:/ffmpeg_extracted/ffmpeg.exe",
        "C:/ffmpeg/bin/ffmpeg.exe",
    ]:
        if p and os.path.exists(p): return p
    return None

FFMPEG = find_ffmpeg()

def denoise(input_path, output_path=None):
    if not output_path:
        base = os.path.splitext(os.path.basename(input_path))[0]
        output_path = f"{base}_clean.wav"
    
    if not os.path.exists(input_path):
        print(f"[ERROR] 文件不存在: {input_path}")
        return False
    
    # ffmpeg denoise: afftdn removes static background noise
    # First pass: noise profile → Second pass: apply filter
    cmd = [
        FFMPEG, "-y", "-i", input_path,
        "-af", "afftdn=nr=30:tn=1,highpass=f=80,lowpass=f=12000",
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        output_path
    ]
    
    result = subprocess.run(cmd, capture_output=True)
    
    if result.returncode == 0 and os.path.exists(output_path):
        size_kb = os.path.getsize(output_path) / 1024
        print(f"[OK] {output_path}  ({size_kb:.0f}KB)")
        return True
    else:
        print(f"[ERROR] 降噪失败")
        if result.stderr:
            err = result.stderr.decode(errors="replace")[-300:]
            print(err)
        return False

if __name__ == "__main__":
    if not FFMPEG:
        print("[ERROR] 未找到 ffmpeg"); sys.exit(1)
    if len(sys.argv) < 2:
        print("用法: python denoise.py input.wav [output.wav]")
        sys.exit(1)
    
    denoise(*sys.argv[1:3])
