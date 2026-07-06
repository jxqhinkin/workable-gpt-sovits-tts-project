# GPT-SoVITS v2Pro 推理服务
# 修改 config.json 来调整 prompt_text、ref_wav 等参数
# 启动: python gsv_server.py
# API: POST /tts {"text": "要说的内容", "lang": "中文"}

import os, sys, time, json, datetime
from flask import Flask, request, jsonify, send_file

now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
sys.path.insert(0, now_dir)
sys.path.insert(0, os.path.join(now_dir, "GPT_SoVITS"))

with open(os.path.join(now_dir, "config.json"), "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

os.environ["cnhubert_base_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-hubert-base")
os.environ["bert_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")

from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
import soundfile as sf
import numpy as np

GPT_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/s1v3.ckpt")
SOVITS_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth")

app = Flask(__name__)

def resolve_path(p):
    return p if os.path.isabs(p) else os.path.join(now_dir, p)

@app.route("/audio/<path:name>")
def serve_audio(name):
    return send_file(os.path.join(now_dir, "output", name))

@app.route("/")
def index():
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GPT-SoVITS TTS</title>
<style>
body{font-family:sans-serif;max-width:600px;margin:40px auto;padding:20px;background:#111;color:#eee}
input,textarea,button{width:100%;padding:10px;margin:8px 0;border-radius:6px;border:1px solid #444;background:#222;color:#eee;font-size:14px}
button{background:#4a9;color:#fff;cursor:pointer;font-weight:bold}
button:hover{background:#5ba}
audio{width:100%;margin-top:10px}
#status{margin-top:10px;font-size:13px;color:#aaa}
</style></head><body>
<h2>GPT-SoVITS v2Pro TTS</h2>
<p style="color:#aaa">参考: <span id="pt"></span></p>
<textarea id="txt" rows="3" placeholder="输入要合成的文本...">大家好欢迎收听今天的播客节目</textarea>
<button onclick="go()">生成语音</button>
<div id="status"></div>
<audio id="au" controls style="display:none"></audio>
<script>
fetch("/health").then(r=>r.json()).then(d=>{
    document.getElementById("pt").textContent=d.prompt_text||"";
    if(d.status!=="ok") document.getElementById("status").textContent="服务未就绪";
});
async function go(){
    let t=document.getElementById("txt").value;
    if(!t) return;
    let s=document.getElementById("status");
    s.textContent="生成中...";
    let r=await fetch("/tts",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({text:t})});
    let d=await r.json();
    if(d.error){s.textContent="错误: "+d.error;return}
    s.textContent=d.duration+"s | GPU "+d.gen_time_s+"s | "+d.file;
    let a=document.getElementById("au");
    a.src="/audio/"+d.file+"?t="+Date.now();
    a.style.display="block";a.play();
}
</script></body></html>"""

@app.route("/tts", methods=["POST"])
def tts():
    data = request.json or {}
    text = data.get("text", "")
    lang = data.get("lang", CONFIG["prompt_lang"])
    speed = data.get("speed", CONFIG["speed"])
    
    if data.get("use_config", True):
        pt = CONFIG["prompt_text"]
        rw = resolve_path(CONFIG["ref_wav"])
        pl = CONFIG["prompt_lang"]
        tp = CONFIG["top_p"]
        tmp = CONFIG["temperature"]
    else:
        pt = data.get("prompt_text", CONFIG["prompt_text"])
        rw = data.get("ref_wav") or resolve_path(CONFIG["ref_wav"])
        pl = data.get("prompt_lang", CONFIG["prompt_lang"])
        tp = data.get("top_p", 0.8)
        tmp = data.get("temperature", 0.8)
    
    try:
        t0 = time.time()
        result = list(get_tts_wav(
            ref_wav_path=rw,
            prompt_text=pt,
            prompt_language=pl,
            text=text,
            text_language=lang,
            top_p=tp,
            temperature=tmp,
            speed=speed,
        ))
        dt = time.time() - t0
        
        if not result:
            return jsonify({"error": "no output"}), 500
        
        sr, audio = result[-1]
        audio = audio / np.max(np.abs(audio)) * 0.95
        
        ts = datetime.datetime.now().strftime("%m%d_%H%M")
        out_name = f"{ts}_output.wav"
        out_path = os.path.join(now_dir, "output", out_name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        sf.write(out_path, audio, sr)
        
        return jsonify({
            "duration": round(len(audio) / sr, 1),
            "gen_time_s": round(dt, 1),
            "file": out_name,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print(f"ref_wav: {resolve_path(CONFIG['ref_wav'])}")
    print(f"prompt_text: {CONFIG['prompt_text']}", flush=True)
    change_gpt_weights(gpt_path=GPT_PATH)
    change_sovits_weights(sovits_path=SOVITS_PATH)
    print("Ready! http://localhost:18765", flush=True)
    print("Edit config.json to change voice/text")
    app.run(host="0.0.0.0", port=18765, debug=False)
