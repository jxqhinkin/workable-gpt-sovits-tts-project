# GPT-SoVITS v2Pro 推理服务
# 修改 config.json 来调整 prompt_text、ref_wav 等参数
# 启动: python gsv_server.py
# API: POST /tts {"text": "要说的内容", "lang": "中文"}

import os, sys, time, json, datetime, threading, queue

now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
sys.path.insert(0, now_dir)
sys.path.insert(0, os.path.join(now_dir, "GPT_SoVITS"))

with open(os.path.join(now_dir, "config.json"), "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

os.environ["cnhubert_base_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-hubert-base")
os.environ["bert_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")

from flask import Flask, request, jsonify, send_file
from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
import soundfile as sf
import numpy as np

GPT_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/s1v3.ckpt")
SOVITS_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth")

app = Flask(__name__)

def resolve_path(p):
    return p if os.path.isabs(p) else os.path.join(now_dir, p)

# ---- Request queue ----
req_queue = queue.Queue()
queue_lock = threading.Lock()
job_results = {}

def worker():
    """Single-threaded GPU worker. Processes one TTS request at a time."""
    while True:
        job_id, params = req_queue.get()
        try:
            t0 = time.time()
            result = list(get_tts_wav(**params))
            dt = time.time() - t0
            if result:
                sr, audio = result[-1]
                audio = audio / np.max(np.abs(audio)) * 0.95
                ts = datetime.datetime.now().strftime("%m%d_%H%M")
                out_name = f"{ts}_output.wav"
                out_path = os.path.join(now_dir, "output", out_name)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                sf.write(out_path, audio, sr)
                job_results[job_id] = {
                    "ok": True,
                    "duration": round(len(audio) / sr, 1),
                    "gen_time_s": round(dt, 1),
                    "file": out_name,
                }
            else:
                job_results[job_id] = {"ok": False, "error": "no output"}
        except Exception as e:
            job_results[job_id] = {"ok": False, "error": str(e)}
        finally:
            req_queue.task_done()

worker_thread = threading.Thread(target=worker, daemon=True)
model_loaded = False

# ---- Web UI ----
@app.route("/")
def index():
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GPT-SoVITS TTS</title>
<style>
*{box-sizing:border-box}
body{font-family:sans-serif;max-width:620px;margin:30px auto;padding:20px;background:#111;color:#eee}
h2{margin:0 0 4px}
.sub{color:#888;font-size:12px;margin-bottom:16px}
textarea,input{width:100%;padding:10px;margin:8px 0;border-radius:6px;border:1px solid #444;background:#222;color:#eee;font-size:14px}
textarea{resize:vertical}
.row{display:flex;gap:8px}
.row>*{flex:1}
button{padding:12px 20px;border-radius:6px;border:none;font-size:15px;font-weight:bold;cursor:pointer}
.btn-go{background:#4a9;color:#fff}
.btn-go:hover{background:#5ba}
.btn-dl{background:#666;color:#fff;font-size:13px;padding:8px 16px;display:none}
#status{margin:10px 0;font-size:13px;color:#aaa;min-height:20px}
.audio-box{display:none;margin-top:12px}
audio{width:100%}
.info{color:#888;font-size:12px;margin-top:4px}
.q{color:#fa0;font-size:13px}
a{color:#4af}
</style></head><body>
<h2>GPT-SoVITS v2Pro TTS</h2>
<div class="sub">参考语音: <span id="pt"></span> &nbsp;|&nbsp; <a id="ip" href=""></a></div>
<textarea id="txt" rows="3" placeholder="输入要合成的文本..."></textarea>
<div class="row">
  <input id="spd" value="1.0" placeholder="语速 (0.5-2.0)">
  <input id="lang" value="中文" placeholder="语言">
</div>
<button class="btn-go" onclick="go()">生成语音</button>
<div id="status"></div>
<div id="qstatus" class="q"></div>
<div class="audio-box" id="abox">
  <audio id="au" controls></audio>
  <div class="info"><span id="info"></span></div>
  <button class="btn-dl" id="dbtn" onclick="downloadAudio()">下载 WAV</button>
</div>
<script>
let curFile="";
fetch("/health").then(r=>r.json()).then(d=>{
    document.getElementById("pt").textContent=d.prompt_text||"";
    document.getElementById("ip").textContent="WIFI: "+d.lan_ip;
    document.getElementById("ip").href="http://"+d.lan_ip+":18765";
});
async function go(){
    let t=document.getElementById("txt").value,s=document.getElementById("txt").value;
    if(!t) return;
    let st=document.getElementById("status"), qs=document.getElementById("qstatus");
    st.textContent="已加入队列...";
    let body={text: t, speed: parseFloat(document.getElementById("spd").value)||1.0,
        lang: document.getElementById("lang").value||"中文"};
    let r=await fetch("/tts",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    let d=await r.json();
    if(d.queued){
        let jid=d.job_id;
        qs.textContent="排队位置: "+d.queue_position;
        // Poll until done
        while(true){
            await new Promise(rx=>setTimeout(rx,800));
            let p=await fetch("/queue/"+jid).then(r=>r.json());
            if(p.position>0){qs.textContent="排队位置: "+p.position;continue}
            if(p.done){d=p;st.textContent="";qs.textContent="";break}
        }
    }
    if(d.error){st.textContent="错误: "+d.error;return}
    st.textContent=d.duration+"s | 总耗时 "+d.gen_time_s+"s";
    curFile=d.file;
    document.getElementById("info").textContent=d.file;
    let a=document.getElementById("au");
    a.src="/audio/"+d.file+"?t="+Date.now();
    document.getElementById("abox").style.display="block";
    document.getElementById("dbtn").style.display="inline-block";
    a.play();
}
function downloadAudio(){
    if(curFile){
        let a=document.createElement("a");
        a.href="/audio/"+curFile;a.download=curFile;a.click();
    }
}
</script></body></html>"""

# ---- API Routes ----
@app.route("/health")
def health():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
    except:
        lan_ip = "127.0.0.1"
    finally:
        s.close()
    return jsonify({
        "status": "ok",
        "ref_wav": resolve_path(CONFIG["ref_wav"]),
        "prompt_text": CONFIG["prompt_text"],
        "lan_ip": lan_ip,
        "model_loaded": model_loaded,
    })

@app.route("/audio/<path:name>")
def serve_audio(name):
    fp = os.path.join(now_dir, "output", name)
    if not os.path.exists(fp):
        return "Not found", 404
    return send_file(fp, mimetype="audio/wav", as_attachment=False,
                     download_name=name)

@app.route("/download/<path:name>")
def download_file(name):
    fp = os.path.join(now_dir, "output", name)
    if not os.path.exists(fp):
        return "Not found", 404
    return send_file(fp, mimetype="audio/wav", as_attachment=True,
                     download_name=name)

@app.route("/queue/<job_id>")
def queue_status(job_id):
    if job_id in job_results:
        return jsonify({"done": True, **job_results.pop(job_id)})
    pos = sum(1 for j in list(req_queue.queue) if j[0] != job_id)
    return jsonify({"done": False, "position": pos + 1})

@app.route("/tts", methods=["POST"])
def tts():
    data = request.json or {}
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "no text"}), 400
    
    lang = data.get("lang", CONFIG["prompt_lang"])
    speed = float(data.get("speed", CONFIG["speed"]))
    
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
        tp = float(data.get("top_p", 0.8))
        tmp = float(data.get("temperature", 0.8))
    
    params = {
        "ref_wav_path": rw, "prompt_text": pt, "prompt_language": pl,
        "text": text, "text_language": lang,
        "top_p": tp, "temperature": tmp, "speed": speed,
    }
    
    job_id = datetime.datetime.now().strftime("%H%M%S%f")[:11]
    job_results[job_id] = None
    queue_size = req_queue.qsize()
    req_queue.put((job_id, params))
    
    if queue_size > 0:
        return jsonify({
            "queued": True, "job_id": job_id,
            "queue_position": queue_size + 1,
        })
    
    # Wait for result
    while job_id not in job_results or job_results[job_id] is None:
        time.sleep(0.1)
    result = job_results.pop(job_id)
    if result["ok"]:
        return jsonify(result)
    return jsonify({"error": result["error"]}), 500

if __name__ == "__main__":
    os.makedirs(os.path.join(now_dir, "output"), exist_ok=True)
    print(f"ref_wav: {resolve_path(CONFIG['ref_wav'])}")
    print(f"prompt_text: {CONFIG['prompt_text']}", flush=True)
    change_gpt_weights(gpt_path=GPT_PATH)
    change_sovits_weights(sovits_path=SOVITS_PATH)
    model_loaded = True
    worker_thread.start()
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        lan = s.getsockname()[0]
    except:
        lan = "127.0.0.1"
    finally:
        s.close()
    print(f"Ready! http://localhost:18765")
    print(f"  LAN: http://{lan}:18765")
    print("Edit config.json to change voice/text")
    app.run(host="0.0.0.0", port=18765, debug=False, threaded=False)
