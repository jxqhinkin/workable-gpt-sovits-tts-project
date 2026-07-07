# GPT-SoVITS v2Pro 推理服务
# 修改 config.json 来调整 prompt_text、ref_wav 等参数
# 启动: python gsv_server.py
# API: POST /tts {"text": "要说的内容", "lang": "中文"}

import os, sys, time, json, datetime, threading, queue, hashlib, functools

now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
sys.path.insert(0, now_dir)
sys.path.insert(0, os.path.join(now_dir, "GPT_SoVITS"))

with open(os.path.join(now_dir, "config.json"), "r", encoding="utf-8") as f:
    CONFIG = json.load(f)
with open(os.path.join(now_dir, "users.json"), "r", encoding="utf-8") as f:
    USERS = json.load(f)

os.environ["cnhubert_base_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-hubert-base")
os.environ["bert_path"] = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")

from flask import Flask, request, jsonify, send_file, session, redirect, url_for
from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
import soundfile as sf
import numpy as np

GPT_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/s1v3.ckpt")
SOVITS_PATH = os.path.join(now_dir, "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth")

app = Flask(__name__)
app.secret_key = hashlib.sha256(now_dir.encode()).hexdigest()[:32]

def login_required(f):
    @functools.wraps(f)
    def wrap(*a, **kw):
        if "user" not in session:
            if request.path.startswith("/audio") or request.path.startswith("/queue") or request.path.startswith("/tts") or request.path.startswith("/history"):
                return jsonify({"error": "请登录", "login": True}), 401
            return redirect(url_for("login_page"))
        return f(*a, **kw)
    return wrap

def user_dir():
    u = session.get("user", "anon")
    return os.path.join(now_dir, "output", u)

def resolve_path(p):
    return p if os.path.isabs(p) else os.path.join(now_dir, p)

# ---- Request queue (priority: 0=桌面宠物最高, 9=网页普通) ----
req_queue = queue.PriorityQueue()
queue_counter = 0
queue_lock = threading.Lock()
job_results = {}

def worker():
    """Single-threaded GPU worker. Processes highest-priority TTS request first."""
    while True:
        pri, seq, job_id, params, user = req_queue.get()
        try:
            t0 = time.time()
            result = list(get_tts_wav(**params))
            dt = time.time() - t0
            if result:
                sr, audio = result[-1]
                audio = audio / np.max(np.abs(audio)) * 0.95
                ts = datetime.datetime.now().strftime("%m%d_%H%M")
                out_name = f"{ts}_output.wav"
                udir = os.path.join(now_dir, "output", user)
                out_path = os.path.join(udir, out_name)
                os.makedirs(udir, exist_ok=True)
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
@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "POST":
        data = request.json or {}
        u = data.get("user", "").strip()
        p = data.get("pass", "").strip()
        if u in USERS and USERS[u] == p:
            session["user"] = u
            return jsonify({"ok": True})
        return jsonify({"error": "用户名或密码错误"}), 403
    # GET: show login page
    if "user" in session:
        return redirect(url_for("index"))
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=400"><title>登录</title>
<style>
*{box-sizing:border-box}
body{font-family:monospace;max-width:320px;margin:60px auto;padding:20px;background:#111;color:#eee}
.ascii{color:#4a9;text-align:center;font-size:8px;line-height:1.2;margin-bottom:20px;white-space:pre;user-select:none}
input{width:100%;padding:10px;margin-bottom:10px;border-radius:6px;border:1px solid #444;background:#222;color:#eee;font-size:14px}
button{width:100%;padding:12px;border-radius:6px;border:none;background:#4a9;color:#fff;font-size:15px;font-weight:bold;cursor:pointer}
button:disabled{background:#444}
#err{color:#f44;font-size:12px;text-align:center;min-height:18px;margin-bottom:6px}
</style></head><body>
<div class="ascii">H   H  IIIII  N   N  K   K  IIIII  N   N
H   H    I    NN  N  K  K     I    NN  N
HHHHH    I    N N N  KKK      I    N N N
H   H    I    N  NN  K  K     I    N  NN
H   H  IIIII  N   N  K   K  IIIII  N   N</div>
<div id="err"></div>
<input id="u" placeholder="用户名"><input id="p" type="password" placeholder="密码">
<button onclick="login()">登录</button>
<script>
async function login(){
    let e=document.getElementById("err"),b=document.querySelector("button");
    b.disabled=true;e.textContent="";
    let r=await fetch("/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user:document.getElementById("u").value,pass:document.getElementById("p").value})});
    let d=await r.json();
    if(d.ok){location.href="/"}
    else{e.textContent=d.error||"登录失败";b.disabled=false}
}
document.getElementById("p").addEventListener("keydown",e=>{if(e.key==="Enter")login()});
</script></body></html>"""

@app.route("/")
@login_required
def index():
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>TTS</title>
<style>
*{box-sizing:border-box}
body{font-family:monospace;max-width:400px;margin:0 auto;padding:20px;background:#111;color:#eee}
.ascii{color:#4a9;text-align:center;font-size:13px;line-height:1.15;margin-bottom:4px;white-space:pre;user-select:none}
#status{color:#f44;font-size:11px;text-align:center;margin-bottom:8px;min-height:15px}
textarea{width:100%;padding:10px;margin-bottom:6px;border-radius:6px;border:1px solid #444;background:#222;color:#eee;font-size:14px;resize:vertical;min-height:70px}
.row-sm{display:flex;align-items:center;gap:6px;margin-bottom:6px}
.row-sm label{font-size:12px;color:#aaa;white-space:nowrap;min-width:36px}
.row-sm input{flex:1;padding:5px 6px;border-radius:4px;border:1px solid #444;background:#222;color:#eee;font-size:12px}
.row-sm select{flex:1;padding:5px 6px;border-radius:4px;border:1px solid #444;background:#222;color:#eee;font-size:12px}
.btn-row{display:flex;gap:6px;margin-bottom:6px}
button{padding:10px 16px;border-radius:6px;border:none;font-size:14px;font-weight:bold;cursor:pointer;flex:1}
.btn-go{background:#4a9;color:#fff}
.btn-go:disabled{background:#444;cursor:not-allowed}
.btn-dl{background:#555;color:#ccc;display:none}
.audio-box{display:none}
audio{width:100%}
#hlist{margin-top:10px;font-size:11px;max-height:120px;overflow-y:auto}
.hitem{padding:3px 5px;cursor:pointer;color:#aaa;border-bottom:1px solid #222}
.hitem:hover{color:#fff;background:#222}
.footer{text-align:center;font-size:10px;color:#555;margin-top:8px}
</style></head><body>
<div class="ascii">H   H  IIIII  N   N  K   K  IIIII  N   N
H   H    I    NN  N  K  K     I    NN  N
HHHHH    I    N N N  KKK      I    N N N
H   H    I    N  NN  K  K     I    N  NN
H   H  IIIII  N   N  K   K  IIIII  N   N</div>
<div id="status">连接中...</div>
<div style="text-align:right;font-size:11px;color:#555;margin-bottom:8px"><span id="uname"></span> | <a href="/logout" style="color:#f44;text-decoration:none">退出</a></div>
<textarea id="txt" rows="2" placeholder="输入文字..."></textarea>
<div class="row-sm">
  <label>速度：</label>
  <input id="spd" value="1.0" placeholder="1.0">
</div>
<div class="row-sm">
  <label>音色：</label>
  <select id="voice" onchange="onVoiceChange()"><option value="">默认（man）</option></select>
</div>
<div class="row-sm">
  <label>参考：</label>
  <input id="prompt" placeholder="音频说的原文" style="flex:2">
  <select id="plang" style="flex:1"><option value="">语言</option><option value="zh">中文</option><option value="en">英文</option><option value="ja">日文</option><option value="yue">粤语</option><option value="ko">韩文</option></select>
  <button onclick="asr()" style="flex:0;padding:5px 8px;font-size:11px;min-width:auto">识别</button>
</div>
<div class="btn-row">
  <button class="btn-go" id="gobtn" onclick="go()" disabled>加载中...</button>
  <button class="btn-dl" id="dbtn" onclick="dl()">下载</button>
</div>
<div class="audio-box" id="abox"><audio id="au" controls></audio></div>
<div id="hlist"></div>
<div class="footer">powered by HINKIN's Lab &amp; Think Lab</div>
<script>
let cur="",ok=false,loaded=false,tmr=null;
function chk(){
    fetch("/health").then(r=>{
        if(r.status===401){location.href="/login";return Promise.reject()}
        return r.json();
    }).then(d=>{
        let s=document.getElementById("status"),g=document.getElementById("gobtn");
        if(d.status==="ok"){
            loaded=d.model_loaded;
            if(!loaded){s.textContent="模型加载中...";g.disabled=true;g.textContent="加载中...";return}
            ok=true;s.textContent="就绪";g.disabled=false;g.textContent="生成语音";
            if(tmr){clearInterval(tmr);tmr=null}
        }
    }).catch(()=>{
        ok=false;loaded=false;
        document.getElementById("status").textContent="连接不到主人";
        document.getElementById("gobtn").disabled=true;
        document.getElementById("gobtn").textContent="已断开";
        if(!tmr)tmr=setInterval(chk,3000);
    });
}
chk();
fetch("/health").then(r=>r.json()).then(d=>{document.getElementById("uname").textContent=d.user||""});
fetch("/voices").then(r=>r.json()).then(list=>{
    let s=document.getElementById("voice");
    list.forEach(v=>{let o=document.createElement("option");o.value=v.file;o.textContent=v.name;s.appendChild(o)});
    onVoiceChange();
});
function onVoiceChange(){
    let v=document.getElementById("voice").value;
    document.getElementById("prompt").disabled=!v;
    document.getElementById("plang").disabled=!v;
}
async function go(){
    let t=(document.getElementById("txt").value||"").trim();
    if(!t||!ok){return}
    let s=parseFloat(document.getElementById("spd").value)||1;
    let v=document.getElementById("voice").value,p=document.getElementById("prompt").value,pl=document.getElementById("plang").value;
    let e=document.getElementById("status"),g=document.getElementById("gobtn");
    g.disabled=true;g.textContent="排队...";e.textContent="发送请求...";
    let body={text:t,speed:s};if(v)body.ref_wav=v;if(p)body.prompt_text=p;if(pl)body.prompt_lang=pl;
    let r=await fetch("/tts",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    if(r.status===401){location.href="/login";return}
    let d=await r.json();
    if(d.error){g.disabled=false;g.textContent="生成语音";e.textContent=d.error;return}
    if(d.queued){
        let jid=d.job_id;e.textContent="排队 "+d.queue_position;g.textContent="等待中...";
        while(true){
            await new Promise(rx=>setTimeout(rx,500));
            let p=await fetch("/queue/"+jid).then(rr=>rr.json());
            if(p.done){d=p;break}
            if(p.error){e.textContent=p.error;g.disabled=false;g.textContent="生成语音";return}
            e.textContent="排队 "+p.position;
        }
    }
    g.disabled=false;g.textContent="生成语音";
    if(d.error){e.textContent=d.error;return}
    e.textContent="完成 "+d.duration+"s";
    cur=d.file;
    document.getElementById("au").src="/audio/"+d.file+"?t="+Date.now();
    document.getElementById("abox").style.display="block";document.getElementById("dbtn").style.display="block";
    document.getElementById("au").play();
}
function dl(){if(cur){let a=document.createElement("a");a.href="/audio/"+cur;a.download=cur;a.click()}}
async function asr(){
    let v=document.getElementById("voice").value,l=document.getElementById("plang").value;
    if(!v||!l){document.getElementById("status").textContent="请选音频和语言";return}
    document.getElementById("status").textContent="识别中...";
    let r=await fetch("/asr",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({file:v,lang:l})});
    let d=await r.json();
    document.getElementById("status").textContent="就绪";
    if(d.error){document.getElementById("status").textContent=d.error;return}
    document.getElementById("prompt").value=d.text;
}
function loadHistory(){
    fetch("/history").then(r=>r.json()).then(list=>{
        let h=document.getElementById("hlist");
        h.innerHTML=list.map(x=>`<div class="hitem" onclick="playHistory('${x.file}')">${x.time} | ${(x.size/1024).toFixed(0)}KB | ${x.file}</div>`).join("");
    });
}
function playHistory(f){
    document.getElementById("au").src="/audio/"+f+"?t="+Date.now();
    document.getElementById("abox").style.display="block";
    document.getElementById("dbtn").style.display="block";
    cur=f;document.getElementById("au").play();
}
loadHistory();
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
        "model_loaded": model_loaded,
        "user": session.get("user", ""),
    })

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))

WHISPER_LANGS = {"zh": "中文", "en": "英文", "ja": "日文", "yue": "粤语", "ko": "韩文"}
_whisper_model = None

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model("tiny", device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    return _whisper_model

@app.route("/asr", methods=["POST"])
def asr_transcribe():
    data = request.json or {}
    fname = data.get("file", "")
    lang = data.get("lang", "zh")
    if not fname:
        return jsonify({"error": "no file"}), 400
    fp = os.path.join(now_dir, "voice", fname)
    if not os.path.exists(fp):
        return jsonify({"error": "file not found"}), 404
    try:
        model = get_whisper()
        result = model.transcribe(fp, language=lang, fp16=__import__("torch").cuda.is_available())
        return jsonify({"text": result["text"].strip()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _parse_dur(s):
    try:
        h,m,s_ = s.split(":")
        return float(h)*3600 + float(m)*60 + float(s_)
    except:
        return 0

@app.route("/voices")
def list_voices():
    import subprocess as sp
    vdir = os.path.join(now_dir, "voice")
    files = []
    exts = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus", ".mp4", ".webm", ".mkv"}
    for f in sorted(os.listdir(vdir)):
        if os.path.splitext(f)[1].lower() not in exts:
            continue
        fp = os.path.join(vdir, f)
        dur = 0
        try:
            r = sp.run(["D:/ffmpeg_extracted/ffmpeg.exe", "-i", fp], capture_output=True, text=True, timeout=10)
            for line in r.stderr.split("\n"):
                if "Duration" in line:
                    parts = line.strip().split(",")[0].split(" ")
                    dur = _parse_dur(parts[-1])
        except:
            pass
        if 3 <= dur <= 10:
            files.append({"name": f"{f} ({dur:.0f}s)", "file": f})
    return jsonify(files)

@app.route("/history")
@login_required
def history():
    udir = user_dir()
    files = []
    if os.path.exists(udir):
        for f in sorted(os.listdir(udir), reverse=True)[:20]:
            if f.endswith(".wav"):
                fp = os.path.join(udir, f)
                files.append({"file": f, "size": os.path.getsize(fp), "time": datetime.datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%m/%d %H:%M")})
    return jsonify(files)

@app.route("/audio/<path:name>")
@login_required
def serve_audio(name):
    fp = os.path.join(user_dir(), name)
    if not os.path.exists(fp):
        return "Not found", 404
    return send_file(fp, mimetype="audio/wav")

@app.route("/download/<path:name>")
def download_file(name):
    fp = os.path.join(now_dir, "output", name)
    if not os.path.exists(fp):
        return "Not found", 404
    return send_file(fp, mimetype="audio/wav", as_attachment=True,
                     download_name=name)

@app.route("/queue/<job_id>")
def queue_status(job_id):
    result = job_results.get(job_id)
    if result is not None:
        job_results.pop(job_id, None)
        if result.get("ok"):
            return jsonify({"done": True, **result})
        return jsonify({"done": True, "error": result.get("error", "unknown")})
    pos = 0
    for item in list(req_queue.queue):
        if item[2] != job_id:  # job_id is at index 2 in the tuple
            pos += 1
    return jsonify({"done": False, "position": pos + 1})

@app.route("/tts", methods=["POST"])
@login_required
def tts():
    data = request.json or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "请输入文字"}), 400
    text = "".join(c for c in text if ord(c) > 32 or c in " \n")
    
    user = session.get("user", "anon")
    lang = CONFIG["prompt_lang"]  # output lang same as config default
    speed = float(data.get("speed", CONFIG["speed"]))
    
    if not data.get("ref_wav") and not data.get("prompt_text"):
        pt = CONFIG["prompt_text"]
        rw = resolve_path(CONFIG["ref_wav"])
        pl = CONFIG["prompt_lang"]
        tp = CONFIG["top_p"]
        tmp = CONFIG["temperature"]
    else:
        pt = data.get("prompt_text") or CONFIG["prompt_text"]
        rw = data.get("ref_wav") or CONFIG["ref_wav"]
        if rw and not os.path.isabs(rw) and "/" not in rw.replace("\\",""):
            rw = resolve_path(os.path.join("voice", rw))
        elif not os.path.isabs(rw):
            rw = resolve_path(rw)
        pl = data.get("prompt_lang") or CONFIG["prompt_lang"]
        pl = WHISPER_LANGS.get(pl, pl)
        tp = float(data.get("top_p", 0.8))
        tmp = float(data.get("temperature", 0.8))
    
    params = {
        "ref_wav_path": rw, "prompt_text": pt, "prompt_language": pl,
        "text": text, "text_language": lang,
        "top_p": tp, "temperature": tmp, "speed": speed,
    }
    
    job_id = datetime.datetime.now().strftime("%H%M%S%f")[:11]
    job_results[job_id] = None
    global queue_counter
    with queue_lock:
        queue_counter += 1
        seq = queue_counter
    queue_size = req_queue.qsize()
    req_queue.put((9, seq, job_id, params, user))
    
    return jsonify({
        "queued": True, "job_id": job_id,
        "queue_position": queue_size + 1,
    })

@app.route("/tts", methods=["GET"])
def tts_get():
    """Desktop pet endpoint: GET request, returns raw WAV. Priority=0 (最高)."""
    text = request.args.get("text", "").strip()
    if not text:
        return "no text", 400
    
    text_lang = request.args.get("text_lang") or CONFIG["prompt_lang"]
    text_lang = WHISPER_LANGS.get(text_lang, text_lang)  # zh -> 中文
    speed = float(request.args.get("speed") or CONFIG["speed"])
    ref_audio = request.args.get("ref_audio_path") or CONFIG["ref_wav"]
    prompt_lang = request.args.get("prompt_lang") or CONFIG["prompt_lang"]
    prompt_lang = WHISPER_LANGS.get(prompt_lang, prompt_lang)  # zh -> 中文
    prompt_text = request.args.get("prompt_text") or CONFIG["prompt_text"]
    
    rw = resolve_path(ref_audio) if ref_audio else resolve_path(CONFIG["ref_wav"])
    
    params = {
        "ref_wav_path": rw, "prompt_text": prompt_text,
        "prompt_language": prompt_lang, "text": text,
        "text_language": text_lang, "speed": speed,
        "top_p": CONFIG["top_p"], "temperature": CONFIG["temperature"],
    }
    
    job_id = datetime.datetime.now().strftime("%H%M%S%f")[:11]
    job_results[job_id] = None
    global queue_counter
    with queue_lock:
        queue_counter += 1
        seq = queue_counter
    req_queue.put((0, seq, job_id, params, "pet"))
    
    # Block until done
    while job_id not in job_results or job_results[job_id] is None:
        time.sleep(0.1)
    result = job_results.pop(job_id)
    
    if result.get("ok"):
        fp = os.path.join(now_dir, "output", "pet", result["file"])
        if os.path.exists(fp):
            return send_file(fp, mimetype="audio/wav")
    return "TTS failed: " + str(result.get("error", "unknown")), 500

if __name__ == "__main__":
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    os.makedirs(os.path.join(now_dir, "output"), exist_ok=True)
    change_gpt_weights(gpt_path=GPT_PATH)
    change_sovits_weights(sovits_path=SOVITS_PATH)
    model_loaded = True
    worker_thread.start()
    app.run(host="0.0.0.0", port=18765, debug=False)
