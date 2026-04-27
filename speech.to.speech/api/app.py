from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
import io
import base64
import glob
import json

from .translator import translate_pipeline_bytes
from evaluation.wer import compute_wer
from evaluation.bleu import compute_bleu
from evaluation.mos import compute_mos

app = FastAPI(title="Speech-to-Speech Translation API")

# ===== HTML + CSS =====
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Speech to Speech</title>
<style>
body {
  margin: 0;
  padding: 0;
  min-height: 100vh;
  background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
  display: flex;
  justify-content: center;
  align-items: center;
  font-family: Arial, Helvetica, sans-serif;
  color: #fff;
}
h2 { text-align: center; margin-bottom: 20px; }
h3 { margin-top: 30px; text-align: center; }
label { display: block; margin-top: 12px; margin-bottom: 6px; font-weight: bold; }
input, select { width: 100%; padding: 10px; border-radius: 6px; border: none; outline: none; font-size: 14px; }
button { margin-top: 15px; padding: 12px; width: 48%; border: none; border-radius: 6px; font-size: 15px; font-weight: bold; cursor: pointer; transition: background 0.2s, transform 0.2s; }
button:hover { transform: scale(1.03); }
button:first-of-type { background: #1abc9c; color: #fff; }
button:last-of-type { background: #e74c3c; color: #fff; }
#status { margin-top: 15px; text-align: center; font-weight: bold; }
audio { width: 100%; margin-top: 10px; }
body > * { background: rgba(255,255,255,0.12); padding: 25px; border-radius: 10px; width: 360px; box-shadow: 0 15px 30px rgba(0,0,0,0.4); }
</style>
</head>
<body>
<div class="container">
  <h2>🎙️ Speech to Speech</h2>
  <label>🌍 Langue source</label>
  <select id="src">
    <option value="ar"> Arabe</option>
    <option value="ja">Japonais</option>
    <option value="en"> English</option>
    <option value="es"> Español</option>
  </select>
  <label>🎯 Langue cible</label>
  <select id="tgt">
    <option value="es"> Español</option>
    <option value="ja">Japonais</option>
    <option value="en"> English</option>
    <option value="ar"> Arabe</option>
  </select>
  <button class="start" onclick="startRecording()">▶️ Start</button>
  <button class="stop" onclick="stopRecording()">⏹️ Stop</button>
  <p id="status"></p>
  <h3>🔊 Audio traduit</h3>
  <audio id="player" controls></audio>

  <h3>📊 Évaluation</h3>
  <button onclick="computeMetrics()">Calculer les métriques</button>
  <div id="metrics"></div>
</div>

<script>
let recorder;
let chunks = [];
async function startRecording() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  recorder = new MediaRecorder(stream);
  chunks = [];
  recorder.ondataavailable = e => chunks.push(e.data);
  recorder.start();
  document.getElementById("status").innerText = "🎙️ Enregistrement...";
}
async function stopRecording() {
  recorder.stop();
  recorder.onstop = async () => {
    const blob = new Blob(chunks, { type: "audio/webm" });
    const form = new FormData();
    form.append("audio", blob);
    form.append("source_lang", document.getElementById("src").value);
    form.append("target_lang", document.getElementById("tgt").value);

    document.getElementById("status").innerText = "⏳ Traduction...";

    const res = await fetch("/translate", { method: "POST", body: form });
    const data = await res.json();

    const url = "data:audio/wav;base64," + data.audio_base64;
    const player = document.getElementById("player");
    player.src = url;
    player.play();

    document.getElementById("status").innerText = "✅ Terminé";
    console.log("Texte source:", data.text_src);
    console.log("Texte traduit:", data.text_tgt);
    console.log("Temps modules:", data.times);
    console.log("Log JSON:", data.log_path);
  };
}

async function computeMetrics() {
    document.getElementById("metrics").innerText = "⏳ Calcul en cours...";
    const res = await fetch("/evaluate");
    const data = await res.json();

    if(data.error){
        document.getElementById("metrics").innerText = data.error;
        return;
    }

    let html = `
        <p>WER: ${data.wer}</p>
        <p>BLEU: ${data.bleu}</p>
        <p>MOS: ${data.mos}</p>
    `;
    document.getElementById("metrics").innerHTML = html;
}
</script>
</body>
</html>
"""

# ===== ROUTES =====
@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE


@app.post("/translate")
async def translate(
    audio: UploadFile = File(...),
    source_lang: str = Form(...),
    target_lang: str = Form(...)
):
    audio_bytes = await audio.read()
    result = translate_pipeline_bytes(audio_bytes, source_lang, target_lang)

    return JSONResponse({
        "audio_base64": base64.b64encode(result["audio"]).decode("utf-8"),
        "text_src": result["text_src"],
        "text_tgt": result["text_tgt"],
        "times": result["times"],
        "log_path": result["log_path"]
    })


@app.get("/evaluate")
async def evaluate():
    import glob, json
    from evaluation.wer import compute_wer
    from evaluation.bleu import compute_bleu
    from evaluation.mos import compute_mos

    # Charger les références
    with open("evaluation/refs.json", "r", encoding="utf-8") as f:
        refs = json.load(f)

    # Récupérer le dernier log
    log_files = glob.glob("evaluation/logs/*.json")
    if not log_files:
        return {"error": "Aucun log trouvé"}

    last_log = max(log_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))
    with open(last_log, "r", encoding="utf-8") as f:
        log_data = json.load(f)

    audio_path = log_data["input_audio"]
    if audio_path not in refs:
        return {"error": "Référence non trouvée pour ce log"}

    ref_asr = refs[audio_path]["asr_text"]
    ref_mt  = refs[audio_path]["mt_text"]

    return {
        "wer": compute_wer(ref_asr, log_data["asr_text"]),
        "bleu": compute_bleu(ref_mt, log_data["mt_text"]),
        "mos": compute_mos(log_data["output_audio"]),
        "audio": audio_path
    }