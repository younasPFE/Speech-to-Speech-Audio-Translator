import os
import time
import json
import tempfile
import subprocess
from typing import Dict, Any

import whisper
from transformers import MarianMTModel, MarianTokenizer
from gtts import gTTS

# =====================
# ASR (Speech → Text)
# =====================
asr_model = whisper.load_model("small")

# =====================
# MT MODELS (Deep Learning)
# =====================
MT_MODELS = {
    "ar-es": "Helsinki-NLP/opus-mt-ar-es",
    "es-ar": "Helsinki-NLP/opus-mt-es-ar",
}

# Cache pour éviter rechargement
MT_CACHE: Dict[str, Dict] = {}

def load_mt_model(pair: str):
    if pair not in MT_CACHE:
        model_name = MT_MODELS[pair]
        MT_CACHE[pair] = {
            "tokenizer": MarianTokenizer.from_pretrained(model_name),
            "model": MarianMTModel.from_pretrained(model_name)
        }
    return MT_CACHE[pair]["tokenizer"], MT_CACHE[pair]["model"]

# =====================
# MINI "TRAINING" JAPONAIS (DICT CONTRÔLÉ)
# =====================
JA_DICT = {
    "ja-ar": {"こんにちは": "مرحبا", "ありがとう": "شكرا", "さようなら": "وداعا"},
    "ja-es": {"こんにちは": "hola", "ありがとう": "gracias", "さようなら": "adiós"},
    "ar-ja": {"مرحبا": "こんにちは", "شكرا": "ありがとう", "وداعا": "さようなら"},
    "es-ja": {"hola": "こんにちは", "gracias": "ありがとう", "adiós": "さようなら"}
}

# =====================
# CREATE FOLDERS
# =====================
os.makedirs("audio/input", exist_ok=True)
os.makedirs("audio/asr", exist_ok=True)
os.makedirs("audio/mt", exist_ok=True)
os.makedirs("audio/output", exist_ok=True)
os.makedirs("evaluation/logs", exist_ok=True)
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/clean", exist_ok=True)
os.makedirs("data/stats", exist_ok=True)

# =====================
# AUDIO CLEANING (preprocessing)
# =====================
import wave
import contextlib
import shutil

def clean_audio(input_path: str, timestamp: int) -> tuple[str, str]:
    clean_path = f"data/clean/clean_{timestamp}.wav"
    shutil.copy(input_path, clean_path)

    with contextlib.closing(wave.open(clean_path, 'r')) as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)

    stats = {
        "clean_file": clean_path,
        "duration_sec": duration,
        "frames": frames,
        "framerate": rate
    }

    stats_path = f"data/stats/stats_{timestamp}.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print(f"✅ Nettoyage effectué : {clean_path}, durée : {duration:.2f}s")
    return clean_path, stats_path

# =====================
# AJOUTER AUDIO + TEXTE DANS CSV RAW
# =====================
import csv

def add_to_csv(language: str, wav_path: str, text: str):
    raw_dir = f"data/raw/{language}"
    os.makedirs(raw_dir, exist_ok=True)
    csv_path = os.path.join(raw_dir, "train.csv")
    header_needed = not os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if header_needed:
            writer.writerow(["path", "text"])
        writer.writerow([wav_path, text])
    print(f"✅ Ligne ajoutée au CSV {csv_path}")

# =====================
# AUDIO UTILS
# =====================
def convert_bytes_to_wav(audio_bytes: bytes) -> str:
    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
    input_tmp.write(audio_bytes)
    input_tmp.close()

    wav_path = tempfile.mktemp(suffix=".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_tmp.name, "-ar", "16000", "-ac", "1", wav_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    return wav_path

# =====================
# PIPELINE SPEECH → SPEECH
# =====================
def translate_pipeline_bytes(
    audio_bytes: bytes,
    source_lang: str,
    target_lang: str
) -> Dict[str, Any]:
    times = {}
    timestamp = int(time.time())

    # ---------- Enregistrer audio input ----------
    input_path = f"audio/input/input_{timestamp}.webm"
    with open(input_path, "wb") as f:
        f.write(audio_bytes)

    # ---------- Convertir en WAV ----------
    wav_path = convert_bytes_to_wav(audio_bytes)

    # ---------- Nettoyage ----------
    wav_clean_path, stats_path = clean_audio(wav_path, timestamp)

    # ---------- ASR ----------
    t0 = time.time()
    result = asr_model.transcribe(wav_clean_path, language=source_lang)
    times["asr"] = time.time() - t0
    text_src = result["text"].strip()

    # Ajouter dans CSV RAW
    add_to_csv(source_lang, wav_clean_path, text_src)

    pair = f"{source_lang}-{target_lang}"

    # ---------- MT ----------
    t0 = time.time()
    if pair in JA_DICT:
        text_tgt = JA_DICT[pair].get(text_src, f"[mot non supporté: {text_src}]")
    else:
        if pair not in MT_MODELS:
            raise ValueError(f"Paire de langues non supportée : {pair}")
        tokenizer, model = load_mt_model(pair)
        inputs = tokenizer(text_src, return_tensors="pt", padding=True)
        outputs = model.generate(**inputs)
        text_tgt = tokenizer.decode(outputs[0], skip_special_tokens=True)
    times["mt"] = time.time() - t0

    # Sauvegarder texte MT
    mt_txt_path = f"audio/mt/mt_{timestamp}.txt"
    with open(mt_txt_path, "w", encoding="utf-8") as f:
        f.write(text_tgt)

    # ---------- TTS ----------
    t0 = time.time()
    mp3_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts = gTTS(text=text_tgt, lang=target_lang)
    tts.save(mp3_tmp.name)

    wav_out_path = f"audio/output/output_{timestamp}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", mp3_tmp.name, wav_out_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    with open(wav_out_path, "rb") as f:
        audio_out = f.read()
    times["tts"] = time.time() - t0

    # ---------- Logger JSON ----------
    log_data = {
        "input_audio": input_path,
        "clean_audio": wav_clean_path,
        "stats_json": stats_path,
        "asr_text": text_src,
        "mt_text": text_tgt,
        "output_audio": wav_out_path,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "times": times
    }
    log_path = f"evaluation/logs/log_{timestamp}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False)

    # ---------- AJOUT AUTOMATIQUE DANS refs.json ----------
    refs_path = "evaluation/refs.json"
    if os.path.exists(refs_path):
        with open(refs_path, "r", encoding="utf-8") as f:
            refs = json.load(f)
    else:
        refs = {}

    refs[input_path] = {
        "asr_text": text_src,
        "mt_text": text_tgt
    }

    with open(refs_path, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=4, ensure_ascii=False)

    print(f"✅ Références mises à jour dans {refs_path}")

    return {
        "audio": audio_out,
        "text_src": text_src,
        "text_tgt": text_tgt,
        "times": times,
        "log_path": log_path
    }
