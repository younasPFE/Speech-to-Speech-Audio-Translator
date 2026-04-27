import os
import json
import glob
import time
import pandas as pd

from api.translator import translate_pipeline_bytes
from evaluation.wer import compute_wer
from evaluation.bleu import compute_bleu
from evaluation.mos import compute_mos

# =======================
# Config modèles à tester
# =======================
ASR_MODELS = ["small", "medium", "large"]
MT_MODELS = ["MarianMT", "NLLB"]  # placeholder, à adapter si tu as NLLB
TTS_MODELS = ["gTTS"]  # tu peux ajouter Tacotron2/VITS

# =======================
# Fichiers audio
# =======================
audio_files = glob.glob("audio/input/*.webm")

# =======================
# Stocker résultats
# =======================
results = []

# =======================
# Boucle expérimentale
# =======================
for asr_model in ASR_MODELS:
    for mt_model in MT_MODELS:
        for tts_model in TTS_MODELS:
            for audio_path in audio_files:
                start_time = time.time()
                
                with open(audio_path, "rb") as f:
                    audio_bytes = f.read()
                
                # ---------- Lancer pipeline ----------
                try:
                    output = translate_pipeline_bytes(
                        audio_bytes,
                        source_lang="ar",   # ou lire depuis meta audio
                        target_lang="es",
                        asr_model_name=asr_model,   # si ton pipeline supporte
                        mt_model_name=mt_model,
                        tts_model_name=tts_model
                    )
                except Exception as e:
                    print(f"Erreur sur {audio_path} : {e}")
                    continue
                
                # ---------- Calcul métriques ----------
                log_path = output["log_path"]
                with open(log_path, "r", encoding="utf-8") as f:
                    log_data = json.load(f)
                
                # Charger référence depuis refs.json
                with open("evaluation/refs.json", "r", encoding="utf-8") as f:
                    refs = json.load(f)
                
                ref = refs.get(log_data["input_audio"], None)
                if not ref:
                    print(f"Aucune référence pour {log_data['input_audio']}")
                    continue
                
                wer = compute_wer(ref["asr_text"], log_data["asr_text"])
                bleu = compute_bleu(ref["mt_text"], log_data["mt_text"])
                mos = compute_mos(log_data["output_audio"])
                
                duration = time.time() - start_time
                
                # ---------- Sauvegarder résultat ----------
                results.append({
                    "audio": audio_path,
                    "asr_model": asr_model,
                    "mt_model": mt_model,
                    "tts_model": tts_model,
                    "wer": wer,
                    "bleu": bleu,
                    "mos": mos,
                    "duration_sec": duration
                })

# =======================
# Sauvegarder tous résultats
# =======================
df = pd.DataFrame(results)
os.makedirs("experiments/results", exist_ok=True)
df.to_csv("experiments/results/metrics.csv", index=False)
print("✅ Expérimentation terminée, résultats sauvegardés !")
