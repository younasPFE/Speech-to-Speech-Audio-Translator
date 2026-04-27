# evaluation/end_to_end.py
import json, glob
from evaluation.wer import compute_wer
from evaluation.bleu import compute_bleu
from evaluation.mos import compute_mos

def evaluate_last_log():
    # Récupérer le dernier log
    log_files = glob.glob("evaluation/logs/*.json")
    if not log_files:
        return {"error": "Aucun log trouvé"}

    last_log = max(log_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))

    # Charger le log
    with open(last_log, "r", encoding="utf-8") as f:
        log_data = json.load(f)

    # Charger les références
    with open("evaluation/refs.json", "r", encoding="utf-8") as f:
        refs = json.load(f)

    # Utiliser le chemin complet de l'audio comme clé
    audio_path = log_data["input_audio"]
    if audio_path not in refs:
        return {"error": f"Aucune référence trouvée pour {audio_path}"}

    asr_ref = refs[audio_path]["asr_text"]
    mt_ref = refs[audio_path]["mt_text"]

    # Calcul métriques
    wer_score = compute_wer(asr_ref, log_data["asr_text"])
    bleu_score = compute_bleu(mt_ref, log_data["mt_text"])
    mos_score = compute_mos(log_data["output_audio"])

    return {"wer": wer_score, "bleu": bleu_score, "mos": mos_score}


# Exemple d'utilisation directe
if __name__ == "__main__":
    metrics = evaluate_last_log()
    print("Résultats d'évaluation :", metrics)
