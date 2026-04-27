import os
import time
import tempfile
import librosa
import soundfile as sf

# =======================
# Dossiers
# =======================
RAW_DIR = "data/raw"
CLEAN_DIR = "data/clean"
STATS_DIR = "data/stats"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(STATS_DIR, exist_ok=True)

# =======================
# Fonction sauvegarde audio brut
# =======================
def save_raw_audio(audio_bytes: bytes) -> str:
    filename = f"{int(time.time())}_raw.wav"
    path = os.path.join(RAW_DIR, filename)
    with open(path, "wb") as f:
        f.write(audio_bytes)
    print(f"[INFO] Audio brut sauvegardé: {path}")
    return path

# =======================
# Nettoyage audio
# =======================
def clean_audio_file(input_path: str, sr_target: int = 16000) -> str:
    y, sr = librosa.load(input_path, sr=sr_target, mono=True)

    filename = os.path.basename(input_path).replace("_raw", "_clean")
    out_path = os.path.join(CLEAN_DIR, filename)
    sf.write(out_path, y, sr_target)

    # Stats simples
    duration = librosa.get_duration(y=y, sr=sr_target)
    stats_path = os.path.join(STATS_DIR, filename.replace(".wav", ".txt"))
    with open(stats_path, "w") as f:
        f.write(f"Original SR: {sr}\n")
        f.write(f"Duration (s): {duration:.2f}\n")
        f.write(f"Samples: {len(y)}\n")

    print(f"[INFO] Audio nettoyé sauvegardé: {out_path}")
    print(f"[INFO] Stats générées: {stats_path}")
    return out_path

# =======================
# Nettoyage directement depuis bytes
# =======================
def clean_audio_bytes(audio_bytes: bytes) -> bytes:
    # Sauvegarde temporaire pour traitement
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        cleaned_path = clean_audio_file(tmp.name)

    # Retourne les bytes nettoyés
    with open(cleaned_path, "rb") as f:
        clean_bytes = f.read()

    # Print pour vérifier
    print(f"[INFO] Nettoyage audio terminé, taille: {len(clean_bytes)} bytes")
    return clean_bytes


# =======================
# TEST
# =======================
if __name__ == "__main__":
    # Exemple test
    test_path = "data/raw/example.wav"
    if os.path.exists(test_path):
        with open(test_path, "rb") as f:
            raw_bytes = f.read()
        clean_audio_bytes(raw_bytes)
    else:
        print("[INFO] Placez un fichier example.wav dans data/raw/ pour tester.")
