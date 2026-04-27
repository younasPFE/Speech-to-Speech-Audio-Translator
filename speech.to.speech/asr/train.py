import os
import csv
import whisper
from datetime import datetime

# Charger modèle ASR pré-entraîné
model = whisper.load_model("small")

# Dossiers
clean_dir = "data/clean"
asr_dir = "audio/asr"
raw_dir = "data/raw"

os.makedirs(asr_dir, exist_ok=True)
os.makedirs(raw_dir, exist_ok=True)

# Fichier CSV par langue source
csv_files = {}  # dict: langue -> csv file object

# Parcourir tous les fichiers audio nettoyés
for file in os.listdir(clean_dir):
    if file.endswith(".wav"):
        path = os.path.join(clean_dir, file)
        
        # Transcrire avec Whisper
        result = model.transcribe(path)
        text = result["text"].strip()
        print(f"{file} -> {text}")

        # Sauvegarder transcription dans audio/asr/
        txt_path = os.path.join(asr_dir, file.replace(".wav", ".txt"))
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        # Déterminer la langue source selon le nom de fichier (ex: clean_ja_1769.wav)
        # Ici on suppose que le nom du fichier contient la langue: clean_<lang>_timestamp.wav
        try:
            lang = file.split("_")[1]
        except IndexError:
            lang = "unknown"

        # Créer CSV pour la langue si pas encore existant
        if lang not in csv_files:
            csv_path = os.path.join(raw_dir, f"{lang}_dataset.csv")
            csv_file = open(csv_path, "w", newline='', encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow(["audio_file", "transcription", "timestamp"])
            csv_files[lang] = (csv_file, writer)

        # Écrire ligne dans CSV
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        csv_files[lang][1].writerow([path, text, timestamp])

# Fermer tous les fichiers CSV
for csv_file, _ in csv_files.values():
    csv_file.close()

print("✅ ASR training dataset généré et CSV mis à jour dans data/raw/")
