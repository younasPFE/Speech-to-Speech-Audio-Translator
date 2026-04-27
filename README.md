# 🎤🌍 Speech-to-Speech Translator

> 🚀 Application de traduction vocale **multilingue** : transforme un audio en une voix traduite automatiquement.

---

## 📌 Description

Ce projet permet de :

🎙️ Enregistrer ou importer un audio
🧠 Reconnaître la parole (Speech-to-Text)
🌍 Traduire le texte dans une autre langue
🔊 Générer un nouvel audio dans la langue cible

👉 Le système supporte actuellement :

* 🇸🇦 Arabe (`ar`)
* 🇫🇷 Français (`fr`)
* 🇪🇸 Espagnol (`es`)

---

## 🏗️ Architecture du projet

```
speech_to_speech/
│
├── api/            # API FastAPI
├── audio/          # Enregistrement audio
├── asr/            # Speech-to-Text (Whisper)
├── mt/             # Traduction (MarianMT)
├── tts/            # Text-to-Speech (gTTS)
├── utils/          # Pipeline global
└── app.py          # Point d'entrée
```

---

## ⚙️ Technologies utilisées

* 🐍 Python 3.10+
* ⚡ FastAPI (API backend)
* 🤖 Transformers (Hugging Face)
* 🎤 Whisper (ASR)
* 🌍 MarianMT (Traduction)
* 🔊 gTTS (Text-to-Speech)

---

## 🔄 Pipeline du système

```
Audio 🎙️
   ↓
Speech-to-Text 🧠
   ↓
Détection de langue 🌐
   ↓
Traduction 🌍
   ↓
Text-to-Speech 🔊
   ↓
Audio traduit 🎧
```

---

## 🚀 Installation

### 1️⃣ Cloner le projet

```bash
git clone https://github.com/ton-username/speech-to-speech.git
cd speech-to-speech
```

---

### 2️⃣ Créer un environnement virtuel

```bash
python -m venv venv
```

Activer :

* Windows:

```bash
venv\Scripts\activate
```

* Linux/Mac:

```bash
source venv/bin/activate
```

---

### 3️⃣ Installer les dépendances

```bash
pip install -r requirements.txt
```

---

### ⚠️ Fix important (Keras)

```bash
pip install tf-keras
```

---

## ▶️ Lancer le projet

```bash
uvicorn api.app:app --reload
```

---

## 🌐 Tester l’API

Ouvrir dans le navigateur :

```
http://127.0.0.1:8000/docs
```

👉 Interface Swagger interactive

---

## 📤 Utilisation

1️⃣ Upload un fichier audio `.wav`
2️⃣ Choisir la langue cible (`ar`, `fr`, `es`)
3️⃣ Cliquer sur **Execute**

👉 Résultat :

* Texte détecté
* Texte traduit
* Audio traduit 🎧

---

## 📊 Évaluation (optionnel)

* 📉 WER : qualité de transcription
* 🌍 BLEU : qualité de traduction

---

## 🧠 Exemple

🎙️ Input :

> "Hello, how are you?"

🌍 Output (fr) :

> "Bonjour, comment ça va ?"

🔊 + Audio généré

---

## 🚧 Améliorations futures

* 🎤 Streaming temps réel
* 📱 Application mobile
* 🧠 Modèles deep learning avancés (VITS, wav2vec2)
* 🌐 Support d'autres langues

---

## 👨‍💻 Auteur

* Projet réalisé dans le cadre d’un projet académique en IA / NLP

---

## ⭐ Conclusion

Ce projet démontre l’intégration complète de :

✔ Reconnaissance vocale
✔ Traduction automatique
✔ Synthèse vocale

👉 dans une architecture modulaire et évolutive.

---

## 💡 Astuce

Si une erreur apparaît avec TensorFlow :

```bash
set TF_ENABLE_ONEDNN_OPTS=0
```

---

## ❤️ Merci d’avoir consulté ce projet !
