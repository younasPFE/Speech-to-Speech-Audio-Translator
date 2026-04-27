let mediaRecorder;
let audioChunks = [];

const recordBtn = document.getElementById("recordBtn");
const stopBtn = document.getElementById("stopBtn");
const originalAudio = document.getElementById("originalAudio");
const translatedAudio = document.getElementById("translatedAudio");

recordBtn.onclick = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];
    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
    mediaRecorder.start();
};

stopBtn.onclick = async () => {
    mediaRecorder.stop();
    mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
        originalAudio.src = URL.createObjectURL(audioBlob);

        // Préparer FormData
        const formData = new FormData();
        formData.append("file", audioBlob, "input.wav");
        formData.append("source_lang", document.getElementById("sourceLang").value);
        formData.append("target_lang", document.getElementById("targetLang").value);

        // Appel API
        const response = await fetch("http://127.0.0.1:8000/translate/", {
            method: "POST",
            body: formData
        });

        const translatedBlob = await response.blob();
        translatedAudio.src = URL.createObjectURL(translatedBlob);
    };
};
