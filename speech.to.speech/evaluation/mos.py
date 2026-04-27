# evaluation/mos.py
import wave
import contextlib

def compute_mos(audio_path: str) -> float:
    """
    Score MOS approximatif basé sur durée et amplitude.
    Heuristique simple pour évaluer qualité audio TTS.
    """
    with contextlib.closing(wave.open(audio_path, 'r')) as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)
        # amplitude simplifiée : max/32768
        amplitude = max(wf.readframes(frames)) / 32768.0
    # Normalisation entre 1 et 5
    score = min(max(duration / 5.0 + amplitude * 2, 1), 5)
    return round(score, 2)
