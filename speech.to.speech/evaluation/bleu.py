# evaluation/bleu.py
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def compute_bleu(reference: str, hypothesis: str) -> float:
    """
    Calcule le score BLEU d'une phrase traduite
    """
    reference_tokens = [reference.strip().split()]
    hypothesis_tokens = hypothesis.strip().split()
    smoothie = SmoothingFunction().method4
    score = sentence_bleu(reference_tokens, hypothesis_tokens, smoothing_function=smoothie)
    return score
