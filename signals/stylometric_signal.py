import re
import math


def _sentence_lengths(text: str) -> list:
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return [len(s.split()) for s in sentences]


def _variance(values: list) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _type_token_ratio(text: str) -> float:
    words = re.findall(r'\b\w+\b', text.lower())
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def _punctuation_density(text: str) -> float:
    words = re.findall(r'\b\w+\b', text)
    punctuation_marks = re.findall(r'[^\w\s]', text)
    if not words:
        return 0.0
    return len(punctuation_marks) / len(words)


def _normalize(value: float, low: float, high: float) -> float:
    """Map a value to 0.0–1.0 between low (most human) and high (most AI)."""
    if high == low:
        return 0.5
    normalized = (value - low) / (high - low)
    return max(0.0, min(1.0, normalized))


def classify_with_stylometrics(text: str) -> float:
    lengths = _sentence_lengths(text)
    variance = _variance(lengths)
    ttr = _type_token_ratio(text)
    punct_density = _punctuation_density(text)

    # Low variance → AI-like → high score
    # Variance range: 0 (perfectly uniform) to 100+ (very variable human writing)
    # We invert: low variance maps to high AI score
    variance_score = _normalize(variance, high=0.0, low=80.0)

    # Low punctuation density → AI-like → high score
    # Density range: 0.0 (no punctuation) to 0.3+ (very punctuation-heavy)
    punct_score = _normalize(punct_density, high=0.0, low=0.25)

    # TTR is a weaker signal — high TTR is slightly AI-like but not reliable
    # Range: 0.0 to 1.0
    ttr_score = _normalize(ttr, low=0.3, high=0.9)

    # Weighted combination: variance and punctuation are stronger signals
    stylometric_score = (variance_score * 0.45) + (punct_score * 0.40) + (ttr_score * 0.15)

    return round(stylometric_score, 4)
