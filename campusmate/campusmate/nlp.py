"""Text processing: cleaning, features, sentiment and pulling values out of a sentence."""
import re
import zlib

import numpy as np

DIM = 2048  # size of the feature vector

POSITIVE = {"good", "great", "happy", "thanks", "thank", "love", "nice", "awesome", "confident", "excited"}
NEGATIVE = {"stressed", "worried", "sad", "afraid", "scared", "nervous", "fail", "bad", "hate", "anxious",
            "confused", "tired", "difficult", "hopeless"}
NEGATORS = {"not", "no", "never", "dont", "don't", "isnt", "isn't"}


def tokenize(text):
    """Lower case, keep words, numbers and maths symbols."""
    return re.findall(r"[a-z']+|\d+(?:\.\d+)?|[+\-*/%^]", text.lower())


def features(text):
    """Words, word pairs and 3-letter pieces, hashed into a fixed-size NumPy vector.

    The 3-letter pieces let the model cope with small spelling mistakes.
    """
    tokens = ["<num>" if t[0].isdigit() else t for t in tokenize(text)]
    grams = list(tokens)
    grams += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    for t in tokens:
        padded = f"#{t}#"
        grams += [padded[i:i + 3] for i in range(len(padded) - 2)]
    vector = np.zeros(DIM, dtype=np.float32)
    for gram in grams:
        vector[zlib.crc32(gram.encode()) % DIM] += 1.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def sentiment(text):
    """Return "positive", "negative" or "neutral" using a small word list."""
    score, flip = 0, 1
    for token in tokenize(text):
        if token in NEGATORS:
            flip = -1
            continue
        value = (token in POSITIVE) - (token in NEGATIVE)
        if value:
            score += value * flip
            flip = 1
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


# Phrases that give a student value. The first matching group is the number.
_PATTERNS = {
    "G1": [r"\bg1\s*(?:is|=|:)?\s*(\d+)", r"(?:term\s*1|first term)(?:\s+mark)?\s*(?:is|was|=|:)?\s*(\d+)",
           r"(\d+)\s+in\s+(?:the\s+)?(?:term\s*1|first term)"],
    "G2": [r"\bg2\s*(?:is|=|:)?\s*(\d+)", r"(?:term\s*2|second term)(?:\s+mark)?\s*(?:is|was|=|:)?\s*(\d+)",
           r"(\d+)\s+in\s+(?:the\s+)?(?:term\s*2|second term)"],
    "absences": [r"(\d+)\s+absences", r"absences\s*(?:is|are|=|:)?\s*(\d+)", r"missed\s+(\d+)\s+(?:classes|days)"],
    "failures": [r"(\d+)\s+(?:past\s+)?(?:failures|backlogs)"],
    "studytime": [r"study\s*time\s*(?:is|=|:)?\s*(\d+)"],
    "age": [r"\bage\s*(?:is|=|:)?\s*(\d+)", r"(\d+)\s+years?\s+old"],
}


def student_values(text):
    """Pull student details out of free text, e.g. "G1 8, G2 9, 12 absences"."""
    text = text.lower()
    found = {}
    for name, patterns in _PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                found[name] = int(match.group(1))
                break
    for subject in ("Math", "Portuguese"):
        if subject.lower() in text:
            found["subject"] = subject
    return found
