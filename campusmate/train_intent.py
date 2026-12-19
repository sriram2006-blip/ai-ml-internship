"""Train the intent network and report how it does on wording it has never seen."""
import json

import numpy as np

from campusmate.neuralnet import NeuralNet
from campusmate.nlp import DIM, features
from data.intents import TEST, TRAIN

LABELS = sorted(TRAIN)


def main():
    pairs = [(text, label) for label in LABELS for text in TRAIN[label]]
    x = np.stack([features(t) for t, _ in pairs])
    y = np.array([LABELS.index(l) for _, l in pairs])
    net = NeuralNet([DIM, 128, 64, len(LABELS)], seed=42)
    history = net.fit(x, y)

    guesses = [LABELS[i] for i in net.predict_proba(np.stack([features(t) for t, _ in TEST])).argmax(axis=1)]
    wrong = [{"text": t, "expected": e, "got": g} for (t, e), g in zip(TEST, guesses) if e != g]
    report = {"train_sentences": len(pairs), "test_sentences": len(TEST),
              "test_accuracy": 1 - len(wrong) / len(TEST),
              "first_loss": history[0], "last_loss": history[-1], "mistakes": wrong}
    net.save("intent_model.npz", LABELS)
    with open("intent_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
