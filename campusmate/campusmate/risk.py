"""Tool: pass/fail estimate, using the GradeGuard model trained in ../mini-project."""
import sys
from pathlib import Path

import joblib
import pandas as pd

GRADEGUARD = Path(__file__).resolve().parents[2] / "mini-project"
sys.path.append(str(GRADEGUARD))
import gradeguard as gg  # noqa: E402


class RiskModel:
    def __init__(self, path=GRADEGUARD / "model.joblib"):
        if not Path(path).exists():
            raise FileNotFoundError("GradeGuard model not found. Run train.py in mini-project first.")
        self.saved = joblib.load(path)  # only ever our own file

    def predict(self, values):
        """values: the details we know. Everything else is assumed typical, and reported."""
        if "G1" not in values:
            raise ValueError("I need at least the term 1 mark (out of 20), for example: G1 is 9.")
        stage = "term2" if "G2" in values else "term1"
        entry = self.saved[stage]
        row = {**entry["typical"], **{k: v for k, v in values.items() if k in gg.features(stage)}}
        table, errors = gg.validate(pd.DataFrame([row]), stage)
        if errors:
            raise ValueError("; ".join(errors))
        chance = float(gg.pass_chance(entry["model"], table, stage)[0])
        clues = gg.explain(entry["model"], table, entry["typical"], stage)
        return {"chance": chance, "risk": gg.risk_level(chance), "stage": gg.STAGES[stage],
                "clues": [c["input"] for c in clues],
                "used": {k: v for k, v in values.items() if k in gg.features(stage)},
                "assumed": [gg.LABELS[c] for c in gg.features(stage) if c not in values]}
