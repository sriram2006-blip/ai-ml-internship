"""The agent: understand the request, choose a tool, run it, explain what happened."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import calculator, llm, nlp, planner, rag
from .neuralnet import NeuralNet

MODEL_PATH = Path(__file__).resolve().parents[1] / "intent_model.npz"
MIN_CONFIDENCE = 0.55  # below this the agent just chats instead of running a tool

SYSTEM = ("You are CampusMate, a friendly study assistant for college students. "
          "Answer briefly and simply. Never invent marks, rules or deadlines.")


@dataclass
class Reply:
    text: str
    tool: str
    confidence: float
    sentiment: str
    steps: list = field(default_factory=list)


class Agent:
    """Tools that need files or models are passed in, so tests can use small fakes."""

    def __init__(self, risk=None, documents=None, detect=None, chat=llm.chat, model_path=MODEL_PATH,
                 make_plan=planner.plan):
        self.net, self.labels = NeuralNet.load(model_path)
        self.risk, self.documents, self.detect, self.chat = risk, documents, detect, chat
        self.student = {}  # details mentioned earlier in this conversation
        self.history = []
        self.make_plan = make_plan
        self.findings = []  # results of earlier steps of the current request

    def intent(self, text, has_image=False):
        probabilities = self.net.predict_proba(nlp.features(text)[None, :])[0]
        best = int(np.argmax(probabilities))
        label, confidence = self.labels[best], float(probabilities[best])
        values = nlp.student_values(text)
        if has_image and (label in ("vision", "chat") or confidence < MIN_CONFIDENCE):
            return "vision", confidence
        if "G1" in values or "G2" in values:
            # Marks in the message are a much stronger clue than the wording
            return ("study_plan" if label == "study_plan" else "predict"), confidence
        return (label if confidence >= MIN_CONFIDENCE else "chat"), confidence

    def run(self, text, image=None):
        mood = nlp.sentiment(text)
        self.findings = []
        parts = planner.split_request(text)
        if len(parts) > 1:
            tool, confidence, answer, steps = self._multi_step(text, parts, image, mood)
        else:
            tool, confidence = self.intent(text, image is not None)
            steps = [f"Understood the request as '{tool}' ({confidence:.0%} sure), mood: {mood}"]
            answer, _ = self._use(tool, text, image, steps)
        self.history = (self.history + [{"role": "user", "content": text},
                                        {"role": "assistant", "content": answer}])[-6:]
        return Reply(answer, tool, confidence, mood, steps)

    def _use(self, tool, text, image, steps):
        """Run one tool. Returns (answer, did_it_work)."""
        try:
            return getattr(self, f"_{tool}")(text, image, steps), True
        except (ValueError, FileNotFoundError, llm.LLMError) as error:
            steps.append("The tool could not finish")
            return str(error), False

    def _multi_step(self, text, parts, image, mood):
        self.student.update(nlp.student_values(text))
        plan, planned_by = self.make_plan(text, parts, lambda p: self.intent(p, image is not None)[0])
        steps = [f"Found {len(plan)} tasks, planned by the {planned_by}, mood: {mood}"]
        answers = []
        for number, (tool, request) in enumerate(plan, 1):
            steps.append(f"Step {number}: {tool} - {request}")
            # "check" needs the student's own words, which the plan may have shortened
            answer, worked = self._use(tool, text if tool == "check" else request, image, steps)
            answers.append(f"**{number}. {request}**\n\n{answer}")
            if not worked:
                if number < len(plan):
                    answers.append("I stopped here, because the later steps depend on this one.")
                break
            self.findings.append(answer)
        return "multi_step", 1.0, "\n\n".join(answers), steps

    # ----- tools ------------------------------------------------------------
    def _check(self, text, image, steps):
        """Compare the student's percentage with a minimum found earlier. Done in code, not by the LLM."""
        percent = r"(\d+(?:\.\d+)?)\s*(?:%|percent)"
        found = " ".join(self.findings).split("Sources:")[0]
        # The model words rules in different ways, so accept a sentence that talks about
        # a minimum and has exactly one percentage. Anything less clear is refused.
        needs = {float(n) for sentence in re.split(r"(?<=[.!?])\s+|\n+", found)
                 if re.search(r"at least|minimum|required", sentence, re.I)
                 and not re.search(r"maximum|at most", sentence, re.I)
                 for n in re.findall(percent, sentence, re.I)}
        mine = re.findall(percent, text, re.I)
        if len(needs) != 1 or not mine:
            raise ValueError("I need your percentage and one clearly stated minimum to compare them.")
        have, need = float(mine[-1]), needs.pop()
        steps.append(f"Compared {have:g}% with the minimum of {need:g}%")
        if have >= need:
            return f"You meet it: {have:g}% against a minimum of {need:g}%."
        return f"You do **not** meet it: {have:g}% is {need - have:g} points below the minimum of {need:g}%."

    def _calculate(self, text, image, steps):
        expression = calculator.to_expression(text)
        steps.append(f"Ran the calculator on {expression}")
        return f"{expression} = {calculator.evaluate(expression):g}"

    def _predict(self, text, image, steps):
        if self.risk is None:
            raise FileNotFoundError("The prediction model is not loaded.")
        self.student.update(nlp.student_values(text))
        result = self.risk.predict(self.student)
        steps.append(f"Ran the GradeGuard model with {result['used']}")
        lines = [f"**{result['risk']}**: about {result['chance']:.0%} chance of passing "
                 f"({result['stage']})."]
        if result["clues"]:
            lines.append("Things pulling the chance down: " + ", ".join(result["clues"]) + ".")
        if result["assumed"]:
            lines.append("Assumed typical values for: " + ", ".join(result["assumed"]) + ".")
        lines.append("This is an estimate from patterns in two Portuguese schools, not a verdict.")
        return "\n\n".join(lines)

    def _vision(self, text, image, steps):
        if image is None:
            raise ValueError("Upload an image first, then ask me about it.")
        if self.detect is None:
            raise FileNotFoundError("The object detector is not loaded.")
        counts = self.detect(image)
        steps.append(f"Ran YOLO object detection: {counts or 'nothing found'}")
        if not counts:
            return "I could not find any object I know in this image."
        return "I can see: " + ", ".join(f"{n} x {label}" for label, n in counts.items()) + "."

    def _documents(self, text, image, steps):
        if self.documents is None or not self.documents.has_text():
            raise ValueError("Upload a document first, then ask me about it.")
        answer, sources = self.documents.answer(text, self.chat)
        steps.append(f"Searched the documents, used {len(sources)} passages")
        if answer.startswith(rag.NOT_FOUND.rstrip(".")):
            raise ValueError(rag.NOT_FOUND)  # no sources, and later steps must not build on it
        if sources:
            answer += "\n\nSources: " + ", ".join(sorted(set(sources)))
        return answer

    def _study_plan(self, text, image, steps):
        self.student.update(nlp.student_values(text))
        request = text
        if "G1" in self.student and self.risk is not None:
            result = self.risk.predict(self.student)
            steps.append(f"Checked the risk first: {result['risk']}")
            request += f"\n(Estimated risk for this student: {result['risk']}.)"
        if self.findings:
            request += "\nFacts found in earlier steps:\n" + "\n".join(self.findings)
        steps.append("Asked the language model for a plan")
        return self.chat(SYSTEM + " Write a short day-by-day study plan.", request, self.history)

    def _chat(self, text, image, steps):
        steps.append("Asked the language model")
        system = SYSTEM
        if nlp.sentiment(text) == "negative":
            system += " The student sounds worried: be supportive first."
        return self.chat(system, text, self.history)
