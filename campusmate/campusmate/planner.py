"""Turn one request with several tasks into an ordered list of (tool, request) steps.

The language model proposes the plan. Its answer is checked, and if it is not
usable, simple rules build the plan instead.
"""
import json
import re

from . import llm

TOOLS = {
    "documents": "look something up in the uploaded documents",
    "check": "compare the student's percentage with a minimum found in an earlier step",
    "predict": "estimate pass or fail from term marks",
    "vision": "find objects in the image",
    "calculate": "work out a sum",
    "study_plan": "write a study plan",
    "chat": "anything else",
}
_VERBS = ("read|find|search|look|check|compare|make|create|give|prepare|build|calculate|compute|"
          "predict|estimate|count|detect|identify|summarise|summarize|tell|explain")
_BREAK = re.compile(rf"(?:\s*(?:,|;|\.)\s*(?:and\s+)?(?:then\s+)?|\s+and\s+(?:then\s+)?|\s+then\s+)"
                    rf"(?=(?:please\s+)?(?:{_VERBS})\b)", re.IGNORECASE)


def split_request(text):
    """"read the rule, check it and make a plan" -> three parts."""
    return [part.strip(" .") for part in _BREAK.split(text) if part.strip(" .")]


def schema(count):
    """The model must answer with exactly one tool name per task."""
    return {"type": "object", "required": ["tools"], "properties": {"tools": {
        "type": "array", "minItems": count, "maxItems": count,
        "items": {"type": "string", "enum": list(TOOLS)}}}}


def valid(tools, parts):
    """One known tool per task, and "check" only after something was looked up."""
    if not isinstance(tools, list) or len(tools) != len(parts):
        return False
    if any(tool not in TOOLS for tool in tools):
        return False
    return all("documents" in tools[:i] for i, tool in enumerate(tools) if tool == "check")


def plan(text, parts, classify, ask=llm.json_chat):
    """Return (steps, who_planned). `classify(part)` is the intent network.

    The tasks and their order always come from the user's own sentence. The
    language model only chooses which tool does each one.
    """
    system = ("Choose one tool for each numbered task, in the same order. Tools:\n"
              + "\n".join(f"- {name}: {what}" for name, what in TOOLS.items()))
    numbered = "\n".join(f"{i}. {part}" for i, part in enumerate(parts, 1))
    try:
        tools = json.loads(ask(system, numbered, schema(len(parts))))["tools"]
        if valid(tools, parts):
            return list(zip(tools, parts)), "language model"
    except (llm.LLMError, ValueError, KeyError, TypeError):
        pass
    tools = ["check" if re.match(r"(?:please\s+)?(check|compare)\b", p, re.I) and "%" in text
             else classify(p) for p in parts]
    return list(zip(tools, parts)), "rules"
