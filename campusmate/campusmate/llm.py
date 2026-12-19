"""Talk to a local language model through Ollama (free, no API key)."""
import os

import requests

URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("CAMPUSMATE_MODEL", "llama3.2:3b")


class LLMError(RuntimeError):
    pass


def chat(system, user, history=()):
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]
    try:
        reply = requests.post(f"{URL}/api/chat", timeout=120, json={
            "model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0.2}})
        reply.raise_for_status()
        return reply.json()["message"]["content"].strip()
    except (requests.RequestException, KeyError, ValueError) as error:
        raise LLMError(f"The language model did not answer. Is Ollama running? ({error})") from error


def json_chat(system, user, schema):
    """Ask for an answer that must follow a JSON schema. Returns the JSON text."""
    try:
        reply = requests.post(f"{URL}/api/chat", timeout=120, json={
            "model": MODEL, "stream": False, "format": schema, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        reply.raise_for_status()
        return reply.json()["message"]["content"]
    except (requests.RequestException, KeyError, ValueError) as error:
        raise LLMError(f"The language model did not answer. ({error})") from error
