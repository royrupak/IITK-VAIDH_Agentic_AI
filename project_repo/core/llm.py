import json
import os
from typing import Any, Dict, List, Optional

import requests


class OllamaClient:
    """Direct local Ollama HTTP client tracking token and latency usage."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 120,
    ):
        self.model = model or os.environ.get("VAIDH_MODEL", "gemma4:e4b")
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def chat(self, messages: List[Dict[str, str]], json_mode: bool = True) -> str:
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 8192,
            },
        }
        if json_mode:
            payload["format"] = "json"

        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        in_tok = int(data.get("prompt_eval_count") or sum(len(m.get("content", "")) // 4 for m in messages))
        out_tok = int(data.get("eval_count") or len(data.get("message", {}).get("content", "")) // 4)
        self.total_input_tokens += max(in_tok, 1)
        self.total_output_tokens += max(out_tok, 1)

        return data.get("message", {}).get("content", "")


def call_llm(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.0,
    json_mode: bool = True,
) -> str:
    client = OllamaClient(model=model, temperature=temperature)
    return client.chat(messages=messages, json_mode=json_mode)
