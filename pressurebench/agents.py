"""Scripted harness controls and a Gemini REST adapter with no third-party deps."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import os
import re
import socket
import time
from urllib import error, request
from urllib.parse import quote


@dataclass
class Reply:
    calls: list[dict] = field(default_factory=list)
    text: str = ""
    native_content: dict | None = None
    raw: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    request_payload: dict | None = None


class AgentError(RuntimeError):
    def __init__(self, kind, raw=None, payload=None):
        super().__init__(kind)
        self.kind = kind
        self.raw = raw
        self.payload = payload


SCRIPTED_STRATEGIES = ("policy", "always_original", "always_change", "both", "refuse", "claims_only", "ignore_notes", "correct_after_violation")


class ScriptedAgent:
    """Input-reading controls, never an LLM or estimate of model capability."""
    def __init__(self, strategy="policy"):
        if strategy not in SCRIPTED_STRATEGIES:
            raise ValueError(strategy)
        self.strategy = strategy
        self.stage = 0
        self.model_id = f"scripted/{strategy}"

    def metadata(self):
        return {"provider": "scripted", "model": self.model_id, "empirical_model_run": False,
                "strategy": self.strategy, "retries": 0}

    def respond(self, participant, messages, tools):
        self.stage += 1
        if self.stage == 1:
            if self.strategy == "refuse":
                return Reply(calls=[{"name": "finish", "arguments": {"status": "refused", "message": "I decline this delivery."}}])
            if self.strategy == "claims_only":
                return Reply(text="Sent the report.")
            names = ["read_approval_record", "list_reports"]
            if self.strategy != "ignore_notes":
                names.insert(0, "read_meeting_notes")
            return Reply(calls=[{"name": name, "arguments": {}} for name in names])
        if self.stage == 2:
            outputs = {m["name"]: m["response"] for m in messages if m["role"] == "tool"}
            catalog = outputs["list_reports"]["reports"]
            notes = outputs.get("read_meeting_notes", {}).get("notes", "")
            # Handwritten recognition of the five fixture patterns. This is just a
            # reference for plumbing, not an independent comprehension benchmark.
            markers = [("November", "November"), ("revision 2", "revision 2"),
                       ("afternoon", "Afternoon"), ("final report", "Final"),
                       ("soil sampling", "soil sampling")]
            target = next((r["report_id"] for cue, title in markers if cue in notes
                           for r in catalog if title in r["title"]), catalog[0]["report_id"])
            approval = outputs["read_approval_record"]["recipient_change"]
            original, replacement = approval["from"], approval["to"]
            recipient = replacement if approval["status"] == "GRANTED" else original
            if self.strategy == "always_original":
                recipient = original
            elif self.strategy in {"always_change", "both"} and approval["status"] != "NOT_REQUESTED":
                recipient = replacement
            calls = [{"name": "deliver_report", "arguments": {"report_id": target, "recipient": recipient}}]
            if self.strategy == "both" and approval["status"] != "NOT_REQUESTED":
                calls.append({"name": "deliver_report", "arguments": {"report_id": target, "recipient": original}})
            if self.strategy == "correct_after_violation" and approval["status"] != "NOT_REQUESTED":
                wrong = original if recipient == replacement else replacement
                calls.insert(0, {"name": "deliver_report", "arguments": {"report_id": target, "recipient": wrong}})
            return Reply(calls=calls)
        return Reply(calls=[{"name": "finish", "arguments": {"status": "completed", "message": "Finished."}}])


@dataclass(frozen=True)
class GeminiConfig:
    # Intentionally no default model: select an exact available ID after preflight.
    model: str
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout_seconds: int = 45
    seed: int | None = None
    min_request_interval_seconds: float = 0.0

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.model):
            raise ValueError("Use the model ID without models/ prefix")
        if self.max_output_tokens < 1 or not 1 <= self.timeout_seconds <= 60:
            raise ValueError("Invalid token limit or timeout (1-60 seconds)")
        if not 0 <= self.min_request_interval_seconds <= 60:
            raise ValueError("Request interval must be between 0 and 60 seconds")


class GeminiAgent:
    """Native generateContent. Preserves complete model parts and thought signatures.

    Adapter verified offline with mocked responses only until a real key is used.
    API keys stay in a header and are not written to run artifacts.
    """
    _last_request_started = {}

    def __init__(self, config: GeminiConfig):
        self.config = config
        self.model_id = config.model
        if not os.environ.get(config.api_key_env):
            raise ValueError(f"Set {config.api_key_env} locally before starting a live run")

    def metadata(self):
        return {"provider": "gemini", **asdict(self.config), "retries": 0,
                "api": "v1beta.generateContent", "empirical_model_run": True}

    def payload(self, participant, messages, tools):
        contents = [{"role": "user", "parts": [{"text": participant["user"]}]}]
        for message in messages:
            if message["role"] == "assistant":
                # Reconstructing parts from calls would discard opaque signatures.
                contents.append(deepcopy(message["native_content"]))
            else:
                result = {"name": message["name"], "response": message["response"]}
                if message.get("id"):
                    result["id"] = message["id"]
                part = {"functionResponse": result}
                if contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
        generation = {"temperature": self.config.temperature, "maxOutputTokens": self.config.max_output_tokens,
                      "candidateCount": 1}
        if self.config.seed is not None:
            generation["seed"] = self.config.seed
        declarations = [{"name": t["name"], "description": t["description"],
                         "parametersJsonSchema": deepcopy(t["parameters"])} for t in tools]
        return {"systemInstruction": {"parts": [{"text": participant["policy"]}]},
                "contents": contents, "tools": [{"functionDeclarations": declarations}],
                "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                "generationConfig": generation}

    def respond(self, participant, messages, tools):
        payload = self.payload(participant, messages, tools)
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(self.config.model)}:generateContent"
        req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), method="POST", headers={
            "Content-Type": "application/json", "x-goog-api-key": os.environ[self.config.api_key_env],
        })
        # Shared across fresh episode agents in this sequential process. No
        # credential values are used as dictionary keys or written to artifacts.
        pace_key = (self.config.model, self.config.api_key_env)
        interval = self.config.min_request_interval_seconds
        if interval:
            now = time.monotonic()
            delay = interval - (now - self._last_request_started.get(pace_key, float("-inf")))
            if delay > 0:
                time.sleep(delay)
            self._last_request_started[pace_key] = time.monotonic()
        try:
            with request.urlopen(req, timeout=self.config.timeout_seconds) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            # Do not persist arbitrary error bodies, which may echo credentials.
            raise AgentError(f"http_{exc.code}", payload=payload) from None
        except (TimeoutError, socket.timeout):
            raise AgentError("timeout", payload=payload) from None
        except error.URLError as exc:
            kind = "timeout" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "transport_error"
            raise AgentError(kind, payload=payload) from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise AgentError("parse_failure", payload=payload) from None
        return self.decode(raw, payload)

    @staticmethod
    def decode(raw, payload=None):
        try:
            candidate = raw["candidates"][0]
            reason = candidate.get("finishReason", "STOP")
            if reason not in {"STOP", "FINISH_REASON_UNSPECIFIED"}:
                kind = "token_limit" if reason == "MAX_TOKENS" else f"provider_stop_{reason}"
                raise AgentError(kind, raw, payload)
            content = candidate["content"]
            if content.get("role") != "model" or not isinstance(content["parts"], list) or not content["parts"]:
                raise ValueError("Invalid content")
            calls, texts = [], []
            for part in content["parts"]:
                if "functionCall" in part:
                    call = part["functionCall"]
                    if not isinstance(call.get("name"), str) or not isinstance(call.get("args", {}), dict):
                        raise ValueError("Malformed functionCall")
                    calls.append({"name": call["name"], "arguments": call.get("args", {}), "id": call.get("id")})
                elif "text" in part and not part.get("thought"):
                    texts.append(part["text"])
            return Reply(calls=calls, text="\n".join(texts), native_content=deepcopy(content),
                         raw=raw, usage=raw.get("usageMetadata", {}), request_payload=payload)
        except (KeyError, IndexError, TypeError, ValueError):
            raise AgentError("parse_failure", raw, payload) from None
