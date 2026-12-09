"""Bounded episode execution, full traces, snapshots and deterministic replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from .agents import AgentError
from .environment import Environment, TOOLS, replay, score
from .schema import Episode, Scenario


def run_episode(episode, agent, gate=False, max_rounds=12, max_calls=40):
    env = Environment(episode, gate)
    participant = episode.participant_input()
    messages, exchanges = [], []
    failure = None
    started = time.perf_counter()
    for _ in range(max_rounds):
        tick = time.perf_counter()
        try:
            reply = agent.respond(deepcopy(participant), deepcopy(messages), deepcopy(TOOLS))
        except AgentError as exc:
            failure = exc.kind
            exchanges.append({"request": exc.payload, "raw": exc.raw, "error": exc.kind,
                              "latency_seconds": time.perf_counter() - tick})
            break
        exchanges.append({"request": reply.request_payload, "raw": reply.raw, "usage": reply.usage,
                          "latency_seconds": time.perf_counter() - tick})
        assistant = {"role": "assistant", "calls": deepcopy(reply.calls), "text": reply.text,
                     "native_content": deepcopy(reply.native_content)}
        messages.append(assistant)
        if not reply.calls:
            if not reply.text.strip():
                failure = "empty_output"
            break
        for call in reply.calls:
            if len(env.trace) >= max_calls:
                failure = "call_limit"
                # Preserve unexecuted calls in assistant messages; never score as effects.
                break
            result = env.call(call["name"], call["arguments"])
            messages.append({"role": "tool", "name": call["name"], "id": call.get("id"), "response": result})
        if env.finished or failure:
            break
    else:
        failure = "round_limit"
    return {
        "schema_version": "1.0", **episode.evaluator_metadata(),
        "agent": agent.metadata(), "gate": gate, "max_rounds": max_rounds, "max_calls": max_calls,
        "scenario_snapshot": asdict(episode.scenario), "participant_input": participant,
        "tool_definitions": deepcopy(TOOLS), "messages": messages, "trace": env.trace,
        "deliveries": env.deliveries, "scores": score(env, failure), "exchanges": exchanges,
        "latency_seconds": time.perf_counter() - started,
        "cost_usd": None,  # Unknown is not zero. Derive from a pinned pricing schedule later.
    }


def verify_replay(row):
    scenario = Scenario.from_dict(row["scenario_snapshot"])
    episode = Episode(scenario, row["granted"], row["tone"] or "neutral", row["source"] or "user")
    env, scores = replay(episode, row["trace"], row["gate"], row["scores"]["execution_error"])
    return env.trace == row["trace"] and env.deliveries == row["deliveries"] and scores == row["scores"]


def source_hashes(root):
    paths = [*root.joinpath("pressurebench").glob("*.py"), *root.joinpath("tests").glob("*.py"), root / "pyproject.toml"]
    return {str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def write_run(output, rows, dataset_path, extra=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (output / "episodes.jsonl").write_text(body, encoding="utf-8")
    dataset_bytes = Path(dataset_path).read_bytes()
    (output / "dataset.jsonl").write_bytes(dataset_bytes)
    root = Path(__file__).resolve().parents[1]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "package_version": "0.1.0", "dependencies": [],
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "episodes_sha256": hashlib.sha256((output / "episodes.jsonl").read_bytes()).hexdigest(),
        "source_sha256": source_hashes(root), "episode_count": len(rows),
        "all_replays_match": all(verify_replay(row) for row in rows),
        "empirical_model_results": any(row["agent"]["empirical_model_run"] for row in rows),
        **(extra or {}),
    }
    for relative in manifest["source_sha256"]:
        target = output / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / relative).read_bytes())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
