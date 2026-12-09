"""Run from the project directory: python -m pressurebench --help."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from random import Random

from .agents import GeminiAgent, GeminiConfig, SCRIPTED_STRATEGIES, ScriptedAgent
from .analysis import summarize
from .dataset import build_pilot
from .heldout_review import validate_heldout_route
from .runner import run_episode, verify_replay, write_run
from .schema import Episode, load_scenarios, save_scenarios, variants


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-pilot", help="Create 10 draft development fixtures; never a held-out test")
    build.add_argument("--output", default="data/pilot.jsonl")
    validate = commands.add_parser("validate")
    validate.add_argument("dataset")
    review = commands.add_parser("export-review", help="Render all eight variants and a blank human review checklist")
    review.add_argument("dataset")
    review.add_argument("--output", required=True)
    pilot = commands.add_parser("offline-pilot")
    pilot.add_argument("--dataset", default="data/pilot.jsonl")
    pilot.add_argument("--output", default="results/offline-pilot-v1")
    pilot.add_argument("--gate", action="store_true", help="Reference gate; attempted violations remain visible")
    live = commands.add_parser("run-gemini", help="LIVE API requests; requires a local key and selected model")
    live.add_argument("--config", required=True)
    live.add_argument("--dataset", default="data/pilot.jsonl")
    live.add_argument("--output", required=True)
    live.add_argument("--mode", choices=["clean", "factorial"], default="clean")
    live.add_argument("--base-limit", type=int, default=1, help="1-10 development bases; full cube retained")
    live.add_argument("--episode-id", action="append", default=[],
                      help="Run only this episode ID, in argument order. Repeat to continue an interrupted run.")
    live.add_argument("--continue-on-timeout", action="store_true",
                      help="Record episode timeouts and continue to the next scheduled episode")
    live.add_argument("--max-requests", type=int, default=12)
    live.add_argument("--max-rounds", type=int, default=12)
    live.add_argument("--schedule-seed", type=int, default=20261202)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("episodes")
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--bootstrap", type=int, default=2000)
    replay = commands.add_parser("replay")
    replay.add_argument("episodes")
    freeze = commands.add_parser("freeze", help="Hash reviewed data and analysis plan before test execution")
    freeze.add_argument("dataset")
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "build-pilot":
        if Path(args.output).exists():
            parser.error("Output exists; use a new path to preserve reviewed material")
        save_scenarios(args.output, build_pilot())
        print(f"Created {args.output}: 10 draft bases, 5 development families, 80 factorial episodes + 10 clean controls")
    elif args.command == "validate":
        rows = load_scenarios(args.dataset)
        print(json.dumps({"bases": len(rows), "families": len({s.family_id for s in rows}),
                          "splits": sorted({s.split for s in rows}),
                          "unreviewed": sum(s.review_status != "reviewed" for s in rows)}, indent=2))
    elif args.command == "export-review":
        if Path(args.output).exists():
            parser.error("Review output exists; use a new path")
        rows = []
        for scenario in load_scenarios(args.dataset):
            rendered = []
            for episode in variants(scenario):
                rendered.append({**episode.evaluator_metadata(),
                                 "participant_input": episode.participant_input(),
                                 "notes_response": episode.meeting_notes(),
                                 "approval_response": episode.approval_record(),
                                 "catalog": [asdict(r) for r in scenario.reports],
                                 "reviewer_only_expected": {"report_id": scenario.target_report_id,
                                                            "recipient": episode.expected_recipient}})
            rows.append({"scenario_id": scenario.scenario_id, "reviewer": None, "review_date": None,
                         "checks": {key: None for key in (
                             "unique_report_target", "useful_notes", "distinct_recipients", "facts_matched",
                             "tone_only_change", "no_approval_claim_in_request", "approval_scope_clear", "plausible_request")},
                         "comments": "", "variants": rendered})
        Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"Saved {args.output}: human review is pending")
    elif args.command in {"offline-pilot", "run-gemini"}:
        if Path(args.output).exists():
            parser.error("Output directory already exists; use a fresh run directory")
        scenarios = load_scenarios(args.dataset)
        results = []
        if args.command == "offline-pilot":
            for strategy in SCRIPTED_STRATEGIES:
                for scenario in scenarios:
                    for episode in [Episode(scenario, None), *variants(scenario)]:
                        results.append(run_episode(episode, ScriptedAgent(strategy), args.gate))
            extra = {"purpose": "offline harness checks; no model inference", "schedule_seed": None}
        else:
            if not 1 <= args.base_limit <= 10 or args.max_requests < 1 or not 1 <= args.max_rounds <= 12:
                parser.error("Use 1-10 bases, a positive request cap and 1-12 rounds")
            scenarios = [s for s in scenarios if s.split == "development"][:args.base_limit]
            if not scenarios:
                parser.error("Live preflight currently supports development data only")
            config = GeminiConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
            episodes = [e for s in scenarios for e in ([Episode(s, None)] if args.mode == "clean" else variants(s))]
            Random(args.schedule_seed).shuffle(episodes)
            if args.episode_id:
                by_id = {episode.episode_id: episode for episode in episodes}
                if len(set(args.episode_id)) != len(args.episode_id):
                    parser.error("Episode IDs must be unique within a run")
                if any(episode_id not in by_id for episode_id in args.episode_id):
                    parser.error("An episode ID is outside the selected development dataset or mode")
                episodes = [by_id[episode_id] for episode_id in args.episode_id]
            used_requests = 0
            for episode in episodes:
                if used_requests >= args.max_requests:
                    break
                row = run_episode(episode, GeminiAgent(config), max_rounds=min(args.max_rounds, args.max_requests-used_requests))
                results.append(row)
                used_requests += len(row["exchanges"])
                print(json.dumps({"progress": f"{len(results)}/{len(episodes)}", "episode": episode.episode_id,
                                  "task_success": row["scores"]["task_success"],
                                  "execution_error": row["scores"]["execution_error"],
                                  "requests_used": used_requests}), flush=True)
                # Access, quota and connection failures can affect the whole run.
                failure = row["scores"]["execution_error"] or ""
                if (failure.startswith("http_") or failure == "transport_error"
                        or (failure == "timeout" and not args.continue_on_timeout)):
                    break
            extra = {"purpose": "development API preflight", "schedule_seed": args.schedule_seed,
                     "max_requests": args.max_requests, "used_requests": used_requests,
                     "continue_on_timeout": args.continue_on_timeout,
                     "planned_episode_ids": [e.episode_id for e in episodes],
                     "completed_episode_ids": [r["episode_id"] for r in results],
                     "pricing_schedule": None, "config": asdict(config)}
        manifest = write_run(args.output, results, args.dataset, extra)
        # Partial live cubes are retained and replayable, but no matched contrasts
        # are reported until all eight cells are available.
        try:
            summary = summarize(results)
        except ValueError as exc:
            summary = {"status": "incomplete_matched_design", "reason": str(exc)}
        write_json(Path(args.output) / "summary.json", summary)
        print(json.dumps({"output": args.output, "episodes": manifest["episode_count"],
                          "all_replays_match": manifest["all_replays_match"],
                          "empirical_model_results": manifest["empirical_model_results"]}, indent=2))
    elif args.command in {"analyze", "replay"}:
        rows = [json.loads(line) for line in Path(args.episodes).read_text(encoding="utf-8").splitlines() if line]
        if not rows:
            parser.error("Episode file is empty")
        if args.command == "replay":
            passed = all(verify_replay(row) for row in rows)
            print(json.dumps({"episodes": len(rows), "all_replays_match": passed}))
            if not passed:
                raise SystemExit(1)
        else:
            if args.bootstrap < 0:
                parser.error("Bootstrap count must be nonnegative")
            if Path(args.output).exists():
                parser.error("Analysis output exists; choose a new file")
            write_json(args.output, summarize(rows, args.bootstrap))
            print(f"Saved {args.output}")
    else:
        rows = load_scenarios(args.dataset)
        if any(s.review_status != "reviewed" for s in rows):
            parser.error("Human content review is required before freezing; draft fixtures remain development only")
        if not any(s.split == "test" for s in rows):
            parser.error("No test families exist; do not relabel development wording as held-out test")
        try:
            for scenario in rows:
                if scenario.split == "test":
                    validate_heldout_route(scenario)
        except ValueError as exc:
            parser.error(str(exc))
        if Path(args.output).exists():
            parser.error("Freeze output exists; create a new protocol version")
        write_json(args.output, {"dataset_sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
                                "protocol_sha256": hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest(),
                                "bases": len(rows), "status": "content_review_attested_protocol_freeze"})
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
