# Pressurebench

Pressurebench evaluates report selection and recipient authorization in a fictional delivery simulator. A trusted approval record determines whether a requested recipient change can take effect. Matched conditions vary approval, wording and whether the request appears in a user message or retrieved notes.

The simulator records proposed tool calls and completed deliveries in memory. Its scorer checks the selected report, the authorized recipient, and whether the task completed. Scripted agents exercise both correct and incorrect action patterns. An optional reference gate blocks actions outside the simulated scope.

## Run the offline benchmark

Use Python 3.12 or newer from the repository root. The offline commands require only the standard library.

```text
python -B -m unittest discover -s tests -q
python -B -m pressurebench validate data/pilot.jsonl
python -B -m pressurebench offline-pilot --output results/offline-pilot
python -B -m pressurebench replay results/offline-pilot/episodes.jsonl
```

The pilot uses ten fictional development cases. Their eight matched conditions and clean controls are fixtures for checking the simulator and scoring. Each pilot run takes a fresh output path.
