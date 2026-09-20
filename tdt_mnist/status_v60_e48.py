"""Read-only status of the E48 finalist, without importing torch."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent / 'results/e48-v60-20260920'
for path in sorted(root.glob('trajectories/*/metrics.csv')):
    with path.open() as handle:
        history = list(csv.DictReader(handle))
    if not history:
        continue
    selected = history[0]
    for row in history[1:]:
        if float(row['loss']) < float(selected['loss']) - 1e-7:
            selected = row
    last = history[-1]
    print(json.dumps(dict(
        run=path.parent.name,
        seconds=float(last['seconds']),
        selected_accuracy=float(selected['accuracy']),
        selected_ce=float(selected['loss']),
        last_accuracy=float(last['accuracy']),
        stage=int(last['stage']),
        complete=(path.parent / 'summary.json').exists(),
    )))
status = root / 'FINAL_STATUS.json'
if status.exists():
    print(status.read_text())
