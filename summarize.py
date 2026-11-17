import json, sys
from pathlib import Path

def find(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                return v
            got = find(v, key)
            if got is not None:
                return got
    elif isinstance(obj, list):
        for v in obj:
            got = find(v, key)
            if got is not None:
                return got
    return None

task, model = sys.argv[1], sys.argv[2]
param = sys.argv[3] if len(sys.argv) > 3 else 'learning_rate'
rows = []
for d in sorted(Path(f'runs/{task}/{model}').iterdir()):
    cfg, met = d / 'config.json', d / 'validation_metrics.json'
    if not met.exists():
        rows.append((d.name, '?', 'incompleta'))
        continue
    value = find(json.loads(cfg.read_text()), param) if cfg.exists() else '?'
    score = json.loads(met.read_text()).get('macro_ST-RAE')
    rows.append((d.name, value, round(score, 4) if score else '?'))

print(f"{'run':<22}{param:<16}macro_ST-RAE")
for r in sorted(rows, key=lambda r: str(r[1])):
    print(f'{r[0]:<22}{str(r[1]):<16}{r[2]}')
