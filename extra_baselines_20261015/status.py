import json
from pathlib import Path
from run_suite import ROOT, REPOS, DATASETS, service_health

out = ROOT / 'outputs/additional_baselines_20261015'
result = {'job': json.loads((out / 'job.json').read_text()) if (out / 'job.json').exists() else None,
          'preflight': {}, 'evaluation': {}, 'training_updates': {}}
for method in REPOS:
    result['preflight'][method] = {d: len(list((out / 'preflight' / method / d).glob('*/final.json'))) for d in DATASETS}
    result['evaluation'][method] = {d: len(list((out / 'eval' / method / d).glob('*/final.json'))) for d in DATASETS}
for dataset in DATASETS:
    path = out / 'controllers' / (dataset + '.training.json')
    result['training_updates'][dataset] = len(json.loads(path.read_text())['history']) if path.exists() else 0
try:
    service_health()
    result['service_healthy'] = True
except Exception as exc:
    result['service_healthy'] = False
    result['service_error'] = str(exc)
print(json.dumps(result, indent=2))
