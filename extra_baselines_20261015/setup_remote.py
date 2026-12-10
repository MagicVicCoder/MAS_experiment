"""Create new method environments without modifying the existing six methods."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for name, base in [('PHP', 'DyLAN'), ('LLMDebate', 'DyLAN'), ('MasRouter', 'GDesigner')]:
    repo = HERE / 'upstream' / name
    environment = repo / '.conda_env'
    if not (environment / 'bin/python').exists():
        subprocess.run([str(ROOT / base / '.conda_env/bin/python'), '-m', 'venv',
                        '--system-site-packages', str(environment)], check=True)
    result = subprocess.check_output([str(environment / 'bin/python'), '-c',
                                      'import sys; print(sys.version); print(sys.base_prefix)'], text=True)
    print(name, result.strip())
if not (HERE / 'upstream/MasRouter/adaptation_patch.json').exists():
    subprocess.run([sys.executable, str(HERE / 'patch_upstream.py'), str(HERE / 'upstream/MasRouter')], check=True)
