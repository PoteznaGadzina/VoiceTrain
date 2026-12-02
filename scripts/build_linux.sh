#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f assets/voicetrain.png ]; then
    python3 scripts/generate_icons.py
fi

rm -rf build dist/VoiceTrain
python3 -m PyInstaller VoiceTrain.spec --noconfirm --clean

if [ ! -x dist/VoiceTrain ]; then
    echo "Expected Linux binary dist/VoiceTrain not found." >&2
    exit 1
fi

SMOKE_JSON="${TMPDIR:-/tmp}/voicetrain_linux_smoke.json"
rm -f "$SMOKE_JSON"
QT_QPA_PLATFORM=offscreen ./dist/VoiceTrain --diagnostic-smoke "$SMOKE_JSON"
python3 -c "
import json, sys
with open('$SMOKE_JSON', encoding='utf-8') as f:
    data = json.load(f)
assert data.get('status') == 'passed', data
print('Linux binary smoke test passed:', data['environment'])
"

python3 scripts/build_chromebook_deb.py
echo "Linux & Chromebook artifacts ready in dist/"
