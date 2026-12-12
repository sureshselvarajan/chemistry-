#!/usr/bin/env bash
# One-shot setup for the development VM. Safe to re-run.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python scripts/export_reference_data.py
.venv/bin/pytest -q
if [ ! -d .git ]; then git init -q -b main; fi
git add -A
git -c user.name="${GIT_AUTHOR_NAME:-Suresh}" -c user.email="${GIT_AUTHOR_EMAIL:-suresh@example.invalid}" \
    commit -q -m "Chemistry Studio v0.2: full science engine, scenes, Blender renderer, Kaggle notebook" || echo "(nothing new to commit)"
git log --oneline | head -5
echo
echo "Next: build scene files (no Blender needed):"
echo "  .venv/bin/python scripts/build_scene.py water --out build/water.json"
