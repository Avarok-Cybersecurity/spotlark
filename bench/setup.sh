#!/usr/bin/env bash
# Builds one virtual environment per engine under $WORK/venv/<engine>.
# Usage: setup.sh <cpu|default> <engine>...   (cpu: torch from the CPU index; default: plain PyPI)
set -euo pipefail
: "${WORK:?set WORK}"
flavour=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/venv" "$WORK/freeze"
for name in "$@"; do
  awk -v s="[$name]" '$0==s{on=1;next} /^\[/{on=0} on&&NF' "$here/requirements.txt" > "$WORK/$name.txt"
  python3 -m venv "$WORK/venv/$name"
  extra=()
  if [ "$flavour" = cpu ]; then extra=(--extra-index-url https://download.pytorch.org/whl/cpu); fi
  if [ "$flavour" = cpu ] && ! grep -q '^torch==' "$WORK/$name.txt" && grep -q '^ultralytics' "$WORK/$name.txt"; then
    "$WORK/venv/$name/bin/pip" install -q torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  elif [ "$flavour" = cpu ] && grep -q '^torch==' "$WORK/$name.txt"; then
    "$WORK/venv/$name/bin/pip" install -q torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
  fi
  "$WORK/venv/$name/bin/pip" install -q -r "$WORK/$name.txt" ${extra[@]+"${extra[@]}"}
  "$WORK/venv/$name/bin/pip" freeze > "$WORK/freeze/$name.txt"
done
