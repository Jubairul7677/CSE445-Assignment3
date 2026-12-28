#!/usr/bin/env bash
# Run inside Ubuntu on WSL2:  bash run_all.sh
# Sets everything up, runs the local LLM agent and rebuilds the PDF report.
set -euo pipefail
cd "$(dirname "$0")"

command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
if ! curl -s http://127.0.0.1:11434/api/version >/dev/null; then
    nohup ollama serve >/tmp/ollama.log 2>&1 &
    until curl -s http://127.0.0.1:11434/api/version >/dev/null; do sleep 1; done
fi
ollama pull llama3.2:3b

[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install -q -r requirements.txt

python problem1/q_learning.py | tee problem1/q_learning_output.txt
bash finish.sh
