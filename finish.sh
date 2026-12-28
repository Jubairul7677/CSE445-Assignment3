#!/usr/bin/env bash
# Run the LLM steps that have not passed yet, then rebuild the PDF. Safe to repeat.
set -euo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
if ! curl -s http://127.0.0.1:11434/api/version >/dev/null; then
    nohup ollama serve >/tmp/ollama.log 2>&1 &
    until curl -s http://127.0.0.1:11434/api/version >/dev/null; do sleep 1; done
fi
cd problem2
python test_agent.py > test_agent_output.txt
[ -f latency_results.json ] || python latency_benchmark.py
python react_agent.py
[ -f agent_benchmark_info.json ] && [ -f agent_benchmark_summary.md ] || python benchmark_runner.py
cd ..
python build_report.py

{
    echo "===== RESULT ====="
    if grep -q max_iterations problem2/trace_summary.json; then echo "Traces: NOT finished"; else echo "Traces: OK"; fi
    if [ -f problem2/agent_benchmark_summary.md ]; then echo "Benchmark: OK"; else echo "Benchmark: NOT finished"; fi
    cat problem2/trace_summary.json; echo
    cat problem2/agent_benchmark_info.json problem2/agent_benchmark_summary.md 2>/dev/null || true
    if grep -q max_iterations problem2/trace_summary.json || [ ! -f problem2/agent_benchmark_summary.md ]; then
        echo "----- problems in the latest failed attempts -----"
        grep -E "^(TRACE|BENCHMARK)|Error:|rejected:|^Final |>>>" problem2/failed_attempts.txt | cut -c1-260 | tail -n 150
        echo "----- last failed attempt -----"
        tail -n 45 problem2/failed_attempts.txt | cut -c1-500
    fi
} > review.txt
echo; cat review.txt
if command -v clip.exe >/dev/null; then clip.exe < review.txt && echo && echo "Copied. Go to the chat and press Ctrl+V."; fi
