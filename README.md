# CSE 445 Assignment 3

Md Jubairul Alam Majumder, ID 2312297042

## Run everything (Ubuntu on WSL2)
In PowerShell, once: `wsl --install -d Ubuntu-22.04`. Then in Ubuntu:
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip curl zstd unzip
bash run_all.sh
```
The script installs Ollama, pulls `llama3.2:3b`, runs the agent and rebuilds the PDF.

## Files
| Path | Purpose |
|---|---|
| `problem1/q_learning.py` | Q-learning in the 2x2 GridWorld |
| `problem2/ml_tools.py` | Three baseline tools and three added tools |
| `problem2/react_agent.py` | ReAct controller; runs three traces |
| `problem2/benchmark_runner.py` | Agent benchmark; `--reference` runs it without an LLM |
| `problem2/latency_benchmark.py` | Ollama latency measurement |
| `problem2/validate_tools.py` | Runs every tool directly |
| `problem2/test_agent.py` | Offline tests with scripted LLM replies |
| `build_report.py` | Builds the PDF from the saved results |

## Written by the WSL2 run
`problem2/execution_log.txt` (accepted traces), `failed_attempts.txt`, `trace_summary.json`,
`latency_results.json`, `benchmark_agent_log.txt` and `agent_benchmark_summary.md`.

`bash finish.sh` repeats only the LLM steps that have not passed. If `llama3.2:3b` fails a task
four times, the agent retries it with `qwen2.5:7b`; the logs and the report name the model used.

Set `github_url` in `student.json`, then run `python build_report.py` to add the link to the PDF.
