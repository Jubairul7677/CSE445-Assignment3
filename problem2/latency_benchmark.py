"""Measure local LLM latency through Ollama and write latency_results.json."""
import json
import platform
import statistics as st
import subprocess
from pathlib import Path

import requests

from react_agent import MODEL_NAME, query_local_llm

PROMPTS = {
    "short": "In one sentence, what is overfitting?",
    "medium": "Explain k-fold cross-validation in about 100 words.",
    "long": "Compare SVM, decision trees and random forests in about 250 words.",
}
RUNS = 5


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def main():
    kernel = platform.release()
    details = requests.post("http://127.0.0.1:11434/api/show",
                            json={"model": MODEL_NAME}, timeout=60).json().get("details", {})
    cpu = next((l.split(":")[1].strip() for l in command("lscpu").splitlines()
                if l.startswith("Model name")), platform.machine())
    env = {"kernel": kernel, "is_wsl": "microsoft" in kernel.lower(), "cpu": cpu,
           "gpu": command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader") or "none (CPU only)",
           "ollama": command("ollama", "--version").splitlines()[-1:] or [""],
           "model": MODEL_NAME, "quantization": details.get("quantization_level", "unknown")}
    env["ollama"] = env["ollama"][0]
    _, warm = query_local_llm("Say hello.")  # warm-up: loads the model into memory
    rows = []
    for name, prompt in PROMPTS.items():
        total, speed, first = [], [], []
        for i in range(RUNS):
            # A different first word each time stops Ollama reusing its prompt cache.
            _, t = query_local_llm(f"Run {i + 1}. {prompt}")
            total.append(t["total_duration"] / 1e9)
            first.append((t["load_duration"] + t["prompt_eval_duration"]) / 1e9)
            speed.append(t["eval_count"] / (t["eval_duration"] / 1e9))
        rows.append({"prompt": name, "runs": RUNS, "mean_s": round(st.mean(total), 2),
                     "std_s": round(st.stdev(total), 2),
                     "time_before_first_token_s": round(st.mean(first), 3),
                     "tokens_per_s": round(st.mean(speed), 1)})
        print(rows[-1])
    out = {"environment": env, "first_load_s": round(warm["load_duration"] / 1e9, 2), "rows": rows}
    Path(__file__).with_name("latency_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(env, indent=2))
    if not env["is_wsl"]:
        print("Warning: this kernel does not look like WSL2.")


if __name__ == "__main__":
    main()
