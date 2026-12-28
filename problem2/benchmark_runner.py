"""Task 2.3 benchmark: 3 algorithms x 2 datasets with stratified 5-fold CV.

python benchmark_runner.py              the LLM agent runs it and writes the table
python benchmark_runner.py --reference  direct run without an LLM, to check the agent
"""
import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.model_selection import cross_val_score

from ml_tools import DATASETS, MODELS, _folds
from react_agent import check_winner, invented_number, ranking, run_with_retries

HERE = Path(__file__).parent
ALGORITHMS = ["svc", "decision_tree", "random_forest"]
BENCH_DATA = ["iris", "wine"]

PROMPT = """Benchmark 3 algorithms (svc, decision_tree, random_forest) on 2 datasets (iris, wine).
Call train_sklearn_model once for each of the 6 combinations, one call per reply.
Then give a Final Answer with a Markdown table that has one row per combination:
| Dataset | Algorithm | CV Mean | CV Std |
|---|---|---|---|
Copy cv_mean_accuracy and cv_std exactly from the Observations. Under the table, write one
sentence about the variance, then end with these two lines, filled in with an algorithm name:
Best for iris: <name>
Best for wine: <name>"""


def check_benchmark(answer, results, observations=()):
    """Reject a final answer with missing experiments or numbers that were not observed."""
    seen = {(r["result"]["dataset"], r["result"]["model"]): r["result"]
            for r in results if r["tool"] == "train_sklearn_model"}
    missing = [f"{d}/{a}" for d in BENCH_DATA for a in ALGORITHMS if (d, a) not in seen]
    if missing:
        return f"these combinations have not been run yet: {', '.join(missing)}."
    rows = [re.sub(r"[\s_]+", " ", line.lower()) for line in answer.splitlines()
            if line.strip().startswith("|")]
    for (d, a), r in seen.items():
        if d not in BENCH_DATA or a not in ALGORITHMS:
            continue
        row = next((x for x in rows if d in x and a.replace("_", " ") in x), None)
        if row is None:
            return f"the Markdown table has no row for {d} / {a}."
        numbers = [float(n) for n in re.findall(r"\d+\.\d+", row)]
        for key in ("cv_mean_accuracy", "cv_std"):
            if not any(abs(n - r[key]) < 6e-4 for n in numbers):
                return f"the row for {d} / {a} must show {key} = {r[key]}."
    fake = invented_number(answer, results)
    if fake:
        return f"{fake} does not appear in any Observation. Use only measured numbers."
    for d in BENCH_DATA:
        problem = check_winner(answer, f"Best for {d}", {
            a.replace("_", " "): seen[d, a]["cv_mean_accuracy"] for a in ALGORITHMS})
        if problem:
            return problem
        best = max(ALGORITHMS, key=lambda a: seen[d, a]["cv_mean_accuracy"]).replace("_", " ")
        for sentence in re.split(r"(?<=[.;])\s|\n", answer.replace("_", " ").lower()):
            if (d in sentence and "|" not in sentence and re.search(r"highest|best", sentence)
                    and not re.search(r"varia|deviation|std", sentence) and best not in sentence
                    and any(a.replace("_", " ") in sentence for a in ALGORITHMS)):
                return f"this sentence is false: '{sentence.strip()}' The best for {d} is {best}."
    return None


def benchmark_progress(results, observations=()):
    """Remind the model what it has measured and what is left. It still chooses the calls."""
    seen = {(r["result"]["dataset"], r["result"]["model"]): r["result"]
            for r in results if r["tool"] == "train_sklearn_model"}
    wanted = [(d, a) for d in BENCH_DATA for a in ALGORITHMS]
    done = "; ".join(f"{d} {a}: cv_mean_accuracy={seen[d, a]['cv_mean_accuracy']}, "
                     f"cv_std={seen[d, a]['cv_std']}" for d, a in wanted if (d, a) in seen)
    left = ", ".join(f"{d} {a}" for d, a in wanted if (d, a) not in seen)
    if left:
        return f"Results so far: {done or 'none'}.\nStill to run: {left}."
    order = " ".join(f"{d}, from highest to lowest CV mean: " + ranking(
        {a: seen[d, a]["cv_mean_accuracy"] for a in ALGORITHMS}) + "." for d in BENCH_DATA)
    return ("All 6 runs are done. Reply now with 'Final Answer:', the Markdown table, a sentence "
            f"about the variance, and the two 'Best for' lines.\nResults: {done}.\n{order}")


def reference():
    """Fold-level scores, 95% confidence intervals and corrected paired t-tests."""
    rows, tests = [], []
    for d in BENCH_DATA:
        data, scores = DATASETS[d](), {}
        for a in ALGORITHMS:
            s = scores[a] = cross_val_score(MODELS[a](), data.data, data.target, cv=_folds())
            half = stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))
            rows.append({"dataset": d, "algorithm": a, "folds": [round(float(v), 4) for v in s],
                         "cv_mean": round(float(s.mean()), 4),
                         "cv_std": round(float(s.std(ddof=1)), 4),
                         "ci95_half_width": round(float(half), 4)})
        for a, b in combinations(ALGORITHMS, 2):
            diff = scores[a] - scores[b]
            # Nadeau-Bengio correction: folds share training data (test/train = 1/4).
            se = np.sqrt((1 / len(diff) + 1 / 4) * diff.var(ddof=1))
            t = float(diff.mean() / se) if se else 0.0
            tests.append({"dataset": d, "pair": [a, b], "mean_diff": round(float(diff.mean()), 4),
                          "t": round(t, 3), "p": round(float(2 * stats.t.sf(abs(t), len(diff) - 1)), 4)})
    (HERE / "benchmark_results.json").write_text(json.dumps({"rows": rows, "tests": tests}, indent=2))
    print("| Dataset | Algorithm | CV Mean | CV Std |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r['dataset']} | {r['algorithm']} | {r['cv_mean']:.4f} | {r['cv_std']:.4f} |")
    for t in tests:
        print(f"{t['dataset']}: {t['pair'][0]} - {t['pair'][1]} = {t['mean_diff']:+.4f}, "
              f"t = {t['t']}, p = {t['p']}")


def agent_benchmark():
    summary = HERE / "agent_benchmark_summary.md"
    summary.unlink(missing_ok=True)
    run, model, attempts, good, bad = run_with_retries(
        "BENCHMARK: 3 algorithms x 2 datasets", PROMPT, check_benchmark, benchmark_progress,
        seed=5000, max_iterations=20)
    if bad:
        with open(HERE / "failed_attempts.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(bad) + "\n")
    if run["status"] == "completed":
        (HERE / "benchmark_agent_log.txt").write_text("\n".join(good) + "\n", encoding="utf-8")
        summary.write_text(run["answer"] + "\n", encoding="utf-8")
        (HERE / "agent_benchmark_info.json").write_text(json.dumps({
            "model": model, "attempts": attempts, "steps": len(run["trace"])}))
    else:
        print("The agent did not finish. The reason is in failed_attempts.txt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    reference() if parser.parse_args().reference else agent_benchmark()
