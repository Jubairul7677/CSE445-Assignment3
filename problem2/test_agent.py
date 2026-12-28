"""Offline tests. The LLM is replaced by scripted replies, so these check the
controller and the tools, not the language model. Run: python test_agent.py"""
import json
import re

import torch

from benchmark_runner import (ALGORITHMS, BENCH_DATA, PROMPT, benchmark_progress,
                              check_benchmark)
from ml_tools import AVAILABLE_TOOLS, DATASETS
from react_agent import TRACES, make_guides, parse_action, run_agent_loop


def act(tool, **args):
    return f"Thought: t\nAction: {tool}\nAction Input: {json.dumps(args)}"


def run(replies, **kw):
    it = iter(replies)
    return run_agent_loop("test", llm=lambda messages, **_: (next(it), {}),
                          log=lambda *_: None, **kw)


BENCH_CALLS = [act("train_sklearn_model", dataset_name=d, model_type=a)
               for d in BENCH_DATA for a in ALGORITHMS]


def bench_answer(results, iris="svc", wine="svc"):
    rows = "\n".join(f"| {r['result']['dataset']} | {r['result']['model']} | "
                     f"{r['result']['cv_mean_accuracy']} | {r['result']['cv_std']} |" for r in results)
    return ("| Dataset | Algorithm | CV Mean | CV Std |\n|---|---|---|---|\n" + rows +
            f"\nVariance is small.\nBest for iris: {iris}\nBest for wine: {wine}")


def test_tools_on_all_datasets():
    for d in DATASETS:
        for tool, extra in [("load_dataset_summary", {}), ("train_pytorch_mlp", {}),
                            ("train_sklearn_model", {"model_type": "svc"}),
                            ("hyperparameter_tuning", {"model_type": "svc"}),
                            ("hyperparameter_tuning", {"model_type": "decision_tree"}),
                            ("feature_reduction", {"method": "pca"}),
                            ("feature_reduction", {"method": "sequential"}),
                            ("train_pytorch_regularized", {"scheduler": "plateau"}),
                            ("train_pytorch_regularized", {"scheduler": "step"}),
                            ("train_pytorch_regularized", {"scheduler": "cosine"})]:
            assert json.loads(AVAILABLE_TOOLS[tool](d, **extra))["dataset"] == d


def test_parser():
    assert parse_action('Action: a\nAction Input: {"x": {"y": 1}} extra')[1] == {"x": {"y": 1}}
    assert parse_action("Action: a\nAction Input: {'x': 1}")[1] == {"x": 1}
    assert parse_action("Action: a\nAction Input: {bad}")[2]
    assert parse_action("hello")[0] is None


def test_errors_are_returned_and_corrected():
    def mismatch(**_):
        return torch.nn.Linear(4, 2)(torch.zeros(3, 5))
    out = run([act("nope"), "Action: x\nAction Input: {bad}", "no action here",
               act("feature_reduction", dataset_name="iris", n_components=99),
               act("train_pytorch_regularized", dataset_name="iris", lr=1e30),
               act("mismatch"), act("load_dataset_summary", dataset="iris"),
               act("train_pytorch_regularized", dataset_name="iris", lr=0.01),
               "Thought: ok\nFinal Answer: done"],
              tools={**AVAILABLE_TOOLS, "mismatch": mismatch})
    seen = [t["observation"] for t in out["trace"]]
    assert out["status"] == "completed" and out["failures"] == 7
    assert "does not exist" in seen[0] and "not valid JSON" in seen[1]
    assert "Invalid parameter" in seen[3] and "NaN loss" in seen[4] and "Shape mismatch" in seen[5]
    assert "Allowed arguments: dataset_name" in seen[6]


def test_answer_written_before_observation_is_dropped():
    check, _ = make_guides([("load_dataset_summary", {"dataset_name": "iris"}, None)])
    out = run([act("load_dataset_summary", dataset_name="iris") + "\nFinal Answer: invented",
               "Final Answer: real"], check_answer=check)
    assert out["answer"] == "real" and "invented" not in out["trace"][0]["llm_output"]


def test_python_style_calls_are_understood():
    text = 'load_dataset_summary("iris")\ntrain_sklearn_model("iris", "svc", test_size=0.2)'
    out = run([text, text, "Final Answer: x"])
    assert [r["tool"] for r in out["results"]] == ["load_dataset_summary", "train_sklearn_model"]


def test_repeats_rebuild_the_conversation():
    sizes = []

    def llm(messages, **_):
        sizes.append(len(messages))
        return act("load_dataset_summary", dataset_name="iris"), {}
    run_agent_loop("test", max_iterations=6, llm=llm, log=lambda *_: None)
    assert sizes == [2, 4, 6, 2, 2, 2]


def test_benchmark_checks():
    good = run(BENCH_CALLS + ["Final Answer: x"])["results"]
    assert check_benchmark(bench_answer(good), good) is None
    assert "Best for iris" in check_benchmark(bench_answer(good, iris="random_forest"), good)
    assert check_benchmark(bench_answer(good).replace("0.9533", "0.9999"), good)
    out = run(BENCH_CALLS[:5] + ["Final Answer: too early", BENCH_CALLS[5], bench_answer(good)],
              check_answer=check_benchmark, progress=benchmark_progress)
    assert out["status"] == "completed" and out["failures"] == 1


def test_wrong_conclusions_from_real_runs_are_rejected():
    """These sentences were really written by llama3.2:3b and are false or invented."""
    _, _, needed, conclude, quotes = TRACES[0]
    check, _ = make_guides(needed, conclude, quotes)
    results = run([act(t, **a) for t, a, _ in needed] + ["Final Answer: x"])["results"]
    lines = "\nHigher test_accuracy: random_forest\nHigher malignant_recall: pytorch"
    good = ("Random Forest reached 0.9561 accuracy and 0.9286 recall. PyTorch reached 0.9474 accuracy "
            "and 0.9762 recall, so I recommend PyTorch because it misses fewer cancers.")
    assert check(good + lines, results) is None
    assert "explanation is missing" in check(lines, results)
    assert "both metrics" in check("The PyTorch network outperformed the random forest model in "
                                   "both test accuracy and malignant recall." + lines, results)
    assert "0.9834" in check("PyTorch reached a test accuracy of 0.9834." + lines, results)
    assert check("Fine.\nHigher test_accuracy: pytorch\nHigher malignant_recall: pytorch", results)


def test_every_trace_can_be_finished_from_the_reminders():
    """A model that only copies the latest reminder must still finish each task."""
    endings = ["Random Forest reached 0.9561 accuracy and 0.9286 recall. PyTorch reached 0.9474 and "
               "0.9762, so I recommend PyTorch because it misses fewer cancers in screening.\n"
               "Higher test_accuracy: random_forest\nHigher malignant_recall: pytorch",
               "PCA with three components kept a mean accuracy of 0.9663, while three sequentially "
               "selected features kept only 0.9324, so PCA loses less.\nHigher cv_mean_accuracy: pca",
               "With lr 1e30 the loss became NaN because the updates diverged. I retried with a much "
               "smaller lr of 0.01 and training then converged.\nFinal test_accuracy: 0.9333"]
    tasks = [(q, *make_guides(n, c, k), e) for (_, q, n, c, k), e in zip(TRACES, endings)]
    tasks.append((PROMPT, check_benchmark, benchmark_progress, None))
    for query, check, progress, ending in tasks:
        def copycat(messages, **_):
            text = messages[-1]["content"]
            if "All results are ready" in text:
                return "Final Answer: " + ending, {}
            if "All 6 runs" in text:
                rows = re.findall(r"(iris|wine) (\w+): cv_mean_accuracy=([\d.]+), cv_std=([\d.]+\d)", text)
                return "Final Answer: " + bench_answer([{"result": dict(zip(
                    ("dataset", "model", "cv_mean_accuracy", "cv_std"), r))} for r in rows]), {}
            if "still needed:" in text:
                return text.split("still needed:")[-1].strip(), {}
            if "Still to run:" in text:
                d, a = text.split("Still to run: ")[-1].split(",")[0].strip(". ").split()
                return act("train_sklearn_model", dataset_name=d, model_type=a), {}
            return "hello", {}
        out = run_agent_loop(query, llm=copycat, check_answer=check, progress=progress,
                             max_iterations=20, log=lambda *_: None)
        assert out["status"] == "completed", query


def test_learning_rate_is_not_an_invented_number_and_nan_is_remembered():
    _, _, needed, conclude, quotes = TRACES[2]
    check, progress = make_guides(needed, conclude, quotes)
    prompts = []
    replies = iter([act("train_pytorch_regularized", dataset_name="iris", lr=1e30),
                    act("train_pytorch_regularized", dataset_name="iris", lr=0.001),
                    "Final Answer: a", "Final Answer: b",
                    "Final Answer: The loss became NaN at lr 1e30 because the updates were far too large. "
                    "I retried with lr 0.001 and training worked.\nFinal test_accuracy: 0.9"])

    def llm(messages, **_):
        prompts.append(messages)
        return next(replies), {}
    out = run_agent_loop("q", llm=llm, check_answer=check, progress=progress, log=lambda *_: None)
    assert out["status"] == "completed"
    assert len(prompts[-1]) == 2 and "NaN" in prompts[-1][1]["content"]


def test_false_sentence_in_benchmark_is_rejected():
    good = run(BENCH_CALLS + ["Final Answer: x"])["results"]
    text = bench_answer(good).replace("Variance is small.",
                                      "For Iris, Random Forest has the highest CV mean accuracy.")
    assert "false" in check_benchmark(text, good)
    assert "iris, from highest to lowest CV mean: svc 0.9600" in benchmark_progress(good)


def test_low_accuracy_recovery_counts_but_only_after_the_failure():
    """qwen2.5:7b really recovered with 0.6667 accuracy, without the 'Final Answer:' label."""
    _, _, needed, conclude, quotes = TRACES[2]
    check, progress = make_guides(needed, conclude, quotes)
    fail = act("train_pytorch_regularized", dataset_name="iris", lr=1e30)
    retry = act("train_pytorch_regularized", dataset_name="iris", lr=0.01, epochs=2, hidden_dim=4)
    accuracy = run([retry, "Final Answer: x"])["results"][0]["result"]["test_accuracy"]
    text = ("The initial call with a high learning rate of 1e30 led to a NaN loss, so the network "
            f"could not be trained. A retry with 0.01 worked.\nFinal test_accuracy: {accuracy}")
    assert accuracy < 0.8
    assert run([fail, retry, text], check_answer=check, progress=progress)["status"] == "completed"
    assert run([retry, fail, text], check_answer=check, progress=progress,
               max_iterations=3)["status"] == "max_iterations"


def test_false_sentences_from_accepted_answers_are_now_rejected():
    from react_agent import conclude_reduction, false_comparison
    assert false_comparison("The MLP also has a test accuracy of 0.9386, which is higher than the "
                            "decision tree model with a test accuracy of 0.9474.")
    assert not false_comparison("A recall of 0.9762, which outperforms the random forest with 0.9286.")
    assert "did not increase" in conclude_reduction(
        "After applying pca feature reduction, the accuracy increased to 0.9663.", [], [])


def test_iteration_limit():
    assert run(["nothing"] * 3, max_iterations=3)["status"] == "max_iterations"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
