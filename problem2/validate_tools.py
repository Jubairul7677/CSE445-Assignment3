"""Run each tool directly (no LLM) and save the results used in the report."""
import json
from pathlib import Path

from ml_tools import AVAILABLE_TOOLS, DATASETS

CALLS = [("load_dataset_summary", {}),
         ("train_sklearn_model", {"model_type": "random_forest"}),
         ("train_pytorch_mlp", {}),
         ("hyperparameter_tuning", {"model_type": "svc"}),
         ("hyperparameter_tuning", {"model_type": "decision_tree"}),
         ("feature_reduction", {"method": "pca", "n_components": 3}),
         ("feature_reduction", {"method": "sequential", "n_components": 3}),
         ("train_pytorch_regularized", {})]

if __name__ == "__main__":
    out = []
    for dataset in DATASETS:
        for tool, args in CALLS:
            result = json.loads(AVAILABLE_TOOLS[tool](dataset, **args))
            out.append({"tool": tool, "args": args, "result": result})
            print(tool, args, "->", json.dumps(result))
    Path(__file__).with_name("tool_results.json").write_text(json.dumps(out, indent=2))
