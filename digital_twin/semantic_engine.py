import json
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SEMANTIC_CONFIG = (
    PROJECT_DIR
    / "digital_twin"
    / "semantic_config.json"
)

SEMANTIC_RESULTS_DIR = (
    PROJECT_DIR
    / "digital_twin"
    / "semantic_results"
)


# ============================================================
# LOAD SEMANTIC KNOWLEDGE BASE
# ============================================================

def load_config():
    with open(SEMANTIC_CONFIG, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# SEMANTIC PARAMETER SELECTION
# ============================================================

def select_semantic_parameters(dataset, task):

    config = load_config()

    # Check dataset
    if dataset not in config["datasets"]:
        raise ValueError(
            f"Unknown dataset: {dataset}"
        )

    # Get dataset-specific semantic ranking
    ranking = config["datasets"][dataset]["ranking"]

    # Get task definition
    task_config = config["tasks"].get(task)

    if task_config is None:
        raise ValueError(
            f"Unknown semantic task: {task}"
        )

    # Determine selection method
    selection_method = task_config["selection_method"]

    # --------------------------------------------------------
    # Select semantic parameters
    # --------------------------------------------------------

    if selection_method == "all":

        selected = ranking.copy()

    elif selection_method == "ranked_top_k":

        k = task_config["k"]

        selected = ranking[:k]

    else:

        raise ValueError(
            f"Unknown selection method: "
            f"{selection_method}"
        )

    # --------------------------------------------------------
    # Calculate feature reduction
    # --------------------------------------------------------

    total_parameters = len(ranking)
    selected_parameters = len(selected)

    feature_reduction = (
        1
        - selected_parameters / total_parameters
    ) * 100

    # --------------------------------------------------------
    # Create semantic result
    # --------------------------------------------------------

    result = {
        "dataset": dataset,
        "task": task,
        "task_description": task_config["description"],
        "semantic_parameters": selected,
        "total_parameters": total_parameters,
        "selected_parameters": selected_parameters,
        "feature_reduction_percent": round(
            feature_reduction,
            2
        )
    }

    return result


# ============================================================
# SAVE SEMANTIC RESULT
# ============================================================

def save_result(result):

    SEMANTIC_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{result['dataset'].lower()}_"
        f"{result['task'].lower()}_semantic.json"
    )

    output_path = (
        SEMANTIC_RESULTS_DIR
        / filename
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    return output_path


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(result, output_path):

    print()
    print(f"Dataset: {result['dataset']}")
    print(f"Task: {result['task']}")
    print(
        f"Description: "
        f"{result['task_description']}"
    )

    print(
        "Semantic Parameters: "
        + ", ".join(
            result["semantic_parameters"]
        )
    )

    print(
        f"Selected: "
        f"{result['selected_parameters']}/"
        f"{result['total_parameters']}"
    )

    print(
        f"Feature Reduction: "
        f"{result['feature_reduction_percent']}%"
    )

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEMANTIC WATER QUALITY FRAMEWORK")
    print("=" * 60)

    # --------------------------------------------------------
    # Current demonstration task
    # --------------------------------------------------------

    task = "DO_FORECASTING"

    # Run for both datasets
    for dataset in ["Han", "Jin"]:

        result = select_semantic_parameters(
            dataset=dataset,
            task=task
        )

        output_path = save_result(result)

        display_result(
            result,
            output_path
        )