import json
from pathlib import Path

from semantic_engine import select_semantic_parameters


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SEMANTIC_RESULTS_DIR = (
    PROJECT_DIR
    / "digital_twin"
    / "semantic_results"
)


# ============================================================
# CREATE SEMANTIC PAYLOAD
# ============================================================

def create_semantic_payload(
    dataset,
    task,
    observation
):
    """
    Select semantically relevant parameters and
    construct a reduced semantic payload.
    """

    # Get semantic parameter selection
    semantic_result = select_semantic_parameters(
        dataset=dataset,
        task=task
    )

    semantic_parameters = (
        semantic_result["semantic_parameters"]
    )

    # --------------------------------------------------------
    # Select only semantic parameters
    # --------------------------------------------------------

    semantic_data = {}

    for parameter in semantic_parameters:

        if parameter not in observation:
            raise ValueError(
                f"Parameter '{parameter}' "
                f"missing from observation"
            )

        semantic_data[parameter] = observation[
            parameter
        ]

    # --------------------------------------------------------
    # Construct semantic payload
    # --------------------------------------------------------

    payload = {
        "dataset": dataset,
        "task": task,
        "semantic_data": semantic_data
    }

    return payload


# ============================================================
# PAYLOAD SIZE ANALYSIS
# ============================================================

def calculate_payload_size(
    original_observation,
    semantic_payload
):
    """
    Compare serialized original and semantic
    payload sizes.
    """

    original_json = json.dumps(
        original_observation,
        separators=(",", ":")
    )

    semantic_json = json.dumps(
        semantic_payload,
        separators=(",", ":")
    )

    original_bytes = len(
        original_json.encode("utf-8")
    )

    semantic_bytes = len(
        semantic_json.encode("utf-8")
    )

    byte_reduction = (
        1
        - semantic_bytes / original_bytes
    ) * 100

    return {
        "original_bytes": original_bytes,
        "semantic_bytes": semantic_bytes,
        "byte_reduction_percent": round(
            byte_reduction,
            2
        )
    }


# ============================================================
# SAVE PAYLOAD
# ============================================================

def save_payload(
    dataset,
    task,
    payload,
    size_info
):

    SEMANTIC_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "payload": payload,
        "payload_analysis": size_info
    }

    filename = (
        f"{dataset.lower()}_"
        f"{task.lower()}_payload.json"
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
# DEMONSTRATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEMANTIC PAYLOAD GENERATOR")
    print("=" * 60)

    # --------------------------------------------------------
    # Example Jin observation
    # --------------------------------------------------------

    observation = {
        "WT": 22.514143,
        "pH": 6.941371,
        "DO": 6.636769,
        "CODMn": 3.663343,
        "NH3-N": 0.327283,
        "TP": 0.200769,
        "TN": 3.023986,
        "EC": 154.270427,
        "Turbidity": 83.190177
    }

    dataset = "Jin"
    task = "DO_FORECASTING"

    # Create semantic payload
    payload = create_semantic_payload(
        dataset=dataset,
        task=task,
        observation=observation
    )

    # Calculate payload size
    size_info = calculate_payload_size(
        original_observation=observation,
        semantic_payload=payload
    )

    # Save
    output_path = save_payload(
        dataset=dataset,
        task=task,
        payload=payload,
        size_info=size_info
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print()
    print(f"Dataset: {dataset}")
    print(f"Task: {task}")

    print("\nSemantic Payload:")

    print(
        json.dumps(
            payload,
            indent=4
        )
    )

    print("\nPayload Analysis:")
    print(
        f"Original payload: "
        f"{size_info['original_bytes']} bytes"
    )

    print(
        f"Semantic payload: "
        f"{size_info['semantic_bytes']} bytes"
    )

    print(
        f"Byte reduction: "
        f"{size_info['byte_reduction_percent']}%"
    )

    print(
        f"\nSaved: {output_path}"
    )