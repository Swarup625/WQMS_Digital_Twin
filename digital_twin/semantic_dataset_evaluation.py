import json
import struct
from pathlib import Path

import pandas as pd

from semantic_engine import select_semantic_parameters
from semantic_encoder import (
    PARAMETER_IDS,
    encode_semantic_data
)


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"

RESULTS_DIR = (
    PROJECT_DIR
    / "digital_twin"
    / "semantic_results"
)

HAN_DATA = DATA_DIR / "Han_River_processed.csv"
JIN_DATA = DATA_DIR / "Jin_River_processed.csv"


PARAMETERS = [
    "WT",
    "pH",
    "DO",
    "CODMn",
    "NH3-N",
    "TP",
    "TN",
    "EC",
    "Turbidity"
]


# ============================================================
# FULL PAYLOAD ENCODER
# ============================================================

def encode_full_observation(observation):

    encoded = bytearray()

    encoded.append(len(PARAMETERS))

    for parameter in PARAMETERS:
        encoded.append(PARAMETER_IDS[parameter])

    for parameter in PARAMETERS:
        encoded.extend(
            struct.pack(
                "<f",
                float(observation[parameter])
            )
        )

    return bytes(encoded)


# ============================================================
# EVALUATE DATASET
# ============================================================

def evaluate_dataset(dataset_name, data_path, task):

    print()
    print("-" * 60)
    print(f"Evaluating {dataset_name}")
    print("-" * 60)

    df = pd.read_csv(data_path)

    # Keep only required parameters
    df = df[PARAMETERS].copy()

    original_rows = len(df)

    # Remove invalid observations
    df = df.dropna()

    valid_rows = len(df)
    skipped_rows = original_rows - valid_rows

    print(f"Original rows: {original_rows}")
    print(f"Valid rows: {valid_rows}")
    print(f"Skipped rows: {skipped_rows}")

    # --------------------------------------------------------
    # Semantic selection
    # --------------------------------------------------------

    semantic_result = select_semantic_parameters(
        dataset=dataset_name,
        task=task
    )

    semantic_parameters = (
        semantic_result[
            "semantic_parameters"
        ]
    )

    print(
        "Semantic parameters: "
        + ", ".join(semantic_parameters)
    )

    # --------------------------------------------------------
    # Evaluate every observation
    # --------------------------------------------------------

    full_sizes = []
    semantic_sizes = []

    for _, row in df.iterrows():

        observation = {
            parameter: float(row[parameter])
            for parameter in PARAMETERS
        }

        # Full payload
        full_payload = encode_full_observation(
            observation
        )

        # Semantic payload
        semantic_payload = encode_semantic_data(
            dataset=dataset_name,
            task=task,
            observation=observation
        )["encoded_payload"]

        full_sizes.append(
            len(full_payload)
        )

        semantic_sizes.append(
            len(semantic_payload)
        )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    full_size = sum(full_sizes) / len(full_sizes)
    semantic_size = (
        sum(semantic_sizes)
        / len(semantic_sizes)
    )

    bytes_saved = (
        full_size
        - semantic_size
    )

    byte_reduction = (
        1
        - semantic_size / full_size
    ) * 100

    parameter_reduction = (
        1
        - len(semantic_parameters)
        / len(PARAMETERS)
    ) * 100

    result = {
        "dataset": dataset_name,
        "task": task,

        "original_rows": original_rows,
        "valid_rows": valid_rows,
        "skipped_rows": skipped_rows,

        "total_parameters": len(PARAMETERS),
        "semantic_parameters":
            len(semantic_parameters),

        "semantic_parameter_names":
            semantic_parameters,

        "parameter_reduction_percent":
            round(parameter_reduction, 2),

        "average_full_payload_bytes":
            round(full_size, 2),

        "average_semantic_payload_bytes":
            round(semantic_size, 2),

        "average_bytes_saved":
            round(bytes_saved, 2),

        "average_byte_reduction_percent":
            round(byte_reduction, 2)
    }

    return result


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULTS_DIR
        / "semantic_dataset_evaluation.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    return output_path


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEMANTIC DATASET-LEVEL EVALUATION")
    print("=" * 60)

    task = "DO_FORECASTING"

    results = []

    # --------------------------------------------------------
    # Han
    # --------------------------------------------------------

    han_result = evaluate_dataset(
        dataset_name="Han",
        data_path=HAN_DATA,
        task=task
    )

    results.append(han_result)

    # --------------------------------------------------------
    # Jin
    # --------------------------------------------------------

    jin_result = evaluate_dataset(
        dataset_name="Jin",
        data_path=JIN_DATA,
        task=task
    )

    results.append(jin_result)

    # --------------------------------------------------------
    # Display summary
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("FINAL DATASET-LEVEL RESULTS")
    print("=" * 60)

    for result in results:

        print()
        print(f"Dataset: {result['dataset']}")
        print(f"Task: {result['task']}")

        print(
            f"Valid observations: "
            f"{result['valid_rows']}"
        )

        print(
            f"Semantic parameters: "
            f"{result['semantic_parameters']}/"
            f"{result['total_parameters']}"
        )

        print(
            f"Parameter reduction: "
            f"{result['parameter_reduction_percent']}%"
        )

        print(
            f"Average full payload: "
            f"{result['average_full_payload_bytes']} bytes"
        )

        print(
            f"Average semantic payload: "
            f"{result['average_semantic_payload_bytes']} bytes"
        )

        print(
            f"Average bytes saved: "
            f"{result['average_bytes_saved']} bytes"
        )

        print(
            f"Average byte reduction: "
            f"{result['average_byte_reduction_percent']}%"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_path = save_results(results)

    print()
    print(f"Saved: {output_path}")