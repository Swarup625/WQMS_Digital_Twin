import json
import struct
from pathlib import Path

from semantic_engine import select_semantic_parameters
from semantic_encoder import (
    PARAMETER_IDS,
    encode_semantic_data,
    decode_semantic_data
)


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
# FULL 9-PARAMETER BINARY ENCODER
# ============================================================

def encode_full_observation(observation):
    """
    Encode all nine water-quality parameters using
    the same binary representation as the semantic encoder.
    """

    parameters = [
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

    encoded = bytearray()

    # Number of parameters
    encoded.append(len(parameters))

    # Parameter IDs
    for parameter in parameters:
        encoded.append(
            PARAMETER_IDS[parameter]
        )

    # Parameter values
    for parameter in parameters:

        value = float(
            observation[parameter]
        )

        encoded.extend(
            struct.pack("<f", value)
        )

    return bytes(encoded)


# ============================================================
# COMPARE FULL VS SEMANTIC
# ============================================================

def compare_transmission(
    dataset,
    task,
    observation
):

    # --------------------------------------------------------
    # Get semantic selection
    # --------------------------------------------------------

    semantic_result = (
        select_semantic_parameters(
            dataset=dataset,
            task=task
        )
    )

    semantic_parameters = (
        semantic_result[
            "semantic_parameters"
        ]
    )

    # --------------------------------------------------------
    # Full transmission
    # --------------------------------------------------------

    full_payload = encode_full_observation(
        observation
    )

    # --------------------------------------------------------
    # Semantic transmission
    # --------------------------------------------------------

    semantic_encoded = encode_semantic_data(
        dataset=dataset,
        task=task,
        observation=observation
    )

    semantic_payload = (
        semantic_encoded[
            "encoded_payload"
        ]
    )

    # --------------------------------------------------------
    # Size calculations
    # --------------------------------------------------------

    full_bytes = len(full_payload)
    semantic_bytes = len(
        semantic_payload
    )

    bytes_saved = (
        full_bytes
        - semantic_bytes
    )

    byte_reduction = (
        1
        - semantic_bytes / full_bytes
    ) * 100

    parameter_reduction = (
        1
        - len(semantic_parameters)
        / len(observation)
    ) * 100

    # --------------------------------------------------------
    # Decode semantic payload
    # --------------------------------------------------------

    decoded = decode_semantic_data(
        semantic_payload
    )

    # --------------------------------------------------------
    # Reconstruction verification
    # --------------------------------------------------------

    reconstruction = {}

    for parameter in semantic_parameters:

        original_value = float(
            observation[parameter]
        )

        decoded_value = float(
            decoded[parameter]
        )

        reconstruction[
            parameter
        ] = {
            "original": original_value,
            "decoded": decoded_value,
            "error": abs(
                original_value
                - decoded_value
            ),
            "correct": (
                abs(
                    original_value
                    - decoded_value
                ) < 1e-5
            )
        }

    return {
        "dataset": dataset,
        "task": task,

        "full_transmission": {
            "parameters": len(
                observation
            ),
            "payload_bytes": full_bytes
        },

        "semantic_transmission": {
            "parameters": len(
                semantic_parameters
            ),
            "semantic_parameters":
                semantic_parameters,
            "payload_bytes":
                semantic_bytes
        },

        "comparison": {
            "parameters_reduced":
                parameter_reduction,
            "bytes_saved":
                bytes_saved,
            "byte_reduction_percent":
                round(
                    byte_reduction,
                    2
                )
        },

        "reconstruction": reconstruction
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_comparison(result):

    SEMANTIC_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{result['dataset'].lower()}_"
        f"{result['task'].lower()}_"
        f"comparison.json"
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
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEMANTIC COMMUNICATION COMPARISON")
    print("=" * 60)

    # --------------------------------------------------------
    # Same Jin observation used in previous experiment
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

    # --------------------------------------------------------
    # Run comparison
    # --------------------------------------------------------

    result = compare_transmission(
        dataset=dataset,
        task=task,
        observation=observation
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print()
    print(f"Dataset: {dataset}")
    print(f"Task: {task}")

    print("\nFULL TRANSMISSION")
    print(
        f"Parameters: "
        f"{result['full_transmission']['parameters']}/9"
    )
    print(
        f"Payload: "
        f"{result['full_transmission']['payload_bytes']} bytes"
    )

    print("\nSEMANTIC TRANSMISSION")
    print(
        f"Parameters: "
        f"{result['semantic_transmission']['parameters']}/9"
    )
    print(
        "Semantic Parameters: "
        + ", ".join(
            result[
                "semantic_transmission"
            ]["semantic_parameters"]
        )
    )
    print(
        f"Payload: "
        f"{result['semantic_transmission']['payload_bytes']} bytes"
    )

    print("\nCOMPARISON")

    print(
        f"Parameters reduced: "
        f"{result['comparison']['parameters_reduced']:.2f}%"
    )

    print(
        f"Bytes saved: "
        f"{result['comparison']['bytes_saved']} bytes"
    )

    print(
        f"Byte reduction: "
        f"{result['comparison']['byte_reduction_percent']:.2f}%"
    )

    print("\nRECONSTRUCTION")

    for parameter, info in (
        result["reconstruction"].items()
    ):

        status = (
            "✓"
            if info["correct"]
            else "✗"
        )

        print(
            f"{parameter:<10} "
            f"{status} "
            f"(error: {info['error']:.8f})"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_path = save_comparison(
        result
    )

    print(
        f"\nSaved: {output_path}"
    )