import json
import struct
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
# PARAMETER ID MAPPING
# ============================================================

PARAMETER_IDS = {
    "WT": 1,
    "pH": 2,
    "DO": 3,
    "CODMn": 4,
    "NH3-N": 5,
    "TP": 6,
    "TN": 7,
    "EC": 8,
    "Turbidity": 9
}


# ============================================================
# SEMANTIC ENCODER
# ============================================================

def encode_semantic_data(
    dataset,
    task,
    observation
):
    """
    Select semantic parameters and encode them
    into a compact binary representation.
    """

    # Get semantic parameters from the knowledge base
    semantic_result = select_semantic_parameters(
        dataset=dataset,
        task=task
    )

    semantic_parameters = (
        semantic_result["semantic_parameters"]
    )

    # --------------------------------------------------------
    # Validate parameters
    # --------------------------------------------------------

    for parameter in semantic_parameters:

        if parameter not in observation:
            raise ValueError(
                f"Parameter '{parameter}' "
                f"missing from observation"
            )

    # --------------------------------------------------------
    # Parameter IDs
    # --------------------------------------------------------

    parameter_ids = [
        PARAMETER_IDS[p]
        for p in semantic_parameters
    ]

    # --------------------------------------------------------
    # Binary encoding
    #
    # Format:
    #
    # [number of parameters]
    # [parameter ID 1]
    # [parameter ID 2]
    # ...
    # [value 1]
    # [value 2]
    # ...
    #
    # Parameter IDs -> unsigned bytes
    # Values        -> 32-bit floating point
    # --------------------------------------------------------

    encoded = bytearray()

    # Number of semantic parameters
    encoded.append(len(parameter_ids))

    # Parameter IDs
    for parameter_id in parameter_ids:
        encoded.append(parameter_id)

    # Parameter values
    for parameter in semantic_parameters:

        value = float(observation[parameter])

        encoded.extend(
            struct.pack(
                "<f",
                value
            )
        )

    return {
        "dataset": dataset,
        "task": task,
        "semantic_parameters": semantic_parameters,
        "parameter_ids": parameter_ids,
        "encoded_payload": bytes(encoded)
    }


# ============================================================
# DECODE SEMANTIC PAYLOAD
# ============================================================

def decode_semantic_data(encoded_payload):

    data = bytes(encoded_payload)

    # --------------------------------------------------------
    # Reverse parameter mapping
    # --------------------------------------------------------

    ID_TO_PARAMETER = {
        value: key
        for key, value in PARAMETER_IDS.items()
    }

    # Number of parameters
    count = data[0]

    # Parameter IDs
    parameter_ids = list(
        data[1:1 + count]
    )

    # Start of values
    value_start = 1 + count

    values = {}

    # Each value = 4 bytes
    for index, parameter_id in enumerate(
        parameter_ids
    ):

        start = value_start + (
            index * 4
        )

        end = start + 4

        value = struct.unpack(
            "<f",
            data[start:end]
        )[0]

        parameter = ID_TO_PARAMETER[
            parameter_id
        ]

        values[parameter] = value

    return values


# ============================================================
# DEMONSTRATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SEMANTIC COMPACT ENCODER")
    print("=" * 60)

    # --------------------------------------------------------
    # Example observation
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
    # Encode
    # --------------------------------------------------------

    encoded = encode_semantic_data(
        dataset=dataset,
        task=task,
        observation=observation
    )

    payload = encoded["encoded_payload"]

    print()
    print(f"Dataset: {dataset}")
    print(f"Task: {task}")

    print(
        "\nSemantic Parameters:"
    )

    print(
        ", ".join(
            encoded["semantic_parameters"]
        )
    )

    print(
        "\nParameter IDs:"
    )

    print(
        encoded["parameter_ids"]
    )

    print(
        "\nEncoded Payload:"
    )

    print(
        payload.hex()
    )

    print(
        f"\nEncoded Payload Size: "
        f"{len(payload)} bytes"
    )

    # --------------------------------------------------------
    # Decode
    # --------------------------------------------------------

    decoded = decode_semantic_data(
        payload
    )

    print(
        "\nDecoded Semantic Data:"
    )

    print(
        json.dumps(
            decoded,
            indent=4
        )
    )

    # --------------------------------------------------------
    # Save demonstration result
    # --------------------------------------------------------

    SEMANTIC_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {
        "dataset": dataset,
        "task": task,
        "semantic_parameters":
            encoded["semantic_parameters"],
        "parameter_ids":
            encoded["parameter_ids"],
        "encoded_payload_hex":
            payload.hex(),
        "encoded_payload_bytes":
            len(payload),
        "decoded_data":
            decoded
    }

    output_path = (
        SEMANTIC_RESULTS_DIR
        / "jin_do_forecasting_encoded.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=4
        )

    print(
        f"\nSaved: {output_path}"
    )