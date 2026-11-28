from pathlib import Path

"""
============================================================
AquaTwin-Secure
Adaptive Semantic Relevance Engine
============================================================

Purpose
-------
Convert static Top-k semantic communication into an
adaptive/task-aware semantic communication mechanism.

The engine considers:

1. Feature importance
2. Current-to-predicted state change
3. Environmental anomaly status
4. Security status

Normal operation:
    Select the most relevant parameters.

Anomaly operation:
    Automatically include anomalous parameters.

Security operation:
    Automatically include parameters associated with
    security alerts.

The original 9-parameter Digital Twin state is preserved.
Only the transmitted semantic payload is adapted.

============================================================
"""

import os
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TWIN_DIR = os.path.join(
    PROJECT_DIR,
    "digital_twin"
)

RESULT_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

os.makedirs(TWIN_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. PARAMETERS
# ============================================================

PARAMETERS = [
    "WT",
    "pH",
    "DO",
    "CODMn",
    "NH3-N",
    "TP",
    "TN",
    "EC",
    "Turbidity",
]


# ============================================================
# 3. FEATURE IMPORTANCE
# ============================================================

FEATURE_IMPORTANCE = {

    "Han": {

        "DO": 92.271,
        "NH3-N": 2.493,
        "pH": 1.527,
        "WT": 0.903,
        "CODMn": 0.752,
        "TN": 0.000,
        "EC": 0.000,
        "TP": 0.000,
        "Turbidity": 0.000,

    },

    "Jin": {

        "DO": 95.868,
        "WT": 0.801,
        "TN": 0.690,
        "pH": 0.636,
        "EC": 0.423,
        "NH3-N": 0.000,
        "CODMn": 0.000,
        "TP": 0.000,
        "Turbidity": 0.000,

    },

}


# ============================================================
# 4. ADAPTIVE CONFIGURATION
# ============================================================

# Number of parameters normally transmitted
BASE_K = 5

# Maximum number of parameters allowed in an adaptive
# semantic packet.
MAX_K = 9

# Weight assigned to feature importance
IMPORTANCE_WEIGHT = 0.50

# Weight assigned to state change
CHANGE_WEIGHT = 0.30

# Weight assigned to anomaly relevance
ANOMALY_WEIGHT = 0.20


# ============================================================
# 5. SAFE FLOAT
# ============================================================

def safe_float(value):

    try:

        value = float(value)

        if np.isnan(value):
            return None

        if np.isinf(value):
            return None

        return value

    except Exception:

        return None


# ============================================================
# 6. JSON CLEANING
# ============================================================

def clean_for_json(obj):

    if isinstance(obj, dict):

        return {
            str(k): clean_for_json(v)
            for k, v in obj.items()
        }

    if isinstance(obj, list):

        return [
            clean_for_json(v)
            for v in obj
        ]

    if isinstance(obj, np.integer):

        return int(obj)

    if isinstance(obj, np.floating):

        return safe_float(obj)

    if isinstance(obj, np.ndarray):

        return clean_for_json(
            obj.tolist()
        )

    return obj


# ============================================================
# 7. LOAD FORECAST
# ============================================================

def load_forecast(dataset):

    path = os.path.join(
        TWIN_DIR,
        f"{dataset.lower()}_forecast.csv"
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Forecast file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "parameter",
        "current_value",
        "predicted_value",
    ]

    missing = [
        x for x in required
        if x not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing forecast columns: {missing}"
        )

    return df


# ============================================================
# 8. EXTRACT STATE
# ============================================================

def extract_states(dataset):

    df = load_forecast(dataset)

    current = {}
    predicted = {}
    change = {}

    for parameter in PARAMETERS:

        rows = df[
            df["parameter"].astype(str)
            == parameter
        ]

        if len(rows) == 0:

            current[parameter] = None
            predicted[parameter] = None
            change[parameter] = None

            continue

        row = rows.iloc[-1]

        current_value = safe_float(
            row["current_value"]
        )

        predicted_value = safe_float(
            row["predicted_value"]
        )

        current[parameter] = current_value
        predicted[parameter] = predicted_value

        if (
            current_value is not None
            and predicted_value is not None
        ):

            change[parameter] = (
                predicted_value
                - current_value
            )

        else:

            change[parameter] = None

    timestamp = None

    if "timestamp" in df.columns:

        timestamp = str(
            df.iloc[-1]["timestamp"]
        )

    return (
        current,
        predicted,
        change,
        timestamp
    )


# ============================================================
# 9. NORMALIZED CHANGE SCORE
# ============================================================

def calculate_change_scores(
    current,
    change
):

    absolute_changes = []

    for parameter in PARAMETERS:

        value = change.get(parameter)

        if value is not None:

            absolute_changes.append(
                abs(value)
            )

    if not absolute_changes:

        return {
            p: 0.0
            for p in PARAMETERS
        }

    max_change = max(
        absolute_changes
    )

    if max_change == 0:

        return {
            p: 0.0
            for p in PARAMETERS
        }

    scores = {}

    for parameter in PARAMETERS:

        value = change.get(parameter)

        if value is None:

            scores[parameter] = 0.0

        else:

            scores[parameter] = (
                abs(value)
                /
                max_change
            )

    return scores


# ============================================================
# 10. LOAD ANOMALY INFORMATION
# ============================================================

def load_anomaly_state(dataset):

    path = os.path.join(
        TWIN_DIR,
        f"{dataset.lower()}_anomaly_results.csv"
    )

    if not os.path.exists(path):

        return {

            "status": "UNKNOWN",

            "score": None,

            "anomalous_parameters": [],

        }

    df = pd.read_csv(path)

    if len(df) == 0:

        return {

            "status": "UNKNOWN",

            "score": None,

            "anomalous_parameters": [],

        }

    row = df.iloc[-1]

    anomalous_parameters = []

    for parameter in PARAMETERS:

        candidates = [

            f"{parameter}_anomaly",

            f"{parameter}_flag",

            f"{parameter}_anomalous",

        ]

        for column in candidates:

            if column in df.columns:

                try:

                    if int(row[column]) == 1:

                        anomalous_parameters.append(
                            parameter
                        )

                except Exception:

                    pass

                break

    score = None

    for column in [

        "overall_anomaly_score",
        "anomaly_score",
        "score",

    ]:

        if column in df.columns:

            score = safe_float(
                row[column]
            )

            break

    status = "NORMAL"

    for column in [

        "severity",
        "anomaly_status",
        "status",

    ]:

        if column in df.columns:

            value = row[column]

            if pd.notna(value):

                status = str(
                    value
                ).upper()

            break

    return {

        "status":
            status,

        "score":
            score,

        "anomalous_parameters":
            anomalous_parameters,

    }


# ============================================================
# 11. LOAD SECURITY INFORMATION
# ============================================================

def load_security_state(dataset):

    path = os.path.join(
        TWIN_DIR,
        f"{dataset.lower()}_hybrid_security_results.csv"
    )

    if not os.path.exists(path):

        return {

            "decision": "UNKNOWN",

            "detector_source": "UNKNOWN",

        }

    df = pd.read_csv(path)

    if len(df) == 0:

        return {

            "decision": "UNKNOWN",

            "detector_source": "UNKNOWN",

        }

    row = df.iloc[-1]

    decision = "UNKNOWN"

    for column in [

        "combined_decision",
        "security_decision",
        "decision",

    ]:

        if column in df.columns:

            if pd.notna(row[column]):

                decision = str(
                    row[column]
                ).upper()

            break

    detector = "UNKNOWN"

    for column in [

        "detector_source",
        "detection_source",

    ]:

        if column in df.columns:

            if pd.notna(row[column]):

                detector = str(
                    row[column]
                )

            break

    return {

        "decision":
            decision,

        "detector_source":
            detector,

    }


# ============================================================
# 12. BASE FEATURE SCORE
# ============================================================

def calculate_base_scores(dataset):

    importance = (
        FEATURE_IMPORTANCE[dataset]
    )

    maximum = max(
        importance.values()
    )

    scores = {}

    for parameter in PARAMETERS:

        scores[parameter] = (
            importance.get(
                parameter,
                0.0
            )
            /
            maximum
        )

    return scores


# ============================================================
# 13. ADAPTIVE RELEVANCE SCORE
# ============================================================

def calculate_relevance_scores(
    dataset,
    change_scores,
    anomaly_state,
    security_state
):

    base_scores = (
        calculate_base_scores(
            dataset
        )
    )

    anomalous = set(
        anomaly_state[
            "anomalous_parameters"
        ]
    )

    scores = {}

    for parameter in PARAMETERS:

        importance_score = (
            base_scores[
                parameter
            ]
        )

        change_score = (
            change_scores[
                parameter
            ]
        )

        if parameter in anomalous:

            anomaly_score = 1.0

        else:

            anomaly_score = 0.0

        score = (

            IMPORTANCE_WEIGHT
            *
            importance_score

            +

            CHANGE_WEIGHT
            *
            change_score

            +

            ANOMALY_WEIGHT
            *
            anomaly_score

        )

        scores[parameter] = score

    # --------------------------------------------------------
    # Security override
    # --------------------------------------------------------
    #
    # If the security layer rejects the current state,
    # increase the relevance of all available parameters.
    #
    # This keeps the semantic layer conservative during
    # security events.
    # --------------------------------------------------------

    if (
        security_state["decision"]
        == "REJECT"
    ):

        for parameter in PARAMETERS:

            scores[parameter] += 0.25

    return scores


# ============================================================
# 14. SELECT ADAPTIVE PARAMETERS
# ============================================================

def select_adaptive_parameters(
    relevance_scores,
    anomaly_state,
    security_state
):

    ranking = sorted(
        PARAMETERS,
        key=lambda p:
        relevance_scores[p],
        reverse=True
    )

    selected = ranking[
        :BASE_K
    ]

    # --------------------------------------------------------
    # Anomaly override
    # --------------------------------------------------------

    for parameter in (
        anomaly_state[
            "anomalous_parameters"
        ]
    ):

        if parameter not in selected:

            selected.append(
                parameter
            )

    # --------------------------------------------------------
    # Security override
    # --------------------------------------------------------
    #
    # For now, security rejection causes a full semantic
    # transmission. This is intentionally conservative.
    # --------------------------------------------------------

    if (
        security_state["decision"]
        == "REJECT"
    ):

        selected = list(
            PARAMETERS
        )

    # --------------------------------------------------------
    # Maximum packet size
    # --------------------------------------------------------

    selected = selected[
        :MAX_K
    ]

    return selected


# ============================================================
# 15. PAYLOAD
# ============================================================

def create_payload(
    selected,
    current,
    predicted,
    change
):

    payload = {}

    for parameter in selected:

        payload[parameter] = {

            "current":
                current.get(
                    parameter
                ),

            "predicted":
                predicted.get(
                    parameter
                ),

            "change":
                safe_float(
                    change.get(
                        parameter
                    )
                ),

        }

    return payload


# ============================================================
# 16. BUILD ADAPTIVE TWIN
# ============================================================

def build_adaptive_twin(dataset):

    (
        current,
        predicted,
        change,
        timestamp
    ) = extract_states(
        dataset
    )

    change_scores = (
        calculate_change_scores(
            current,
            change
        )
    )

    anomaly_state = (
        load_anomaly_state(
            dataset
        )
    )

    security_state = (
        load_security_state(
            dataset
        )
    )

    relevance_scores = (
        calculate_relevance_scores(
            dataset,
            change_scores,
            anomaly_state,
            security_state
        )
    )

    selected = (
        select_adaptive_parameters(
            relevance_scores,
            anomaly_state,
            security_state
        )
    )

    payload = create_payload(
        selected,
        current,
        predicted,
        change
    )

    reduction = (

        (
            len(PARAMETERS)
            - len(selected)
        )
        /
        len(PARAMETERS)
        *
        100.0

    )

    if security_state["decision"] == "REJECT":

        mode = "SECURITY"

    elif anomaly_state[
        "anomalous_parameters"
    ]:

        mode = "ANOMALY"

    else:

        mode = "NORMAL"

    result = {

        "system": {

            "name":
                "AquaTwin-Secure",

            "module":
                "Adaptive Semantic Relevance Engine",

            "version":
                "1.0",

        },

        "dataset":
            dataset,

        "timestamp":
            timestamp,

        "mode":
            mode,

        "full_state":
            current,

        "predicted_state":
            predicted,

        "state_change":
            change,

        "change_scores":
            change_scores,

        "relevance_scores":
            relevance_scores,

        "anomaly_state":
            anomaly_state,

        "security_state":
            security_state,

        "adaptive_semantic_selection": {

            "base_k":
                BASE_K,

            "selected_parameters":
                selected,

            "transmitted_count":
                len(selected),

            "total_parameters":
                len(PARAMETERS),

            "payload_reduction_percent":
                round(
                    reduction,
                    2
                ),

        },

        "semantic_payload":
            payload,

    }

    return clean_for_json(
        result
    )


# ============================================================
# 17. SAVE RESULT
# ============================================================

def save_adaptive_twin(dataset):

    result = build_adaptive_twin(
        dataset
    )

    path = os.path.join(
        TWIN_DIR,
        f"{dataset.lower()}_adaptive_semantic_twin.json"
    )

    with open(
        path,
        "w"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    return path, result


# ============================================================
# 18. PRINT RESULT
# ============================================================

def print_result(
    dataset,
    result
):

    selection = (
        result[
            "adaptive_semantic_selection"
        ]
    )

    print("\n")
    print("=" * 80)

    print(
        f"ADAPTIVE SEMANTIC TWIN - "
        f"{dataset.upper()} RIVER"
    )

    print("=" * 80)

    print(
        f"\nMode: "
        f"{result['mode']}"
    )

    print(
        "\nRelevance ranking:"
    )

    ranking = sorted(
        result[
            "relevance_scores"
        ].items(),
        key=lambda x:
        x[1],
        reverse=True
    )

    for rank, (
        parameter,
        score
    ) in enumerate(
        ranking,
        start=1
    ):

        print(
            f"  {rank}. "
            f"{parameter:10s} "
            f"{score:.4f}"
        )

    print(
        "\nSelected parameters:"
    )

    print(
        "  "
        +
        ", ".join(
            selection[
                "selected_parameters"
            ]
        )
    )

    print(
        "\nTransmission:"
    )

    print(
        f"  "
        f"{selection['transmitted_count']}"
        f"/"
        f"{selection['total_parameters']}"
        f" parameters"
    )

    print(
        f"  Payload reduction: "
        f"{selection['payload_reduction_percent']:.2f}%"
    )

    print(
        "\nAnomalous parameters:"
    )

    print(
        "  "
        +
        str(
            result[
                "anomaly_state"
            ][
                "anomalous_parameters"
            ]
        )
    )

    print(
        "\nSecurity decision:"
    )

    print(
        "  "
        +
        str(
            result[
                "security_state"
            ][
                "decision"
            ]
        )
    )

    print(
        "\nSemantic payload:"
    )

    for parameter, values in (
        result[
            "semantic_payload"
        ].items()
    ):

        print(
            f"  {parameter:10s} | "
            f"Current = "
            f"{values['current']} | "
            f"Predicted = "
            f"{values['predicted']} | "
            f"Change = "
            f"{values['change']}"
        )

    print("=" * 80)


# ============================================================
# 19. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 80)

    print(
        "AquaTwin-Secure"
    )

    print(
        "Adaptive Semantic Relevance Engine"
    )

    print("=" * 80)

    for dataset in [
        "Han",
        "Jin"
    ]:

        try:

            path, result = (
                save_adaptive_twin(
                    dataset
                )
            )

            print_result(
                dataset,
                result
            )

            print(
                f"\nSaved: {path}"
            )

        except Exception as error:

            print(
                f"\n[ERROR] "
                f"{dataset}: "
                f"{error}"
            )

    print("\n")
    print("=" * 80)

    print(
        "ADAPTIVE SEMANTIC ENGINE COMPLETE"
    )

    print("=" * 80)


# ============================================================
# 20. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()

