from pathlib import Path

"""
============================================================
AquaTwin-Secure
Semantic Digital Twin Layer
============================================================

Project:
    WQMS Dgital Twin

Purpose:
    Integrate:

        Digital Twin current state
        Forecasted next state
        Semantic feature selection
        Anomaly detection
        Hybrid security

Semantic configurations:

    All-9
    Top-7
    Top-5
    Top-3
    DO-only

Available parameters:

    WT
    pH
    DO
    CODMn
    NH3-N
    TP
    TN
    EC
    Turbidity

============================================================
"""

import os
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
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
# 4. STATIC SEMANTIC CONFIGURATIONS
# ============================================================

SEMANTIC_CONFIGURATIONS = {

    "All-9": 9,
    "Top-7": 7,
    "Top-5": 5,
    "Top-3": 3,
    "DO-only": 1,

}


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
            str(key): clean_for_json(value)
            for key, value in obj.items()
        }

    if isinstance(obj, list):

        return [
            clean_for_json(value)
            for value in obj
        ]

    if isinstance(obj, np.ndarray):

        return clean_for_json(
            obj.tolist()
        )

    if isinstance(obj, np.integer):

        return int(obj)

    if isinstance(obj, np.floating):

        return safe_float(obj)

    return obj


# ============================================================
# 7. FEATURE RANKING
# ============================================================

def get_feature_ranking(dataset):

    if dataset not in FEATURE_IMPORTANCE:

        raise ValueError(
            f"Unknown dataset: {dataset}"
        )

    ranking = sorted(
        PARAMETERS,
        key=lambda parameter:
        FEATURE_IMPORTANCE[dataset].get(
            parameter,
            0.0
        ),
        reverse=True
    )

    return ranking


# ============================================================
# 8. SELECT PARAMETERS
# ============================================================

def select_parameters(
    dataset,
    configuration
):

    if configuration not in SEMANTIC_CONFIGURATIONS:

        raise ValueError(
            f"Unknown semantic configuration: "
            f"{configuration}"
        )

    if configuration == "DO-only":

        return ["DO"]

    ranking = get_feature_ranking(
        dataset
    )

    k = SEMANTIC_CONFIGURATIONS[
        configuration
    ]

    return ranking[:k]


# ============================================================
# 9. PAYLOAD REDUCTION
# ============================================================

def calculate_payload_reduction(
    number_of_parameters
):

    reduction = (
        (
            len(PARAMETERS)
            - number_of_parameters
        )
        /
        len(PARAMETERS)
        *
        100.0
    )

    return round(
        reduction,
        2
    )


# ============================================================
# 10. LOAD FORECAST
# ============================================================

def load_forecast(dataset):

    filename = (
        f"{dataset.lower()}_forecast.csv"
    )

    filepath = os.path.join(
        TWIN_DIR,
        filename
    )

    if not os.path.exists(filepath):

        raise FileNotFoundError(
            f"Forecast file not found:\n"
            f"{filepath}"
        )

    df = pd.read_csv(
        filepath
    )

    required_columns = [
        "parameter",
        "current_value",
        "predicted_value",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing forecast columns: "
            f"{missing}"
        )

    return df


# ============================================================
# 11. CURRENT STATE
# ============================================================

def extract_current_state(dataset):

    df = load_forecast(
        dataset
    )

    current_state = {}

    for parameter in PARAMETERS:

        rows = df[
            df["parameter"].astype(str)
            == parameter
        ]

        if len(rows) == 0:

            current_state[
                parameter
            ] = None

        else:

            current_state[
                parameter
            ] = safe_float(
                rows.iloc[-1][
                    "current_value"
                ]
            )

    return current_state


# ============================================================
# 12. PREDICTED STATE
# ============================================================

def extract_predicted_state(dataset):

    df = load_forecast(
        dataset
    )

    predicted_state = {}

    for parameter in PARAMETERS:

        rows = df[
            df["parameter"].astype(str)
            == parameter
        ]

        if len(rows) == 0:

            predicted_state[
                parameter
            ] = None

        else:

            predicted_state[
                parameter
            ] = safe_float(
                rows.iloc[-1][
                    "predicted_value"
                ]
            )

    return predicted_state


# ============================================================
# 13. TIMESTAMP
# ============================================================

def extract_timestamp(dataset):

    df = load_forecast(
        dataset
    )

    if "timestamp" not in df.columns:

        return None

    value = df.iloc[-1]["timestamp"]

    if pd.isna(value):

        return None

    return str(value)


# ============================================================
# 14. ANOMALY STATE
# ============================================================

def load_anomaly_state(dataset):

    filename = (
        f"{dataset.lower()}_anomaly_results.csv"
    )

    filepath = os.path.join(
        TWIN_DIR,
        filename
    )

    if not os.path.exists(filepath):

        return {
            "status": "UNKNOWN",
            "score": None,
            "anomalous_parameters": [],
        }

    df = pd.read_csv(
        filepath
    )

    if len(df) == 0:

        return {
            "status": "UNKNOWN",
            "score": None,
            "anomalous_parameters": [],
        }

    latest = df.iloc[-1]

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

                    if int(
                        latest[column]
                    ) == 1:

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
                latest[column]
            )

            break

    status = None

    for column in [

        "severity",
        "anomaly_status",
        "status",

    ]:

        if column in df.columns:

            value = latest[column]

            if pd.notna(value):

                status = str(
                    value
                ).upper()

            break

    if status is None:

        if anomalous_parameters:

            status = "ANOMALY"

        else:

            status = "NORMAL"

    return {

        "status": status,

        "score": score,

        "anomalous_parameters":
            anomalous_parameters,

    }


# ============================================================
# 15. SECURITY STATE
# ============================================================

def load_security_state(dataset):

    filename = (
        f"{dataset.lower()}_hybrid_security_results.csv"
    )

    filepath = os.path.join(
        TWIN_DIR,
        filename
    )

    if not os.path.exists(filepath):

        return {

            "decision": "UNKNOWN",

            "detector_source": "UNKNOWN",

            "isolation_forest_flag": None,

            "temporal_gru_flag": None,

        }

    df = pd.read_csv(
        filepath
    )

    if len(df) == 0:

        return {

            "decision": "UNKNOWN",

            "detector_source": "UNKNOWN",

            "isolation_forest_flag": None,

            "temporal_gru_flag": None,

        }

    latest = df.iloc[-1]

    decision = "UNKNOWN"

    for column in [

        "combined_decision",
        "security_decision",
        "decision",

    ]:

        if column in df.columns:

            value = latest[column]

            if pd.notna(value):

                decision = str(
                    value
                ).upper()

            break

    detector_source = "UNKNOWN"

    for column in [

        "detector_source",
        "detection_source",

    ]:

        if column in df.columns:

            value = latest[column]

            if pd.notna(value):

                detector_source = str(
                    value
                )

            break

    isolation_flag = None

    for column in [

        "isolation_forest_flag",
        "if_flag",
        "if_anomaly",

    ]:

        if column in df.columns:

            try:

                isolation_flag = int(
                    latest[column]
                )

            except Exception:

                pass

            break

    temporal_flag = None

    for column in [

        "temporal_gru_flag",
        "gru_flag",
        "gru_anomaly",

    ]:

        if column in df.columns:

            try:

                temporal_flag = int(
                    latest[column]
                )

            except Exception:

                pass

            break

    return {

        "decision":
            decision,

        "detector_source":
            detector_source,

        "isolation_forest_flag":
            isolation_flag,

        "temporal_gru_flag":
            temporal_flag,

    }


# ============================================================
# 16. SEMANTIC PAYLOAD
# ============================================================

def build_semantic_payload(
    selected_parameters,
    current_state,
    predicted_state
):

    payload = {}

    for parameter in selected_parameters:

        current = current_state.get(
            parameter
        )

        predicted = predicted_state.get(
            parameter
        )

        if (
            current is not None
            and predicted is not None
        ):

            difference = (
                predicted
                - current
            )

        else:

            difference = None

        payload[parameter] = {

            "current":
                current,

            "predicted":
                predicted,

            "change":
                safe_float(
                    difference
                ),

        }

    return payload


# ============================================================
# 17. BUILD SEMANTIC TWIN
# ============================================================

def build_semantic_twin(
    dataset,
    configuration
):

    current_state = (
        extract_current_state(
            dataset
        )
    )

    predicted_state = (
        extract_predicted_state(
            dataset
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

    ranking = get_feature_ranking(
        dataset
    )

    selected_parameters = (
        select_parameters(
            dataset,
            configuration
        )
    )

    semantic_payload = (
        build_semantic_payload(
            selected_parameters,
            current_state,
            predicted_state
        )
    )

    reduction = (
        calculate_payload_reduction(
            len(selected_parameters)
        )
    )

    timestamp = extract_timestamp(
        dataset
    )

    security_decision = (
        security_state[
            "decision"
        ]
    )

    anomaly_status = (
        anomaly_state[
            "status"
        ]
    )

    if security_decision == "REJECT":

        twin_status = (
            "SECURITY_REJECTED"
        )

    elif "ANOMALY" in anomaly_status:

        twin_status = (
            "ANOMALOUS"
        )

    else:

        twin_status = (
            "SYNCHRONIZED"
        )

    semantic_twin = {

        "system": {

            "name":
                "AquaTwin-Secure",

            "module":
                "Semantic Digital Twin",

            "version":
                "1.0",

        },

        "dataset":
            dataset,

        "timestamp":
            timestamp,

        "semantic_layer": {

            "task":
                "Water Quality Forecasting",

            "feature_ranking":
                ranking,

            "semantic_configuration":
                configuration,

            "selected_parameters":
                selected_parameters,

            "total_parameters":
                len(PARAMETERS),

            "transmitted_parameters":
                len(selected_parameters),

            "payload_reduction_percent":
                reduction,

        },

        "current_state":
            current_state,

        "predicted_state":
            predicted_state,

        "semantic_payload":
            semantic_payload,

        "anomaly_state":
            anomaly_state,

        "security_state":
            security_state,

        "decision": {

            "anomaly_status":
                anomaly_status,

            "security_status":
                security_decision,

            "twin_status":
                twin_status,

        },

    }

    return clean_for_json(
        semantic_twin
    )


# ============================================================
# 18. SAVE SEMANTIC TWIN
# ============================================================

def save_semantic_twin(
    dataset,
    configuration
):

    semantic_twin = (
        build_semantic_twin(
            dataset,
            configuration
        )
    )

    filename = (
        f"{dataset.lower()}_semantic_twin_"
        f"{configuration.lower().replace('-', '_')}.json"
    )

    filepath = os.path.join(
        TWIN_DIR,
        filename
    )

    with open(
        filepath,
        "w"
    ) as file:

        json.dump(
            semantic_twin,
            file,
            indent=4
        )

    return filepath, semantic_twin


# ============================================================
# 19. CONFIGURATION TABLE
# ============================================================

def create_configuration_table(dataset):

    rows = []

    ranking = get_feature_ranking(
        dataset
    )

    for configuration in (
        SEMANTIC_CONFIGURATIONS
    ):

        selected = (
            select_parameters(
                dataset,
                configuration
            )
        )

        reduction = (
            calculate_payload_reduction(
                len(selected)
            )
        )

        rows.append({

            "dataset":
                dataset,

            "configuration":
                configuration,

            "feature_ranking":
                " -> ".join(
                    ranking
                ),

            "selected_parameters":
                ", ".join(
                    selected
                ),

            "parameter_count":
                len(selected),

            "total_parameters":
                len(PARAMETERS),

            "payload_reduction_percent":
                reduction,

        })

    df = pd.DataFrame(
        rows
    )

    filepath = os.path.join(
        RESULT_DIR,
        f"{dataset.lower()}_semantic_configurations.csv"
    )

    df.to_csv(
        filepath,
        index=False
    )

    return filepath


# ============================================================
# 20. PRINT SUMMARY
# ============================================================

def print_summary(
    dataset,
    configuration,
    semantic_twin
):

    layer = (
        semantic_twin[
            "semantic_layer"
        ]
    )

    print("\n")
    print("=" * 75)

    print(
        f"SEMANTIC DIGITAL TWIN - "
        f"{dataset} RIVER"
    )

    print("=" * 75)

    print(
        f"\nTimestamp: "
        f"{semantic_twin['timestamp']}"
    )

    print(
        f"\nConfiguration: "
        f"{configuration}"
    )

    print(
        "\nFeature ranking:"
    )

    print(
        "  "
        +
        " -> ".join(
            layer[
                "feature_ranking"
            ]
        )
    )

    print(
        "\nSelected parameters:"
    )

    print(
        "  "
        +
        ", ".join(
            layer[
                "selected_parameters"
            ]
        )
    )

    print(
        "\nTransmission:"
    )

    print(
        f"  "
        f"{layer['transmitted_parameters']}"
        f"/"
        f"{layer['total_parameters']}"
        f" parameters"
    )

    print(
        f"  Payload reduction: "
        f"{layer['payload_reduction_percent']:.2f}%"
    )

    print(
        "\nCurrent state:"
    )

    for parameter in PARAMETERS:

        value = (
            semantic_twin[
                "current_state"
            ].get(
                parameter
            )
        )

        print(
            f"  {parameter:10s}: "
            f"{value}"
        )

    print(
        "\nPredicted state:"
    )

    for parameter in PARAMETERS:

        value = (
            semantic_twin[
                "predicted_state"
            ].get(
                parameter
            )
        )

        print(
            f"  {parameter:10s}: "
            f"{value}"
        )

    print(
        "\nAnomaly:"
    )

    print(
        f"  Status: "
        f"{semantic_twin['anomaly_state']['status']}"
    )

    print(
        f"  Score: "
        f"{semantic_twin['anomaly_state']['score']}"
    )

    print(
        f"  Parameters: "
        f"{semantic_twin['anomaly_state']['anomalous_parameters']}"
    )

    print(
        "\nSecurity:"
    )

    print(
        f"  Decision: "
        f"{semantic_twin['security_state']['decision']}"
    )

    print(
        f"  Detector: "
        f"{semantic_twin['security_state']['detector_source']}"
    )

    print(
        "\nTwin status:"
    )

    print(
        f"  "
        f"{semantic_twin['decision']['twin_status']}"
    )

    print(
        "\nSemantic payload:"
    )

    for parameter, values in (
        semantic_twin[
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

    print("=" * 75)


# ============================================================
# 21. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 75)

    print(
        "AquaTwin-Secure Semantic Digital Twin"
    )

    print("=" * 75)

    datasets = [
        "Han",
        "Jin",
    ]

    for dataset in datasets:

        print("\n")
        print("=" * 75)

        print(
            f"Processing {dataset} River..."
        )

        print("=" * 75)

        try:

            summary_path = (
                create_configuration_table(
                    dataset
                )
            )

            print(
                "\nConfiguration summary:"
            )

            print(
                summary_path
            )

        except Exception as error:

            print(
                f"\n[ERROR] Configuration summary: "
                f"{error}"
            )

        for configuration in (
            SEMANTIC_CONFIGURATIONS
        ):

            try:

                filepath, semantic_twin = (
                    save_semantic_twin(
                        dataset,
                        configuration
                    )
                )

                layer = (
                    semantic_twin[
                        "semantic_layer"
                    ]
                )

                print(
                    f"\n[OK] {configuration}"
                )

                print(
                    "  Selected: "
                    +
                    ", ".join(
                        layer[
                            "selected_parameters"
                        ]
                    )
                )

                print(
                    "  Reduction: "
                    +
                    f"{layer['payload_reduction_percent']:.2f}%"
                )

                print(
                    "  Saved: "
                    +
                    filepath
                )

            except Exception as error:

                print(
                    f"\n[ERROR] "
                    f"{dataset} "
                    f"{configuration}: "
                    f"{error}"
                )

        try:

            semantic_twin = (
                build_semantic_twin(
                    dataset,
                    "Top-5"
                )
            )

            print_summary(
                dataset,
                "Top-5",
                semantic_twin
            )

        except Exception as error:

            print(
                f"\n[WARNING] "
                f"Top-5 summary: "
                f"{error}"
            )

    print("\n")
    print("=" * 75)

    print(
        "SEMANTIC TWIN GENERATION COMPLETE"
    )

    print("=" * 75)

    print("\n")


# ============================================================
# 22. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()

