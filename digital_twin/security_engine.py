from pathlib import Path
# ================================================================
# security_engine.py
# AquaTwin-Secure
#
# Digital Twin Security / False Data Injection Detection Layer
#
# Inputs:
#   han_anomaly_results.csv
#   jin_anomaly_results.csv
#   anomaly_thresholds.json
#
# Outputs:
#   han_security_results.csv
#   jin_security_results.csv
#   han_security_summary.json
#   jin_security_summary.json
#   security_thresholds.json
#
# IMPORTANT:
# This module detects measurement inconsistency / security
# suspicion. It does NOT automatically prove that an FDI attack
# occurred.
# ================================================================

import os
import json
import numpy as np
import pandas as pd


# ================================================================
# PATHS
# ================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TWIN_DIR = os.path.join(
    PROJECT_DIR,
    "digital_twin"
)

THRESHOLD_FILE = os.path.join(
    TWIN_DIR,
    "anomaly_thresholds.json"
)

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


# ================================================================
# SECURITY CONFIGURATION
# ================================================================

# Number of parameters whose residual exceeds its normal
# threshold before we consider the observation strongly
# inconsistent.
MULTI_PARAMETER_THRESHOLD = 2

# Normalized residual above this level indicates a strong
# deviation from the learned Twin error distribution.
STRONG_RESIDUAL_SCORE = 2.0

# If a large fraction of the parameters simultaneously show
# unusual residuals, this is treated as a coherent environmental
# event rather than immediately calling it FDI.
COHERENT_EVENT_FRACTION = 0.50


# ================================================================
# LOAD THRESHOLDS
# ================================================================

def load_thresholds():

    if not os.path.exists(THRESHOLD_FILE):

        raise FileNotFoundError(
            "anomaly_thresholds.json not found.\n"
            "Run anomaly_engine.py first."
        )

    with open(
        THRESHOLD_FILE,
        "r"
    ) as f:

        return json.load(f)


# ================================================================
# LOAD DATA
# ================================================================

def load_dataset(
    dataset_name,
    path
):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Security input not found:\n{path}"
        )

    df = pd.read_csv(path)

    print()
    print("=" * 70)
    print(
        f"SECURITY INPUT â€” {dataset_name}"
    )
    print("=" * 70)

    print(
        f"Rows: {len(df)}"
    )

    return df


# ================================================================
# CALCULATE SECURITY FEATURES
# ================================================================

def calculate_security_features(
    df,
    thresholds,
    dataset_name
):

    result = df.copy()

    normalized_columns = []

    strong_columns = []

    # ------------------------------------------------------------
    # Parameter-wise normalized residual
    # ------------------------------------------------------------

    for parameter in PARAMETERS:

        residual_column = (
            f"{parameter}_abs_residual"
        )

        if residual_column not in result.columns:

            continue

        if parameter not in thresholds:

            continue

        threshold = thresholds[
            parameter
        ]["threshold"]

        threshold = max(
            float(threshold),
            1e-12
        )

        abs_residual = pd.to_numeric(
            result[residual_column],
            errors="coerce"
        )

        normalized_column = (
            f"{parameter}_security_score"
        )

        result[
            normalized_column
        ] = (
            abs_residual / threshold
        )

        normalized_columns.append(
            normalized_column
        )

        strong_column = (
            f"{parameter}_strong_deviation"
        )

        result[
            strong_column
        ] = (
            result[
                normalized_column
            ] >= STRONG_RESIDUAL_SCORE
        ).astype(int)

        strong_columns.append(
            strong_column
        )

    # ============================================================
    # MAX SECURITY SCORE
    # ============================================================

    if normalized_columns:

        result[
            "max_security_score"
        ] = result[
            normalized_columns
        ].max(axis=1)

        result[
            "mean_security_score"
        ] = result[
            normalized_columns
        ].mean(axis=1)

    else:

        result[
            "max_security_score"
        ] = 0.0

        result[
            "mean_security_score"
        ] = 0.0

    # ============================================================
    # NUMBER OF STRONGLY DEVIATING PARAMETERS
    # ============================================================

    if strong_columns:

        result[
            "strong_deviation_count"
        ] = result[
            strong_columns
        ].sum(axis=1)

    else:

        result[
            "strong_deviation_count"
        ] = 0

    # ============================================================
    # FRACTION OF PARAMETERS SHOWING STRONG DEVIATION
    # ============================================================

    number_parameters = len(
        normalized_columns
    )

    if number_parameters > 0:

        result[
            "strong_deviation_fraction"
        ] = (
            result[
                "strong_deviation_count"
            ] / number_parameters
        )

    else:

        result[
            "strong_deviation_fraction"
        ] = 0.0

    # ============================================================
    # SECURITY DECISION
    # ============================================================

    def classify(row):

        strong_count = int(
            row[
                "strong_deviation_count"
            ]
        )

        strong_fraction = float(
            row[
                "strong_deviation_fraction"
            ]
        )

        max_score = float(
            row[
                "max_security_score"
            ]
        )

        # --------------------------------------------------------
        # No strong evidence
        # --------------------------------------------------------

        if strong_count == 0:

            return "NORMAL"

        # --------------------------------------------------------
        # Multiple parameters affected
        # --------------------------------------------------------

        if strong_count >= MULTI_PARAMETER_THRESHOLD:

            # If many parameters move together, this may represent
            # a genuine environmental event.
            if (
                strong_fraction
                >= COHERENT_EVENT_FRACTION
            ):

                return "ENVIRONMENTAL_EVENT"

            # Multiple inconsistent deviations are suspicious.
            return "SECURITY_SUSPICION"

        # --------------------------------------------------------
        # Single extremely strong deviation
        # --------------------------------------------------------

        if max_score >= 4.0:

            return "SECURITY_SUSPICION"

        # --------------------------------------------------------
        # Single moderate deviation
        # --------------------------------------------------------

        return "ENVIRONMENTAL_ANOMALY"

    result[
        "security_status"
    ] = result.apply(
        classify,
        axis=1
    )

    # ============================================================
    # SECURITY ALERT
    # ============================================================

    result[
        "security_alert"
    ] = (
        result[
            "security_status"
        ] == "SECURITY_SUSPICION"
    ).astype(int)

    # ============================================================
    # ENVIRONMENTAL EVENT
    # ============================================================

    result[
        "environmental_event"
    ] = (
        result[
            "security_status"
        ] == "ENVIRONMENTAL_EVENT"
    ).astype(int)

    # ============================================================
    # DATA QUALITY FLAG
    # ============================================================

    result[
        "measurement_inconsistency"
    ] = (
        result[
            "security_status"
        ].isin(
            [
                "SECURITY_SUSPICION",
                "ENVIRONMENTAL_ANOMALY"
            ]
        )
    ).astype(int)

    return result


# ================================================================
# SUMMARY
# ================================================================

def generate_summary(
    result,
    dataset_name
):

    total = len(result)

    status_counts = (
        result[
            "security_status"
        ]
        .value_counts()
        .to_dict()
    )

    security_alerts = int(
        result[
            "security_alert"
        ].sum()
    )

    environmental_events = int(
        result[
            "environmental_event"
        ].sum()
    )

    environmental_anomalies = int(
        (
            result[
                "security_status"
            ]
            == "ENVIRONMENTAL_ANOMALY"
        ).sum()
    )

    summary = {

        "dataset":
            dataset_name,

        "total_rows":
            int(total),

        "security_suspicion_count":
            security_alerts,

        "security_suspicion_percentage":
            float(
                100.0 *
                security_alerts /
                max(total, 1)
            ),

        "environmental_event_count":
            environmental_events,

        "environmental_anomaly_count":
            environmental_anomalies,

        "status_distribution":
            {
                str(k): int(v)
                for k, v
                in status_counts.items()
            }
    }

    return summary


# ================================================================
# PROCESS DATASET
# ================================================================

def process_dataset(
    dataset_name,
    input_file,
    output_prefix,
    thresholds
):

    df = load_dataset(
        dataset_name,
        input_file
    )

    # ------------------------------------------------------------
    # Dataset-specific thresholds
    # ------------------------------------------------------------

    if dataset_name not in thresholds:

        raise KeyError(
            f"No thresholds found for {dataset_name}"
        )

    dataset_thresholds = thresholds[
        dataset_name
    ]

    # ------------------------------------------------------------
    # Calculate security features
    # ------------------------------------------------------------

    result = calculate_security_features(
        df,
        dataset_thresholds,
        dataset_name
    )

    # ------------------------------------------------------------
    # Save detailed results
    # ------------------------------------------------------------

    output_csv = os.path.join(
        TWIN_DIR,
        f"{output_prefix}_security_results.csv"
    )

    result.to_csv(
        output_csv,
        index=False
    )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    summary = generate_summary(
        result,
        dataset_name
    )

    output_json = os.path.join(
        TWIN_DIR,
        f"{output_prefix}_security_summary.json"
    )

    with open(
        output_json,
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # ------------------------------------------------------------
    # Print
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        f"SECURITY ANALYSIS â€” {dataset_name}"
    )
    print("=" * 70)

    print(
        f"Rows analysed: {total_rows(result)}"
    )

    print()

    print(
        f"Security suspicion: "
        f"{summary['security_suspicion_count']}"
    )

    print(
        f"Environmental events: "
        f"{summary['environmental_event_count']}"
    )

    print(
        f"Environmental anomalies: "
        f"{summary['environmental_anomaly_count']}"
    )

    print()
    print("Status distribution:")

    for status, count in (
        summary[
            "status_distribution"
        ].items()
    ):

        percentage = (
            100.0 *
            count /
            max(len(result), 1)
        )

        print(
            f"{status:<25}"
            f"{count:>6} "
            f"({percentage:.2f}%)"
        )

    print()
    print(
        "Detailed output:"
    )

    print(
        output_csv
    )

    print(
        "Summary:"
    )

    print(
        output_json
    )

    return result


# ================================================================
# ROW COUNT HELPER
# ================================================================

def total_rows(df):

    return len(df)


# ================================================================
# MAIN
# ================================================================

def main():

    print()
    print("=" * 70)
    print("AquaTwin-Secure")
    print("SECURITY / FDI DETECTION ENGINE")
    print("=" * 70)

    print()
    print(
        "This module detects measurement inconsistency."
    )

    print(
        "Security suspicion is NOT automatically proof "
        "of an FDI attack."
    )

    print()
    print(
        "Parameters:"
    )

    print(
        ", ".join(PARAMETERS)
    )

    # ------------------------------------------------------------
    # Load anomaly thresholds
    # ------------------------------------------------------------

    thresholds = load_thresholds()

    # ------------------------------------------------------------
    # Han
    # ------------------------------------------------------------

    han_input = os.path.join(
        TWIN_DIR,
        "han_anomaly_results.csv"
    )

    process_dataset(
        "Han",
        han_input,
        "han",
        thresholds
    )

    # ------------------------------------------------------------
    # Jin
    # ------------------------------------------------------------

    jin_input = os.path.join(
        TWIN_DIR,
        "jin_anomaly_results.csv"
    )

    process_dataset(
        "Jin",
        jin_input,
        "jin",
        thresholds
    )

    # ------------------------------------------------------------
    # Save configuration
    # ------------------------------------------------------------

    security_config = {

        "multi_parameter_threshold":
            MULTI_PARAMETER_THRESHOLD,

        "strong_residual_score":
            STRONG_RESIDUAL_SCORE,

        "coherent_event_fraction":
            COHERENT_EVENT_FRACTION,

        "parameters":
            PARAMETERS,

        "interpretation": {

            "NORMAL":
                "Twin prediction consistent with measurement",

            "ENVIRONMENTAL_ANOMALY":
                "Measurement deviation requiring investigation",

            "ENVIRONMENTAL_EVENT":
                "Multiple parameters change coherently",

            "SECURITY_SUSPICION":
                "Measurement pattern is inconsistent with "
                "expected Twin behavior and warrants "
                "security investigation"
        }
    }

    config_file = os.path.join(
        TWIN_DIR,
        "security_configuration.json"
    )

    with open(
        config_file,
        "w"
    ) as f:

        json.dump(
            security_config,
            f,
            indent=4
        )

    # ------------------------------------------------------------
    # Complete
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("ALL SECURITY ANALYSIS COMPLETE")
    print("=" * 70)

    print()
    print("Generated:")

    print(
        "han_security_results.csv"
    )

    print(
        "jin_security_results.csv"
    )

    print(
        "han_security_summary.json"
    )

    print(
        "jin_security_summary.json"
    )

    print(
        "security_configuration.json"
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()
