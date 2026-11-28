from pathlib import Path
# ================================================================
# anomaly_engine.py
# AquaTwin-Secure
#
# Historical residual-based anomaly detection engine
#
# Inputs:
#   han_twin_replay.csv
#   jin_twin_replay.csv
#
# Outputs:
#   han_anomaly_results.csv
#   jin_anomaly_results.csv
#   han_anomaly_summary.json
#   jin_anomaly_summary.json
#   anomaly_thresholds.json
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

HAN_REPLAY = os.path.join(
    TWIN_DIR,
    "han_twin_replay.csv"
)

JIN_REPLAY = os.path.join(
    TWIN_DIR,
    "jin_twin_replay.csv"
)


# ================================================================
# PARAMETERS
# ================================================================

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
# CONFIGURATION
# ================================================================

# Number of standard deviations used for threshold estimation.
#
# The threshold is:
#
#     mean(abs residual)
#     +
#     Z * std(abs residual)
#
# A value of 3 gives a relatively conservative threshold.
#
Z_THRESHOLD = 3.0

# Minimum number of historical observations required.
MIN_SAMPLES = 20


# ================================================================
# UTILITY
# ================================================================

def safe_float(value):

    if pd.isna(value):
        return None

    return float(value)


# ================================================================
# LOAD REPLAY
# ================================================================

def load_replay(path, dataset_name):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Replay file not found:\n{path}\n\n"
            f"Run twin_replay.py first."
        )

    df = pd.read_csv(path)

    print()
    print("=" * 70)
    print(f"LOADED REPLAY â€” {dataset_name}")
    print("=" * 70)

    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    return df


# ================================================================
# CALCULATE THRESHOLDS
# ================================================================

def calculate_thresholds(df):

    thresholds = {}

    print()
    print("=" * 70)
    print("CALCULATING PARAMETER-SPECIFIC ANOMALY THRESHOLDS")
    print("=" * 70)

    for parameter in PARAMETERS:

        residual_column = (
            f"{parameter}_residual"
        )

        absolute_column = (
            f"{parameter}_abs_residual"
        )

        if residual_column not in df.columns:

            print(
                f"WARNING: {residual_column} not found"
            )

            continue

        residuals = pd.to_numeric(
            df[residual_column],
            errors="coerce"
        ).dropna()

        if len(residuals) < MIN_SAMPLES:

            print(
                f"{parameter:<10} "
                f"insufficient samples: {len(residuals)}"
            )

            continue

        abs_residuals = np.abs(
            residuals.to_numpy()
        )

        mean_abs = np.mean(
            abs_residuals
        )

        std_abs = np.std(
            abs_residuals
        )

        threshold = (
            mean_abs +
            Z_THRESHOLD * std_abs
        )

        # Also calculate percentile thresholds
        p95 = np.percentile(
            abs_residuals,
            95
        )

        p99 = np.percentile(
            abs_residuals,
            99
        )

        thresholds[parameter] = {

            "mean_abs_residual":
                float(mean_abs),

            "std_abs_residual":
                float(std_abs),

            "threshold":
                float(threshold),

            "p95":
                float(p95),

            "p99":
                float(p99),

            "sample_count":
                int(len(abs_residuals))
        }

        print(
            f"{parameter:<10} "
            f"Mean={mean_abs:.6f}  "
            f"Std={std_abs:.6f}  "
            f"Threshold={threshold:.6f}"
        )

    return thresholds


# ================================================================
# DETECT ANOMALIES
# ================================================================

def detect_anomalies(df, thresholds):

    result = df.copy()

    anomaly_columns = []

    normalized_columns = []

    # ------------------------------------------------------------
    # Parameter-level anomaly detection
    # ------------------------------------------------------------

    for parameter in PARAMETERS:

        residual_column = (
            f"{parameter}_residual"
        )

        if parameter not in thresholds:

            continue

        threshold = thresholds[
            parameter
        ]["threshold"]

        abs_residual = np.abs(
            pd.to_numeric(
                result[residual_column],
                errors="coerce"
            )
        )

        # --------------------------------------------------------
        # Normalized residual
        # --------------------------------------------------------

        normalized_column = (
            f"{parameter}_normalized_residual"
        )

        result[
            normalized_column
        ] = abs_residual / max(
            threshold,
            1e-12
        )

        normalized_columns.append(
            normalized_column
        )

        # --------------------------------------------------------
        # Binary anomaly flag
        # --------------------------------------------------------

        anomaly_column = (
            f"{parameter}_anomaly"
        )

        result[
            anomaly_column
        ] = (
            abs_residual >
            threshold
        ).astype(int)

        anomaly_columns.append(
            anomaly_column
        )

    # ============================================================
    # OVERALL ANOMALY SCORE
    # ============================================================

    if normalized_columns:

        result[
            "overall_anomaly_score"
        ] = result[
            normalized_columns
        ].max(axis=1)

    else:

        result[
            "overall_anomaly_score"
        ] = 0.0

    # ============================================================
    # NUMBER OF ANOMALOUS PARAMETERS
    # ============================================================

    if anomaly_columns:

        result[
            "anomalous_parameter_count"
        ] = result[
            anomaly_columns
        ].sum(axis=1)

    else:

        result[
            "anomalous_parameter_count"
        ] = 0

    # ============================================================
    # OVERALL ANOMALY FLAG
    # ============================================================

    result[
        "overall_anomaly"
    ] = (
        result[
            "anomalous_parameter_count"
        ] > 0
    ).astype(int)

    # ============================================================
    # ANOMALY SEVERITY
    # ============================================================

    def severity(score):

        if pd.isna(score):

            return "UNKNOWN"

        if score <= 1.0:

            return "NORMAL"

        elif score <= 2.0:

            return "MODERATE"

        elif score <= 3.0:

            return "HIGH"

        else:

            return "CRITICAL"

    result[
        "anomaly_severity"
    ] = result[
        "overall_anomaly_score"
    ].apply(severity)

    # ============================================================
    # ANOMALOUS PARAMETER LIST
    # ============================================================

    def get_anomalous_parameters(row):

        anomalous = []

        for parameter in PARAMETERS:

            column = (
                f"{parameter}_anomaly"
            )

            if column in row.index:

                if row[column] == 1:

                    anomalous.append(
                        parameter
                    )

        return ",".join(anomalous)

    result[
        "anomalous_parameters"
    ] = result.apply(
        get_anomalous_parameters,
        axis=1
    )

    return result


# ================================================================
# SAVE SUMMARY
# ================================================================

def create_summary(
    result,
    dataset_name,
    thresholds
):

    total_rows = len(result)

    total_anomalies = int(
        result[
            "overall_anomaly"
        ].sum()
    )

    anomaly_percentage = (
        100.0 *
        total_anomalies /
        max(total_rows, 1)
    )

    parameter_summary = {}

    for parameter in PARAMETERS:

        column = (
            f"{parameter}_anomaly"
        )

        if column not in result.columns:

            continue

        count = int(
            result[column].sum()
        )

        parameter_summary[
            parameter
        ] = {

            "anomaly_count":
                count,

            "anomaly_percentage":
                float(
                    100.0 *
                    count /
                    max(total_rows, 1)
                ),

            "threshold":
                safe_float(
                    thresholds[
                        parameter
                    ]["threshold"]
                )
        }

    summary = {

        "dataset":
            dataset_name,

        "total_rows":
            total_rows,

        "total_anomalies":
            total_anomalies,

        "overall_anomaly_percentage":
            float(anomaly_percentage),

        "parameter_summary":
            parameter_summary
    }

    return summary


# ================================================================
# PROCESS DATASET
# ================================================================

def process_dataset(
    replay_path,
    dataset_name,
    output_prefix,
    global_thresholds
):

    df = load_replay(
        replay_path,
        dataset_name
    )

    # ------------------------------------------------------------
    # Calculate thresholds
    # ------------------------------------------------------------

    thresholds = calculate_thresholds(
        df
    )

    # Store thresholds
    global_thresholds[
        dataset_name
    ] = thresholds

    # ------------------------------------------------------------
    # Detect anomalies
    # ------------------------------------------------------------

    result = detect_anomalies(
        df,
        thresholds
    )

    # ------------------------------------------------------------
    # Save detailed results
    # ------------------------------------------------------------

    output_csv = os.path.join(
        TWIN_DIR,
        f"{output_prefix}_anomaly_results.csv"
    )

    result.to_csv(
        output_csv,
        index=False
    )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    summary = create_summary(
        result,
        dataset_name,
        thresholds
    )

    output_json = os.path.join(
        TWIN_DIR,
        f"{output_prefix}_anomaly_summary.json"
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
    # Print summary
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print(
        f"ANOMALY DETECTION COMPLETE â€” "
        f"{dataset_name}"
    )
    print("=" * 70)

    print(
        f"Rows analysed: "
        f"{summary['total_rows']}"
    )

    print(
        f"Overall anomalous rows: "
        f"{summary['total_anomalies']}"
    )

    print(
        f"Anomaly percentage: "
        f"{summary['overall_anomaly_percentage']:.2f}%"
    )

    print()
    print("Parameter anomaly counts:")

    for parameter, data in (
        summary[
            "parameter_summary"
        ].items()
    ):

        print(
            f"{parameter:<10} "
            f"{data['anomaly_count']:>5} "
            f"("
            f"{data['anomaly_percentage']:.2f}%"
            f")"
        )

    print()
    print(
        f"Detailed output:\n"
        f"{output_csv}"
    )

    print(
        f"Summary output:\n"
        f"{output_json}"
    )

    return result


# ================================================================
# MAIN
# ================================================================

def main():

    print()
    print("=" * 70)
    print("AquaTwin-Secure")
    print("ANOMALY DETECTION ENGINE")
    print("=" * 70)

    print()
    print(
        "Threshold method:"
    )

    print(
        "Mean absolute residual + "
        f"{Z_THRESHOLD} Ã— standard deviation"
    )

    print()
    print(
        "Parameters:"
    )

    print(
        ", ".join(PARAMETERS)
    )

    # ------------------------------------------------------------
    # Store all thresholds
    # ------------------------------------------------------------

    all_thresholds = {}

    # ------------------------------------------------------------
    # Han
    # ------------------------------------------------------------

    han_result = process_dataset(
        HAN_REPLAY,
        "Han",
        "han",
        all_thresholds
    )

    # ------------------------------------------------------------
    # Jin
    # ------------------------------------------------------------

    jin_result = process_dataset(
        JIN_REPLAY,
        "Jin",
        "jin",
        all_thresholds
    )

    # ------------------------------------------------------------
    # Save thresholds
    # ------------------------------------------------------------

    threshold_file = os.path.join(
        TWIN_DIR,
        "anomaly_thresholds.json"
    )

    with open(
        threshold_file,
        "w"
    ) as f:

        json.dump(
            all_thresholds,
            f,
            indent=4
        )

    # ------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("ALL ANOMALY DETECTION COMPLETE")
    print("=" * 70)

    print()
    print(
        "Generated files:"
    )

    print(
        f"1. {TWIN_DIR}/han_anomaly_results.csv"
    )

    print(
        f"2. {TWIN_DIR}/jin_anomaly_results.csv"
    )

    print(
        f"3. {TWIN_DIR}/han_anomaly_summary.json"
    )

    print(
        f"4. {TWIN_DIR}/jin_anomaly_summary.json"
    )

    print(
        f"5. {TWIN_DIR}/anomaly_thresholds.json"
    )

    print()
    print(
        "Anomaly engine finished successfully."
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()
