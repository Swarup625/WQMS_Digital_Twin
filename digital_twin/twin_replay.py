from pathlib import Path
# ============================================================
# WQMS DIGITAL TWIN
# HISTORICAL REPLAY ENGINE
# ============================================================

import os
import sys
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TWIN_DIR = os.path.join(
    PROJECT_DIR,
    "digital_twin"
)

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data"
)


# ============================================================
# 2. ADD DIGITAL TWIN DIRECTORY TO PYTHON PATH
# ============================================================
#
# This allows:
#
# from digital_twin_core import ...
#
# to work when the file is stored in Google Drive.
#
# ============================================================

if TWIN_DIR not in sys.path:

    sys.path.insert(
        0,
        TWIN_DIR
    )


# ============================================================
# 3. IMPORT DIGITAL TWIN CORE
# ============================================================

from digital_twin_core import (
    PARAMETERS,
    WINDOW_SIZE,
    SAMPLING_HOURS,
    BEST_MODELS,
    load_dataset,
    forecast_next_state
)


# ============================================================
# 4. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    TWIN_DIR,
    exist_ok=True
)


# ============================================================
# 5. DATASET FILES
# ============================================================

HAN_DATA_FILE = os.path.join(
    DATA_DIR,
    "Han_River_processed.csv"
)

JIN_DATA_FILE = os.path.join(
    DATA_DIR,
    "Jin_River_processed.csv"
)


# ============================================================
# 6. REPLAY CONFIGURATION
# ============================================================
#
# Start with 300 observations.
#
# Once confirmed, change:
#
# MAX_STEPS = None
#
# to replay the entire dataset.
#
# ============================================================

MAX_STEPS = 300


# ============================================================
# 7. FIND TIMESTAMP COLUMN
# ============================================================

def find_timestamp_column(df):

    possible_columns = [

        "timestamp",

        "Timestamp",

        "datetime",

        "Datetime",

        "date",

        "Date",

        "time",

        "Time"

    ]

    for column in possible_columns:

        if column in df.columns:

            return column

    return None


# ============================================================
# 8. LOAD TIMESTAMPS
# ============================================================

def load_timestamps(
    data_file,
    expected_length
):

    raw = pd.read_csv(
        data_file
    )

    timestamp_column = (
        find_timestamp_column(
            raw
        )
    )


    # --------------------------------------------------------
    # No timestamp available
    # --------------------------------------------------------

    if timestamp_column is None:

        print(
            "\nNo timestamp column found."
        )

        print(
            "Using sequential time steps."
        )

        return pd.Series(
            range(
                expected_length
            )
        )


    # --------------------------------------------------------
    # Convert timestamp
    # --------------------------------------------------------

    timestamps = pd.to_datetime(

        raw[
            timestamp_column
        ],

        errors="coerce"

    )


    # --------------------------------------------------------
    # Match expected length
    # --------------------------------------------------------

    if len(timestamps) != expected_length:

        timestamps = timestamps.iloc[
            :expected_length
        ].reset_index(
            drop=True
        )


    return timestamps


# ============================================================
# 9. REPLAY ONE DATASET
# ============================================================

def replay_dataset(

    dataset_name,

    data_file,

    max_steps=None

):

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"DIGITAL TWIN HISTORICAL REPLAY â€” "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    # ========================================================
    # LOAD CLEAN DATA
    # ========================================================

    data = load_dataset(

        dataset_name,

        data_file

    )


    print(
        "\nUsable observations:",
        len(data)
    )


    # ========================================================
    # LOAD TIMESTAMPS
    # ========================================================

    timestamps = load_timestamps(

        data_file,

        len(data)

    )


    # ========================================================
    # DETERMINE REPLAY RANGE
    # ========================================================

    start_index = WINDOW_SIZE


    available_steps = (

        len(data)
        -
        start_index

    )


    if max_steps is None:

        number_of_steps = (
            available_steps
        )

    else:

        number_of_steps = min(

            max_steps,

            available_steps

        )


    end_index = (

        start_index
        +
        number_of_steps

    )


    print(
        "Replay start index:",
        start_index
    )

    print(
        "Replay end index:",
        end_index
    )

    print(
        "Replay steps:",
        number_of_steps
    )


    # ========================================================
    # STORAGE
    # ========================================================

    records = []


    # ========================================================
    # REPLAY
    # ========================================================

    for i in range(

        start_index,

        end_index

    ):


        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        step_number = (
            i - start_index + 1
        )


        if (

            step_number == 1

            or

            step_number % 25 == 0

            or

            step_number == number_of_steps

        ):

            print(

                f"Processing "
                f"{step_number}/"
                f"{number_of_steps}"

            )


        # ====================================================
        # HISTORY
        # ====================================================

        history = data.iloc[

            i - WINDOW_SIZE:i

        ].copy()


        # ====================================================
        # ACTUAL NEXT OBSERVATION
        # ====================================================

        actual_row = data.iloc[
            i
        ]


        # ====================================================
        # DIGITAL TWIN FORECAST
        # ====================================================

        predicted_state = (

            forecast_next_state(

                dataset_name,

                history

            )

        )


        # ====================================================
        # CREATE RECORD
        # ====================================================

        record = {

            "step":
                i,

            "dataset":
                dataset_name,

            "timestamp":
                timestamps.iloc[i]

        }


        # ====================================================
        # STORE ACTUAL / PREDICTED / RESIDUAL
        # ====================================================

        for parameter in PARAMETERS:

            actual_value = float(

                actual_row[
                    parameter
                ]

            )


            predicted_value = float(

                predicted_state[
                    parameter
                ]

            )


            residual = (

                actual_value
                -
                predicted_value

            )


            absolute_residual = abs(
                residual
            )


            # ------------------------------------------------
            # Actual
            # ------------------------------------------------

            record[
                f"{parameter}_actual"
            ] = actual_value


            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            record[
                f"{parameter}_predicted"
            ] = predicted_value


            # ------------------------------------------------
            # Residual
            # ------------------------------------------------

            record[
                f"{parameter}_residual"
            ] = residual


            # ------------------------------------------------
            # Absolute residual
            # ------------------------------------------------

            record[
                f"{parameter}_abs_residual"
            ] = absolute_residual


        # ====================================================
        # STORE RECORD
        # ====================================================

        records.append(
            record
        )


    # ========================================================
    # CREATE RESULT DATAFRAME
    # ========================================================

    result = pd.DataFrame(
        records
    )


    # ========================================================
    # SAVE RESULT
    # ========================================================

    output_file = os.path.join(

        TWIN_DIR,

        f"{dataset_name.lower()}_twin_replay.csv"

    )


    result.to_csv(

        output_file,

        index=False

    )


    # ========================================================
    # REPLAY SUMMARY
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"REPLAY COMPLETE â€” "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    print(
        "\nRows generated:",
        len(result)
    )


    print(
        "\nOutput file:"
    )

    print(
        output_file
    )


    # ========================================================
    # RESIDUAL SUMMARY
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        f"RESIDUAL SUMMARY â€” "
        f"{dataset_name}"
    )

    print(
        "=" * 70
    )


    for parameter in PARAMETERS:

        residual_column = (

            f"{parameter}_residual"

        )


        mae = np.mean(

            np.abs(

                result[
                    residual_column
                ]

            )

        )


        rmse = np.sqrt(

            np.mean(

                result[
                    residual_column
                ] ** 2

            )

        )


        print(

            f"{parameter:10s} "
            f"MAE={mae:.6f} "
            f"RMSE={rmse:.6f}"

        )


    return result


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":

    print("\n")

    print(
        "=" * 70
    )

    print(
        "WQMS DIGITAL TWIN â€” HISTORICAL REPLAY"
    )

    print(
        "=" * 70
    )


    # ========================================================
    # CHECK CORE PROGRAM
    # ========================================================

    core_file = os.path.join(

        TWIN_DIR,

        "digital_twin_core.py"

    )


    if not os.path.exists(
        core_file
    ):

        raise FileNotFoundError(

            "\nDigital Twin Core was not found:\n"
            f"{core_file}\n\n"

            "Please make sure digital_twin_core.py "
            "is saved in the digital_twin folder."

        )


    print(
        "\nDigital Twin Core:"
    )

    print(
        core_file
    )


    print(
        "\nâœ“ Digital Twin Core found."
    )


    # ========================================================
    # HAN REPLAY
    # ========================================================

    han_replay = replay_dataset(

        "Han",

        HAN_DATA_FILE,

        MAX_STEPS

    )


    # ========================================================
    # JIN REPLAY
    # ========================================================

    jin_replay = replay_dataset(

        "Jin",

        JIN_DATA_FILE,

        MAX_STEPS

    )


    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        "ALL DIGITAL TWIN REPLAYS COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        "\nGenerated files:"
    )


    print(

        os.path.join(

            TWIN_DIR,

            "han_twin_replay.csv"

        )

    )


    print(

        os.path.join(

            TWIN_DIR,

            "jin_twin_replay.csv"

        )

    )
