from pathlib import Path
# ============================================================
# WQMS DIGITAL TWIN CORE
# ============================================================
#
# Project:
#   Water Quality Management System with Digital Twin
#
# Purpose:
#   1. Load processed water-quality datasets
#   2. Load previously trained parameter-specific models
#   3. Maintain the current water-quality state
#   4. Predict the next water-quality state
#   5. Calculate predicted state changes
#   6. Save the Digital Twin state
#   7. Prepare outputs for anomaly detection and dashboard
#
# IMPORTANT:
#   NO MODEL IS TRAINED IN THIS PROGRAM.
#
# Existing trained models are used:
#   - Persistence
#   - GRU
#   - LSTM
#
# Available parameters:
#   - WT
#   - pH
#   - DO
#   - CODMn
#   - NH3-N
#   - TP
#   - TN
#   - EC
#   - Turbidity
#
# Dataset sampling:
#   4 hours
#
# History window:
#   24 observations = 96 hours = 4 days
#
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model


warnings.filterwarnings("ignore")


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models"
)

RESULT_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

TWIN_DIR = os.path.join(
    PROJECT_DIR,
    "digital_twin"
)


# Create output directories
os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

os.makedirs(
    TWIN_DIR,
    exist_ok=True
)


# ============================================================
# 3. DATASET FILES
# ============================================================

HAN_DATA_FILE = os.path.join(
    PROJECT_DIR,
    "data",
    "Han_River_processed.csv"
)

JIN_DATA_FILE = os.path.join(
    PROJECT_DIR,
    "data",
    "Jin_River_processed.csv"
)


# ============================================================
# 4. DATASET PREFIXES
# ============================================================
#
# These MUST match your actual Google Drive filenames.
#
# Example:
#
# Han_River_processed_DO_GRU.keras
# Han_River_processed_DO_target_scaler.json
# Han_River_processed_input_scaler.json
#
# ============================================================

DATASET_PREFIX = {

    "Han":
        "Han_River_processed",

    "Jin":
        "Jin_River_processed"
}


# ============================================================
# 5. WATER QUALITY PARAMETERS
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

    "Turbidity"

]


# ============================================================
# 6. FORECAST CONFIGURATION
# ============================================================

# 24 observations
#
# Sampling interval = 4 hours
#
# Therefore:
#
# 24 Ã— 4 = 96 hours
#          = 4 days
#

WINDOW_SIZE = 24

SAMPLING_HOURS = 4

FORECAST_HORIZON_HOURS = 4


# ============================================================
# 7. BEST MODEL FOR EACH PARAMETER
# ============================================================
#
# Based on the parameter-specific experiments already
# completed.
#
# No additional model experimentation is performed here.
#
# ============================================================

BEST_MODELS = {

    "Han": {

        "WT":
            "Persistence",

        "pH":
            "GRU",

        "DO":
            "Persistence",

        "CODMn":
            "GRU",

        "NH3-N":
            "Persistence",

        "TP":
            "LSTM",

        "TN":
            "Persistence",

        "EC":
            "GRU",

        "Turbidity":
            "Persistence"
    },


    "Jin": {

        "WT":
            "GRU",

        "pH":
            "LSTM",

        "DO":
            "GRU",

        "CODMn":
            "GRU",

        "NH3-N":
            "GRU",

        "TP":
            "Persistence",

        "TN":
            "GRU",

        "EC":
            "GRU",

        "Turbidity":
            "LSTM"
    }

}


# ============================================================
# 8. MODEL CACHE
# ============================================================
#
# Neural-network models are loaded only once.
#
# This becomes important when we later replay thousands of
# observations.
#
# ============================================================

MODEL_CACHE = {}


# ============================================================
# 9. COLUMN ALIASES
# ============================================================

COLUMN_ALIASES = {

    "WT": [

        "WT",

        "Water Temperature",

        "water_temperature",

        "water temperature",

        "temperature",

        "Temperature"

    ],


    "pH": [

        "pH",

        "PH",

        "ph"

    ],


    "DO": [

        "DO",

        "do",

        "Dissolved Oxygen",

        "dissolved_oxygen",

        "dissolved oxygen"

    ],


    "CODMn": [

        "CODMn",

        "COD-Mn",

        "COD_Mn",

        "COD"

    ],


    "NH3-N": [

        "NH3-N",

        "NH3_N",

        "NH3N",

        "NH3"

    ],


    "TP": [

        "TP",

        "tp",

        "Total Phosphorus",

        "total_phosphorus"

    ],


    "TN": [

        "TN",

        "tn",

        "Total Nitrogen",

        "total_nitrogen"

    ],


    "EC": [

        "EC",

        "ec",

        "Electrical Conductivity",

        "electrical_conductivity"

    ],


    "Turbidity": [

        "Turbidity",

        "turbidity",

        "Turb"

    ]

}


# ============================================================
# 10. FIND DATASET COLUMN
# ============================================================

def find_column(
    df,
    parameter
):

    aliases = COLUMN_ALIASES[
        parameter
    ]

    for candidate in aliases:

        if candidate in df.columns:

            return candidate

    raise KeyError(

        "\nCould not find the column "
        f"for parameter: {parameter}\n\n"

        "Available columns:\n"

        f"{list(df.columns)}"

    )


# ============================================================
# 11. EXTRACT THE 9 PARAMETERS
# ============================================================

def get_parameter_dataframe(
    df
):

    result = pd.DataFrame(
        index=df.index
    )


    for parameter in PARAMETERS:

        column = find_column(
            df,
            parameter
        )

        result[
            parameter
        ] = pd.to_numeric(

            df[
                column
            ],

            errors="coerce"

        )


    return result


# ============================================================
# 12. LOAD SCALER JSON
# ============================================================
#
# IMPORTANT FIX:
#
# Your target scaler JSON can contain either:
#
#   "mean": 7.2
#
# or:
#
#   "mean": [7.2]
#
# or a multi-value array.
#
# np.atleast_1d() makes all of these safe.
#
# ============================================================

def load_scaler_json(
    path
):

    if not os.path.exists(
        path
    ):

        raise FileNotFoundError(

            "\nScaler file not found:\n"
            f"{path}"

        )


    with open(
        path,
        "r"
    ) as f:

        data = json.load(f)


    # --------------------------------------------------------
    # Mean
    # --------------------------------------------------------

    if "mean_" in data:

        mean = data[
            "mean_"
        ]

    elif "mean" in data:

        mean = data[
            "mean"
        ]

    else:

        raise ValueError(

            "\nCould not find mean "
            "in scaler:\n"
            f"{path}"

        )


    # --------------------------------------------------------
    # Scale
    # --------------------------------------------------------

    if "scale_" in data:

        scale = data[
            "scale_"
        ]

    elif "scale" in data:

        scale = data[
            "scale"
        ]

    else:

        raise ValueError(

            "\nCould not find scale "
            "in scaler:\n"
            f"{path}"

        )


    # --------------------------------------------------------
    # Convert scalar/list/array into 1-D arrays
    # --------------------------------------------------------

    mean = np.atleast_1d(

        np.asarray(

            mean,

            dtype=float

        )

    )


    scale = np.atleast_1d(

        np.asarray(

            scale,

            dtype=float

        )

    )


    return mean, scale


# ============================================================
# 13. SCALE DATA
# ============================================================

def scale_data(
    X,
    mean,
    scale
):

    return (

        X - mean

    ) / scale


# ============================================================
# 14. INVERSE SCALE
# ============================================================

def inverse_scale(
    y,
    mean,
    scale
):

    return (

        y * scale

    ) + mean


# ============================================================
# 15. MODEL FILE PATH
# ============================================================

def model_file(

    dataset_name,

    parameter,

    model_name

):

    prefix = DATASET_PREFIX[
        dataset_name
    ]


    return os.path.join(

        MODEL_DIR,

        f"{prefix}_{parameter}_{model_name}.keras"

    )


# ============================================================
# 16. INPUT SCALER FILE PATH
# ============================================================

def input_scaler_file(
    dataset_name
):

    prefix = DATASET_PREFIX[
        dataset_name
    ]


    return os.path.join(

        MODEL_DIR,

        f"{prefix}_input_scaler.json"

    )


# ============================================================
# 17. TARGET SCALER FILE PATH
# ============================================================

def target_scaler_file(

    dataset_name,

    parameter

):

    prefix = DATASET_PREFIX[
        dataset_name
    ]


    return os.path.join(

        MODEL_DIR,

        f"{prefix}_{parameter}_target_scaler.json"

    )


# ============================================================
# 18. CHECK FILE
# ============================================================

def check_file(
    path
):

    if not os.path.exists(
        path
    ):

        raise FileNotFoundError(

            "\nRequired file was not found:\n"

            f"{path}\n\n"

            "Please check your Google Drive "
            "models/data directory."

        )


    return True


# ============================================================
# 19. LOAD MODEL WITH CACHE
# ============================================================

def get_model(

    dataset_name,

    parameter

):

    model_name = BEST_MODELS[
        dataset_name
    ][parameter]


    # --------------------------------------------------------
    # Persistence model
    # --------------------------------------------------------

    if model_name == "Persistence":

        return None


    # --------------------------------------------------------
    # Cache key
    # --------------------------------------------------------

    key = (

        dataset_name,

        parameter,

        model_name

    )


    # --------------------------------------------------------
    # Return cached model
    # --------------------------------------------------------

    if key in MODEL_CACHE:

        return MODEL_CACHE[
            key
        ]


    # --------------------------------------------------------
    # Get model path
    # --------------------------------------------------------

    path = model_file(

        dataset_name,

        parameter,

        model_name

    )


    check_file(
        path
    )


    print(

        f"Loading model: "
        f"{os.path.basename(path)}"

    )


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(

        path,

        compile=False

    )


    # --------------------------------------------------------
    # Cache
    # --------------------------------------------------------

    MODEL_CACHE[
        key
    ] = model


    return model


# ============================================================
# 20. LOAD DATASET
# ============================================================

def load_dataset(

    dataset_name,

    data_file

):

    print(
        "\nLoading dataset..."
    )


    # --------------------------------------------------------
    # Check CSV
    # --------------------------------------------------------

    check_file(
        data_file
    )


    # --------------------------------------------------------
    # Read CSV
    # --------------------------------------------------------

    raw_df = pd.read_csv(
        data_file
    )


    print(
        "Raw shape:",
        raw_df.shape
    )


    # --------------------------------------------------------
    # Extract 9 parameters
    # --------------------------------------------------------

    df = get_parameter_dataframe(
        raw_df
    )


    # --------------------------------------------------------
    # Convert numeric
    # --------------------------------------------------------

    for parameter in PARAMETERS:

        df[
            parameter
        ] = pd.to_numeric(

            df[
                parameter
            ],

            errors="coerce"

        )


    # --------------------------------------------------------
    # Remove missing rows
    # --------------------------------------------------------

    df = df.dropna(

        subset=PARAMETERS

    ).reset_index(
        drop=True
    )


    print(
        "Clean shape:",
        df.shape
    )


    # --------------------------------------------------------
    # Minimum history check
    # --------------------------------------------------------

    if len(df) < WINDOW_SIZE:

        raise ValueError(

            f"\nOnly {len(df)} valid "
            "observations available.\n"

            f"At least {WINDOW_SIZE} "
            "are required."

        )


    return df


# ============================================================
# 21. CURRENT DIGITAL TWIN STATE
# ============================================================

def get_current_state(
    data
):

    latest = data.iloc[
        -1
    ]


    current_state = {}


    for parameter in PARAMETERS:

        current_state[
            parameter
        ] = float(

            latest[
                parameter
            ]

        )


    return current_state


# ============================================================
# 22. FORECAST ONE PARAMETER
# ============================================================

def forecast_parameter(

    dataset_name,

    parameter,

    history

):

    model_name = BEST_MODELS[
        dataset_name
    ][parameter]


    # ========================================================
    # PERSISTENCE
    # ========================================================

    if model_name == "Persistence":

        return float(

            history[
                parameter
            ].iloc[-1]

        )


    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = get_model(

        dataset_name,

        parameter

    )


    # ========================================================
    # INPUT SCALER
    # ========================================================

    scaler_path = input_scaler_file(

        dataset_name

    )


    check_file(
        scaler_path
    )


    input_mean, input_scale = (

        load_scaler_json(

            scaler_path

        )

    )


    # ========================================================
    # PREPARE INPUT
    # ========================================================

    X = history[
        PARAMETERS
    ].values.astype(
        float
    )


    expected_shape = (

        WINDOW_SIZE,

        len(PARAMETERS)

    )


    if X.shape != expected_shape:

        raise ValueError(

            "\nIncorrect input shape.\n"

            f"Expected: {expected_shape}\n"

            f"Received: {X.shape}"

        )


    # ========================================================
    # SCALE INPUT
    # ========================================================

    X_scaled = scale_data(

        X,

        input_mean,

        input_scale

    )


    # ========================================================
    # BATCH DIMENSION
    # ========================================================

    X_scaled = X_scaled.reshape(

        1,

        WINDOW_SIZE,

        len(PARAMETERS)

    )


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    prediction_scaled = model.predict(

        X_scaled,

        verbose=0

    )


    prediction_scaled = np.asarray(

        prediction_scaled

    ).reshape(
        -1
    )[0]


    # ========================================================
    # TARGET SCALER
    # ========================================================

    target_scaler_path = (

        target_scaler_file(

            dataset_name,

            parameter

        )

    )


    check_file(
        target_scaler_path
    )


    target_mean, target_scale = (

        load_scaler_json(

            target_scaler_path

        )

    )


    # ========================================================
    # SAFE SCALAR EXTRACTION
    # ========================================================
    #
    # Handles:
    #
    #   [7.2]
    #
    # and:
    #
    #   7.2
    #
    # ========================================================

    target_mean_value = float(

        target_mean.reshape(
            -1
        )[0]

    )


    target_scale_value = float(

        target_scale.reshape(
            -1
        )[0]

    )


    # ========================================================
    # INVERSE TRANSFORM
    # ========================================================

    prediction = inverse_scale(

        prediction_scaled,

        target_mean_value,

        target_scale_value

    )


    return float(
        prediction
    )


# ============================================================
# 23. FORECAST COMPLETE NEXT STATE
# ============================================================

def forecast_next_state(

    dataset_name,

    history

):

    predicted_state = {}


    print(
        "\nGenerating next-state forecast..."
    )


    for parameter in PARAMETERS:

        model_name = BEST_MODELS[
            dataset_name
        ][parameter]


        prediction = forecast_parameter(

            dataset_name,

            parameter,

            history

        )


        predicted_state[
            parameter
        ] = prediction


        print(

            f"  {parameter:10s} -> "
            f"{prediction:.6f} "
            f"({model_name})"

        )


    return predicted_state


# ============================================================
# 24. CALCULATE STATE DIFFERENCE
# ============================================================

def calculate_state_difference(

    current_state,

    predicted_state

):

    difference = {}


    for parameter in PARAMETERS:

        difference[
            parameter
        ] = (

            predicted_state[
                parameter
            ]

            -

            current_state[
                parameter
            ]

        )


    return difference


# ============================================================
# 25. CREATE DIGITAL TWIN STATE OBJECT
# ============================================================

def create_twin_state(

    dataset_name,

    timestamp,

    current_state,

    predicted_state,

    difference

):

    twin_state = {

        "digital_twin": {

            "name":
                "WQMS Digital Twin",

            "version":
                "1.0",

            "dataset":
                dataset_name,

            "timestamp":
                timestamp,

            "sampling_interval_hours":
                SAMPLING_HOURS,

            "forecast_horizon_hours":
                FORECAST_HORIZON_HOURS,

            "history_window_observations":
                WINDOW_SIZE,

            "history_window_hours":
                WINDOW_SIZE *
                SAMPLING_HOURS,

            "parameters":
                PARAMETERS,

            "current_state":
                current_state,

            "predicted_next_state":
                predicted_state,

            "state_difference":
                difference,

            "status":
                "ACTIVE"

        }

    }


    return twin_state


# ============================================================
# 26. SAVE DIGITAL TWIN JSON
# ============================================================

def save_twin_state(

    dataset_name,

    twin_state

):

    output_file = os.path.join(

        TWIN_DIR,

        f"{dataset_name.lower()}_twin_state.json"

    )


    with open(

        output_file,

        "w"

    ) as f:

        json.dump(

            twin_state,

            f,

            indent=4

        )


    return output_file


# ============================================================
# 27. CREATE FORECAST TABLE
# ============================================================

def create_forecast_table(

    dataset_name,

    timestamp,

    current_state,

    predicted_state

):

    rows = []


    for parameter in PARAMETERS:

        current_value = (
            current_state[
                parameter
            ]
        )


        predicted_value = (
            predicted_state[
                parameter
            ]
        )


        rows.append({

            "dataset":
                dataset_name,

            "timestamp":
                timestamp,

            "parameter":
                parameter,

            "current_value":
                current_value,

            "predicted_value":
                predicted_value,

            "difference":
                predicted_value -
                current_value,

            "model":
                BEST_MODELS[
                    dataset_name
                ][parameter]

        })


    return pd.DataFrame(
        rows
    )


# ============================================================
# 28. BUILD DIGITAL TWIN
# ============================================================

def build_digital_twin(

    dataset_name,

    data_file

):

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"BUILDING DIGITAL TWIN: "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    # ========================================================
    # LOAD DATASET
    # ========================================================

    df = load_dataset(

        dataset_name,

        data_file

    )


    # ========================================================
    # LAST 24 OBSERVATIONS
    # ========================================================

    history = df.iloc[

        -WINDOW_SIZE:

    ].copy()


    print(

        "\nUsing latest "
        f"{WINDOW_SIZE} observations "
        "for forecasting."

    )


    print(

        "History duration: "
        f"{WINDOW_SIZE * SAMPLING_HOURS} hours"

    )


    # ========================================================
    # CURRENT STATE
    # ========================================================

    current_state = (

        get_current_state(
            df
        )

    )


    # ========================================================
    # PREDICT NEXT STATE
    # ========================================================

    predicted_state = (

        forecast_next_state(

            dataset_name,

            history

        )

    )


    # ========================================================
    # STATE DIFFERENCE
    # ========================================================

    difference = (

        calculate_state_difference(

            current_state,

            predicted_state

        )

    )


    # ========================================================
    # TIMESTAMP
    # ========================================================

    timestamp = (

        datetime.now().isoformat()

    )


    # ========================================================
    # CREATE TWIN STATE
    # ========================================================

    twin_state = create_twin_state(

        dataset_name,

        timestamp,

        current_state,

        predicted_state,

        difference

    )


    # ========================================================
    # SAVE JSON
    # ========================================================

    json_file = save_twin_state(

        dataset_name,

        twin_state

    )


    # ========================================================
    # CREATE FORECAST TABLE
    # ========================================================

    forecast_df = (

        create_forecast_table(

            dataset_name,

            timestamp,

            current_state,

            predicted_state

        )

    )


    # ========================================================
    # SAVE CSV
    # ========================================================

    forecast_file = os.path.join(

        TWIN_DIR,

        f"{dataset_name.lower()}_forecast.csv"

    )


    forecast_df.to_csv(

        forecast_file,

        index=False

    )


    # ========================================================
    # DISPLAY CURRENT STATE
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"CURRENT DIGITAL TWIN STATE â€” "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    for parameter in PARAMETERS:

        print(

            f"{parameter:10s} : "
            f"{current_state[parameter]:12.6f}"

        )


    # ========================================================
    # DISPLAY PREDICTED STATE
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"PREDICTED NEXT STATE â€” "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    for parameter in PARAMETERS:

        print(

            f"{parameter:10s} : "
            f"{predicted_state[parameter]:12.6f}"

        )


    # ========================================================
    # DISPLAY PREDICTED CHANGE
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        "PREDICTED STATE CHANGE"
    )

    print(
        "=" * 70
    )


    for parameter in PARAMETERS:

        print(

            f"{parameter:10s} : "
            f"{difference[parameter]:+12.6f}"

        )


    # ========================================================
    # DISPLAY MODELS
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        "MODEL USED FOR EACH PARAMETER"
    )

    print(
        "=" * 70
    )


    for parameter in PARAMETERS:

        print(

            f"{parameter:10s} : "
            f"{BEST_MODELS[dataset_name][parameter]}"

        )


    # ========================================================
    # OUTPUT FILES
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        "DIGITAL TWIN OUTPUT FILES"
    )

    print(
        "=" * 70
    )


    print(
        "\nTwin State JSON:"
    )

    print(
        json_file
    )


    print(
        "\nForecast CSV:"
    )

    print(
        forecast_file
    )


    return {

        "dataset":
            dataset_name,

        "current_state":
            current_state,

        "predicted_state":
            predicted_state,

        "difference":
            difference,

        "forecast_table":
            forecast_df,

        "twin_state":
            twin_state

    }


# ============================================================
# 29. VERIFY REQUIRED FILES
# ============================================================

def verify_required_files(

    dataset_name

):

    print("\n")

    print(
        "=" * 70
    )

    print(

        f"VERIFYING FILES â€” "
        f"{dataset_name}"

    )

    print(
        "=" * 70
    )


    # ========================================================
    # INPUT SCALER
    # ========================================================

    input_scaler = (

        input_scaler_file(

            dataset_name

        )

    )


    print(
        "\nInput scaler:"
    )


    print(
        os.path.basename(
            input_scaler
        )
    )


    if os.path.exists(
        input_scaler
    ):

        print(
            "  âœ“ FOUND"
        )

    else:

        print(
            "  âœ— MISSING"
        )


    # ========================================================
    # PARAMETER MODELS
    # ========================================================

    for parameter in PARAMETERS:

        model_name = BEST_MODELS[
            dataset_name
        ][parameter]


        print(
            f"\n{parameter}: "
            f"{model_name}"
        )


        # ----------------------------------------------------
        # Persistence
        # ----------------------------------------------------

        if model_name == "Persistence":

            print(

                "  Model: Persistence "
                "(no .keras file required)"

            )

            continue


        # ----------------------------------------------------
        # Model path
        # ----------------------------------------------------

        model_path = model_file(

            dataset_name,

            parameter,

            model_name

        )


        # ----------------------------------------------------
        # Target scaler
        # ----------------------------------------------------

        scaler_path = target_scaler_file(

            dataset_name,

            parameter

        )


        print(

            "  Model: "
            f"{os.path.basename(model_path)}"

        )


        if os.path.exists(
            model_path
        ):

            print(
                "    âœ“ FOUND"
            )

        else:

            print(
                "    âœ— MISSING"
            )


        print(

            "  Target scaler: "
            f"{os.path.basename(scaler_path)}"

        )


        if os.path.exists(
            scaler_path
        ):

            print(
                "    âœ“ FOUND"
            )

        else:

            print(
                "    âœ— MISSING"
            )


# ============================================================
# 30. INSPECT SCALER
# ============================================================
#
# Optional diagnostic function.
#
# Example:
#
# inspect_scaler("Han", "pH")
#
# ============================================================

def inspect_scaler(

    dataset_name,

    parameter

):

    path = target_scaler_file(

        dataset_name,

        parameter

    )


    mean, scale = load_scaler_json(
        path
    )


    print("\n")

    print(
        "=" * 70
    )

    print(
        "SCALER INSPECTION"
    )

    print(
        "=" * 70
    )


    print(
        "\nFile:"
    )

    print(
        os.path.basename(
            path
        )
    )


    print(
        "\nMean:"
    )

    print(
        mean
    )


    print(
        "Mean shape:"
    )

    print(
        mean.shape
    )


    print(
        "\nScale:"
    )

    print(
        scale
    )


    print(
        "Scale shape:"
    )

    print(
        scale.shape
    )


# ============================================================
# 31. MAIN
# ============================================================

if __name__ == "__main__":

    print("\n")

    print(
        "=" * 70
    )

    print(
        "WQMS DIGITAL TWIN"
    )

    print(
        "=" * 70
    )


    # ========================================================
    # PROJECT INFORMATION
    # ========================================================

    print(
        "\nProject directory:"
    )

    print(
        PROJECT_DIR
    )


    print(
        "\nModel directory:"
    )

    print(
        MODEL_DIR
    )


    print(
        "\nData directory:"
    )

    print(

        os.path.join(

            PROJECT_DIR,

            "data"

        )

    )


    # ========================================================
    # VERIFY HAN
    # ========================================================

    verify_required_files(
        "Han"
    )


    # ========================================================
    # VERIFY JIN
    # ========================================================

    verify_required_files(
        "Jin"
    )


    # ========================================================
    # BUILD HAN DIGITAL TWIN
    # ========================================================

    han_result = build_digital_twin(

        "Han",

        HAN_DATA_FILE

    )


    # ========================================================
    # BUILD JIN DIGITAL TWIN
    # ========================================================

    jin_result = build_digital_twin(

        "Jin",

        JIN_DATA_FILE

    )


    # ========================================================
    # COMPLETE
    # ========================================================

    print("\n")

    print(
        "=" * 70
    )

    print(
        "DIGITAL TWIN BUILD COMPLETE"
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

            "han_twin_state.json"

        )

    )


    print(

        os.path.join(

            TWIN_DIR,

            "han_forecast.csv"

        )

    )


    print(

        os.path.join(

            TWIN_DIR,

            "jin_twin_state.json"

        )

    )


    print(

        os.path.join(

            TWIN_DIR,

            "jin_forecast.csv"

        )

    )
