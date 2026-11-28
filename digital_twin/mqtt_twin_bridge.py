from pathlib import Path
from collections import deque
from datetime import datetime
import json
import csv

import numpy as np
import joblib
import paho.mqtt.client as mqtt
import tensorflow as tf


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DIGITAL_TWIN_DIR = PROJECT_DIR / "digital_twin"
MODELS_DIR = PROJECT_DIR / "models"

SECURITY_MODELS_DIR = (
    DIGITAL_TWIN_DIR / "security_models"
)

MQTT_CONFIG_PATH = (
    DIGITAL_TWIN_DIR / "mqtt_config.json"
)

ANOMALY_THRESHOLDS_PATH = (
    DIGITAL_TWIN_DIR / "anomaly_thresholds.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 24

# Temporal GRU was trained using 12 residual observations
SECURITY_SEQUENCE_LENGTH = 12


DATASETS = [
    "Han",
    "Jin"
]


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
# TARGET-SPECIFIC MODEL SELECTION
# ============================================================

MODEL_SELECTION = {

    "Han": {

        "WT": "Persistence",

        "pH": "GRU",

        "DO": "Persistence",

        "CODMn": "GRU",

        "NH3-N": "Persistence",

        "TP": "Persistence",

        "TN": "Persistence",

        "EC": "GRU",

        "Turbidity": "Persistence"
    },


    "Jin": {

        "WT": "GRU",

        "pH": "LSTM",

        "DO": "GRU",

        "CODMn": "GRU",

        "NH3-N": "GRU",

        "TP": "Persistence",

        "TN": "GRU",

        "EC": "GRU",

        "Turbidity": "LSTM"
    }
}


# ============================================================
# LOAD MQTT CONFIGURATION
# ============================================================

with open(MQTT_CONFIG_PATH, "r") as f:

    mqtt_config = json.load(f)


BROKER = mqtt_config["broker"]

PORT = mqtt_config["port"]

QOS = mqtt_config.get("qos", 1)

TOPICS = mqtt_config["topics"]


# ============================================================
# LOAD ANOMALY THRESHOLDS
# ============================================================

with open(
    ANOMALY_THRESHOLDS_PATH,
    "r"
) as f:

    ANOMALY_THRESHOLDS = json.load(f)


# ============================================================
# RUNTIME HISTORY
# ============================================================

# 24 observations required for forecasting

history = {

    "Han": deque(
        maxlen=WINDOW_SIZE
    ),

    "Jin": deque(
        maxlen=WINDOW_SIZE
    )
}


# ============================================================
# PREVIOUS FORECAST
# ============================================================

# The forecast generated from observations t-23 ... t
# is evaluated when observation t+1 arrives.

pending_forecast = {

    "Han": None,

    "Jin": None
}


# ============================================================
# SECURITY RESIDUAL HISTORY
# ============================================================

# The Temporal GRU requires a sequence of residual vectors.

security_residual_history = {

    "Han": deque(
        maxlen=SECURITY_SEQUENCE_LENGTH
    ),

    "Jin": deque(
        maxlen=SECURITY_SEQUENCE_LENGTH
    )
}


# ============================================================
# LOAD INPUT SCALERS
# ============================================================

INPUT_SCALERS = {}


def load_input_scaler(dataset):

    path = (
        MODELS_DIR /
        f"{dataset}_River_processed_input_scaler.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Input scaler not found:\n{path}"
        )

    with open(path, "r") as f:

        data = json.load(f)

    mean = np.array(
        data["mean"],
        dtype=np.float32
    )

    scale = np.array(
        data["scale"],
        dtype=np.float32
    )

    return mean, scale


for dataset in DATASETS:

    INPUT_SCALERS[dataset] = (
        load_input_scaler(dataset)
    )


# ============================================================
# LOAD TARGET SCALERS
# ============================================================

TARGET_SCALERS = {}


def load_target_scaler(
    dataset,
    parameter
):

    path = (
        MODELS_DIR /
        f"{dataset}_River_processed_"
        f"{parameter}_target_scaler.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Target scaler not found:\n{path}"
        )

    with open(path, "r") as f:

        data = json.load(f)

    return (
        float(data["mean"]),
        float(data["scale"])
    )


for dataset in DATASETS:

    TARGET_SCALERS[dataset] = {}

    for parameter in PARAMETERS:

        TARGET_SCALERS[dataset][parameter] = (
            load_target_scaler(
                dataset,
                parameter
            )
        )


# ============================================================
# LOAD FORECASTING MODELS
# ============================================================

FORECAST_MODELS = {

    "Han": {},

    "Jin": {}
}


print("\nLoading forecasting models...")


for dataset in DATASETS:

    for parameter in PARAMETERS:

        model_type = (
            MODEL_SELECTION
            [dataset]
            [parameter]
        )

        if model_type in [
            "GRU",
            "LSTM"
        ]:

            model_path = (

                MODELS_DIR /

                f"{dataset}_River_processed_"
                f"{parameter}_{model_type}.keras"
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    f"Forecasting model not found:\n"
                    f"{model_path}"
                )

            print(
                f"Loading {dataset} "
                f"{parameter} "
                f"{model_type} model..."
            )

            FORECAST_MODELS[
                dataset
            ][parameter] = (

                tf.keras.models.load_model(
                    model_path
                )
            )


# ============================================================
# LOAD HYBRID SECURITY MODELS
# ============================================================

SECURITY_MODELS = {

    "Han": {},

    "Jin": {}
}


print("\nLoading security models...")


for dataset in DATASETS:

    dataset_prefix = dataset.lower()

    isolation_forest_path = (

        SECURITY_MODELS_DIR /

        f"{dataset_prefix}_"
        f"isolation_forest.pkl"
    )

    temporal_gru_path = (

        SECURITY_MODELS_DIR /

        f"{dataset_prefix}_"
        f"temporal_gru.keras"
    )

    residual_scaler_path = (

        SECURITY_MODELS_DIR /

        f"{dataset_prefix}_"
        f"residual_scaler.npz"
    )

    security_summary_path = (

        DIGITAL_TWIN_DIR /

        f"{dataset_prefix}_"
        f"hybrid_security_summary.json"
    )


    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not isolation_forest_path.exists():

        raise FileNotFoundError(
            f"Isolation Forest model not found:\n"
            f"{isolation_forest_path}"
        )


    if not temporal_gru_path.exists():

        raise FileNotFoundError(
            f"Temporal GRU model not found:\n"
            f"{temporal_gru_path}"
        )


    if not residual_scaler_path.exists():

        raise FileNotFoundError(
            f"Residual scaler not found:\n"
            f"{residual_scaler_path}"
        )


    # --------------------------------------------------------
    # Load Isolation Forest
    # --------------------------------------------------------

    print(
        f"Loading {dataset} "
        f"Isolation Forest..."
    )

    isolation_forest = joblib.load(
        isolation_forest_path
    )


    # --------------------------------------------------------
    # Load Temporal GRU
    # --------------------------------------------------------

    print(
        f"Loading {dataset} "
        f"Temporal GRU..."
    )

    temporal_gru = (
        tf.keras.models.load_model(
            temporal_gru_path
        )
    )


    # --------------------------------------------------------
    # Load residual scaler
    # --------------------------------------------------------

    scaler_data = np.load(
        residual_scaler_path
    )

    scaler_mean = np.array(
        scaler_data["mean"],
        dtype=np.float32
    )

    scaler_scale = np.array(
        scaler_data["scale"],
        dtype=np.float32
    )


    # --------------------------------------------------------
    # Load GRU threshold
    # --------------------------------------------------------

    gru_threshold = None

    if security_summary_path.exists():

        with open(
            security_summary_path,
            "r"
        ) as f:

            security_summary = json.load(f)

        gru_threshold = (
            security_summary.get(
                "temporal_gru_threshold"
            )
        )


    SECURITY_MODELS[
        dataset
    ] = {

        "isolation_forest":
            isolation_forest,

        "temporal_gru":
            temporal_gru,

        "scaler_mean":
            scaler_mean,

        "scaler_scale":
            scaler_scale,

        "gru_threshold":
            (
                float(gru_threshold)
                if gru_threshold is not None
                else None
            )
    }


# ============================================================
# FORECAST GENERATION
# ============================================================

def generate_forecast(dataset):

    # Need 24 observations

    if len(history[dataset]) < WINDOW_SIZE:

        return None


    # --------------------------------------------------------
    # Get input scaler
    # --------------------------------------------------------

    input_mean, input_scale = (
        INPUT_SCALERS[dataset]
    )


    # --------------------------------------------------------
    # Convert history to numpy
    # --------------------------------------------------------

    window = np.array(
        list(history[dataset]),
        dtype=np.float32
    )


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    normalized = (
        window - input_mean
    ) / input_scale


    normalized = normalized.reshape(
        1,
        WINDOW_SIZE,
        len(PARAMETERS)
    )


    # --------------------------------------------------------
    # Forecast every parameter
    # --------------------------------------------------------

    forecast = {}


    for parameter_index, parameter in enumerate(
        PARAMETERS
    ):

        model_type = (
            MODEL_SELECTION
            [dataset]
            [parameter]
        )


        current_value = float(
            window[
                -1,
                parameter_index
            ]
        )


        # ====================================================
        # PERSISTENCE
        # ====================================================

        if model_type == "Persistence":

            predicted_value = (
                current_value
            )


        # ====================================================
        # GRU / LSTM
        # ====================================================

        else:

            model = (
                FORECAST_MODELS
                [dataset]
                [parameter]
            )


            scaled_prediction = (
                model.predict(
                    normalized,
                    verbose=0
                )
            )


            scaled_prediction = float(
                np.asarray(
                    scaled_prediction
                ).reshape(-1)[0]
            )


            target_mean, target_scale = (
                TARGET_SCALERS
                [dataset]
                [parameter]
            )


            predicted_value = (

                scaled_prediction
                * target_scale

                + target_mean
            )


        # ----------------------------------------------------
        # Save forecast
        # ----------------------------------------------------

        forecast[parameter] = {

            "current_value":
                current_value,

            "predicted_value":
                float(predicted_value),

            "difference":
                float(
                    predicted_value
                    - current_value
                ),

            "model":
                model_type
        }


    return forecast


# ============================================================
# ANOMALY DETECTION
# ============================================================

def evaluate_anomaly(
    dataset,
    actual_state,
    forecast
):

    if forecast is None:

        return None


    thresholds = (
        ANOMALY_THRESHOLDS
        [dataset]
    )


    residuals = {}

    parameter_status = {}

    anomalous_parameters = []


    for parameter in PARAMETERS:

        actual = float(
            actual_state[parameter]
        )

        predicted = float(
            forecast[parameter]
            ["predicted_value"]
        )


        absolute_residual = abs(
            actual - predicted
        )


        threshold = float(
            thresholds
            [parameter]
            ["threshold"]
        )


        if absolute_residual > threshold:

            status = "ANOMALY"

            anomalous_parameters.append(
                parameter
            )

        else:

            status = "NORMAL"


        residuals[parameter] = {

            "actual":
                actual,

            "predicted":
                predicted,

            "absolute_residual":
                float(
                    absolute_residual
                ),

            "threshold":
                threshold,

            "status":
                status
        }


        parameter_status[
            parameter
        ] = status


    overall_status = (

        "ANOMALY"

        if anomalous_parameters

        else "NORMAL"
    )


    return {

        "status":
            overall_status,

        "anomalous_parameters":
            anomalous_parameters,

        "parameter_status":
            parameter_status,

        "residuals":
            residuals,

        "threshold_source":
            "anomaly_thresholds.json",

        "threshold_method":
            "mean_abs_residual + 3 * std_abs_residual"
    }


# ============================================================
# HYBRID SECURITY DETECTION
# ============================================================

def evaluate_security(
    dataset,
    actual_state,
    forecast
):

    if forecast is None:

        return None


    security = (
        SECURITY_MODELS[dataset]
    )


    # --------------------------------------------------------
    # Construct 9-dimensional residual vector
    # --------------------------------------------------------

    residual_vector = np.array([

        float(
            actual_state[p]
        )
        -
        float(
            forecast[p]
            ["predicted_value"]
        )

        for p in PARAMETERS

    ], dtype=np.float32)


    # --------------------------------------------------------
    # Add residual to temporal history
    # --------------------------------------------------------

    security_residual_history[
        dataset
    ].append(
        residual_vector
    )


    # --------------------------------------------------------
    # Scale residual
    # --------------------------------------------------------

    mean = (
        security["scaler_mean"]
    )

    scale = (
        security["scaler_scale"]
    )


    # Prevent division by zero

    safe_scale = np.where(
        scale == 0,
        1.0,
        scale
    )


    scaled_residual = (

        residual_vector - mean

    ) / safe_scale


    # ========================================================
    # ISOLATION FOREST
    # ========================================================

    if_input = (
        scaled_residual
        .reshape(1, -1)
    )


    if_prediction = (

        security[
            "isolation_forest"
        ].predict(
            if_input
        )[0]
    )


    isolation_forest_alert = (
        if_prediction == -1
    )


    # ========================================================
    # TEMPORAL GRU
    # ========================================================

    temporal_gru_alert = False

    temporal_gru_score = None

    temporal_gru_threshold = (
        security["gru_threshold"]
    )


    # We need a complete 12-step residual
    # sequence before using the temporal GRU.

    if len(
        security_residual_history[
            dataset
        ]
    ) >= SECURITY_SEQUENCE_LENGTH:

        residual_sequence = np.array(

            list(
                security_residual_history[
                    dataset
                ]
            ),

            dtype=np.float32
        )


        # ----------------------------------------------------
        # Scale entire sequence
        # ----------------------------------------------------

        scaled_sequence = (

            residual_sequence - mean

        ) / safe_scale


        # ----------------------------------------------------
        # GRU expects:
        #
        # (batch, time, features)
        # ----------------------------------------------------

        gru_input = (
            scaled_sequence
            .reshape(
                1,
                SECURITY_SEQUENCE_LENGTH,
                len(PARAMETERS)
            )
        )


        gru_output = (
            security[
                "temporal_gru"
            ].predict(
                gru_input,
                verbose=0
            )
        )


        temporal_gru_score = float(

            np.asarray(
                gru_output
            ).reshape(-1)[0]
        )


        # ----------------------------------------------------
        # Compare against trained threshold
        # ----------------------------------------------------

        if temporal_gru_threshold is not None:

            temporal_gru_alert = (

                temporal_gru_score
                >
                temporal_gru_threshold
            )


    # ========================================================
    # COMBINED SECURITY DECISION
    # ========================================================

    if (
        isolation_forest_alert
        and temporal_gru_alert
    ):

        decision = "REJECT"

        detector = "BOTH"


    elif isolation_forest_alert:

        decision = "REJECT"

        detector = "ISOLATION_FOREST"


    elif temporal_gru_alert:

        decision = "REJECT"

        detector = "TEMPORAL_GRU"


    else:

        decision = "ACCEPT"

        detector = "NONE"


    # ========================================================
    # RETURN SECURITY RESULT
    # ========================================================

    result = {

        "decision":
            decision,

        "detector":
            detector,

        "isolation_forest": {

            "alert":
                bool(
                    isolation_forest_alert
                ),

            "prediction":
                int(
                    if_prediction
                )
        },


        "temporal_gru": {

            "alert":
                bool(
                    temporal_gru_alert
                ),

            "score":
                (
                    float(
                        temporal_gru_score
                    )
                    if temporal_gru_score
                    is not None

                    else None
                ),

            "threshold":
                (
                    float(
                        temporal_gru_threshold
                    )
                    if temporal_gru_threshold
                    is not None

                    else None
                ),

            "sequence_length":
                len(
                    security_residual_history[
                        dataset
                    ]
                )
        },


        "residual_vector": {

            parameter:
                float(
                    residual_vector[i]
                )

            for i, parameter
            in enumerate(PARAMETERS)
        }
    }


    return result


# ============================================================
# SAVE DIGITAL TWIN STATE
# ============================================================

def save_twin_state(
    dataset,
    sequence,
    timestamp,
    current_state,
    forecast,
    anomaly,
    security
):

    state = {

        "updated_at":
            datetime.now().isoformat(),

        "dataset":
            dataset,

        "source":
            "public_dataset_simulator",

        "sequence":
            sequence,

        "timestamp":
            timestamp,

        "history_length":
            len(
                history[dataset]
            ),


        "current_state":
            current_state,


        "forecast":
            forecast,


        "anomaly":
            anomaly,


        "security":
            security,


        "semantic":
            None
    }


    output_path = (

        DIGITAL_TWIN_DIR /

        f"{dataset.lower()}_"
        f"live_twin_state.json"
    )


    with open(
        output_path,
        "w"
    ) as f:

        json.dump(
            state,
            f,
            indent=4
        )


    return output_path


# ============================================================
# SAVE LIVE HISTORY
# ============================================================

def save_history(
    dataset,
    payload
):

    output_path = (

        DIGITAL_TWIN_DIR /

        f"{dataset.lower()}_"
        f"live_twin_history.csv"
    )


    file_exists = (
        output_path.exists()
    )


    with open(
        output_path,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)


        if not file_exists:

            writer.writerow([

                "received_at",

                "dataset",

                "sequence",

                "timestamp"

            ] + PARAMETERS)


        writer.writerow([

            datetime.now().isoformat(),

            dataset,

            payload["sequence"],

            payload["timestamp"]

        ] + [

            payload["telemetry"][p]

            for p in PARAMETERS
        ])


# ============================================================
# MQTT MESSAGE HANDLER
# ============================================================

def on_message(
    client,
    userdata,
    msg
):

    try:

        # ====================================================
        # DECODE MESSAGE
        # ====================================================

        payload = json.loads(
            msg.payload.decode()
        )


        dataset = payload[
            "dataset"
        ]


        sequence = payload[
            "sequence"
        ]


        timestamp = payload[
            "timestamp"
        ]


        telemetry = payload[
            "telemetry"
        ]


        # ====================================================
        # VALIDATE DATASET
        # ====================================================

        if dataset not in DATASETS:

            print(
                f"\nUnknown dataset: "
                f"{dataset}"
            )

            return


        # ====================================================
        # VALIDATE PARAMETERS
        # ====================================================

        for parameter in PARAMETERS:

            if parameter not in telemetry:

                print(
                    f"\nMissing parameter: "
                    f"{parameter}"
                )

                return


        # ====================================================
        # CURRENT STATE
        # ====================================================

        current_state = {

            parameter:
                float(
                    telemetry[parameter]
                )

            for parameter in PARAMETERS
        }


        # ====================================================
        # EVALUATE PREVIOUS FORECAST
        # ====================================================

        anomaly = None

        security_result = None


        if (
            pending_forecast[dataset]
            is not None
        ):

            previous_forecast = (
                pending_forecast[
                    dataset
                ]
            )


            # ------------------------------------------------
            # Anomaly detection
            # ------------------------------------------------

            anomaly = evaluate_anomaly(

                dataset,

                current_state,

                previous_forecast
            )


            # ------------------------------------------------
            # Hybrid security
            # ------------------------------------------------

            security_result = (
                evaluate_security(

                    dataset,

                    current_state,

                    previous_forecast
                )
            )


        # ====================================================
        # ADD CURRENT OBSERVATION
        # ====================================================

        history[
            dataset
        ].append([

            current_state[p]

            for p in PARAMETERS
        ])


        # ====================================================
        # SAVE HISTORY
        # ====================================================

        save_history(

            dataset,

            payload
        )


        # ====================================================
        # GENERATE NEXT FORECAST
        # ====================================================

        forecast = (
            generate_forecast(
                dataset
            )
        )


        # Store forecast for evaluation
        # against the NEXT observation.

        if forecast is not None:

            pending_forecast[
                dataset
            ] = forecast


        # ====================================================
        # SAVE DIGITAL TWIN STATE
        # ====================================================

        state_path = save_twin_state(

            dataset,

            sequence,

            timestamp,

            current_state,

            forecast,

            anomaly,

            security_result
        )


        # ====================================================
        # DISPLAY
        # ====================================================

        print(
            "\n" + "=" * 70
        )


        print(
            f"Dataset: {dataset}"
        )


        print(
            f"Sequence: {sequence}"
        )


        print(
            f"History: "
            f"{len(history[dataset])}"
            f"/{WINDOW_SIZE}"
        )


        # ====================================================
        # CURRENT STATE
        # ====================================================

        print(
            "\nCurrent State:"
        )


        for parameter in PARAMETERS:

            print(

                f"  "
                f"{parameter:<10} "
                f"{current_state[parameter]:.6f}"
            )


        # ====================================================
        # FORECAST
        # ====================================================

        if forecast is not None:

            print(
                "\nNext Forecast:"
            )


            for parameter in PARAMETERS:

                item = (
                    forecast[parameter]
                )


                print(

                    f"  "
                    f"{parameter:<10} "

                    f"{item['predicted_value']:.6f} "

                    f"({item['model']})"
                )


        else:

            print(

                "\nForecast: "
                "waiting for 24 observations"
            )


        # ====================================================
        # ANOMALY
        # ====================================================

        if anomaly is not None:

            print(
                "\nAnomaly Detection:"
            )


            print(

                f"  Status: "
                f"{anomaly['status']}"
            )


            if (
                anomaly[
                    "anomalous_parameters"
                ]
            ):

                print(

                    "  Anomalous parameters: "

                    + ", ".join(

                        anomaly[
                            "anomalous_parameters"
                        ]
                    )
                )


                for parameter in (

                    anomaly[
                        "anomalous_parameters"
                    ]
                ):

                    item = (

                        anomaly[
                            "residuals"
                        ][parameter]
                    )


                    print(

                        f"    {parameter}: "

                        f"residual="

                        f"{item['absolute_residual']:.6f}, "

                        f"threshold="

                        f"{item['threshold']:.6f}"
                    )


            else:

                print(

                    "  "
                    "Anomalous parameters: "
                    "None"
                )


        else:

            print(

                "\nAnomaly Detection: "

                "waiting for first forecast"
            )


        # ====================================================
        # SECURITY
        # ====================================================

        if security_result is not None:

            print(
                "\nSecurity Detection:"
            )


            print(

                f"  Decision: "
                f"{security_result['decision']}"
            )


            print(

                f"  Detector: "
                f"{security_result['detector']}"
            )


            # ------------------------------------------------
            # Isolation Forest
            # ------------------------------------------------

            if_status = (

                "ALERT"

                if security_result[
                    "isolation_forest"
                ]["alert"]

                else "NORMAL"
            )


            print(

                f"  Isolation Forest: "
                f"{if_status}"
            )


            # ------------------------------------------------
            # Temporal GRU
            # ------------------------------------------------

            gru_info = (

                security_result[
                    "temporal_gru"
                ]
            )


            if gru_info["score"] is None:

                print(

                    "  Temporal GRU: "
                    "waiting for 12 residuals"
                )

            else:

                gru_status = (

                    "ALERT"

                    if gru_info["alert"]

                    else "NORMAL"
                )


                print(

                    f"  Temporal GRU: "
                    f"{gru_status}"
                )


                print(

                    f"    Score: "
                    f"{gru_info['score']:.6f}"
                )


                print(

                    f"    Threshold: "
                    f"{gru_info['threshold']:.6f}"
                )


        else:

            print(

                "\nSecurity Detection: "

                "waiting for first forecast"
            )


        # ====================================================
        # STATE FILE
        # ====================================================

        print(

            f"\nState saved: "
            f"{state_path}"
        )


        print(
            "=" * 70
        )


    except Exception as e:

        print(
            "\nERROR processing "
            f"MQTT message: {e}"
        )

        import traceback

        traceback.print_exc()


# ============================================================
# MQTT CONNECTION
# ============================================================

client = mqtt.Client()


client.on_message = on_message


print(
    "\nDIGITAL TWIN + "
    "ANOMALY + HYBRID SECURITY BRIDGE"
)


print(
    f"Broker: "
    f"{BROKER}:{PORT}"
)


# ============================================================
# CONNECT
# ============================================================

client.connect(
    BROKER,
    PORT,
    60
)


# ============================================================
# SUBSCRIBE
# ============================================================

for dataset in DATASETS:

    # mqtt_config uses lowercase keys:
    # "han" and "jin"

    topic = TOPICS[
        dataset.lower()
    ]


    client.subscribe(
        topic,
        qos=QOS
    )


    print(
        f"Subscribed: {topic}"
    )


# ============================================================
# START MQTT LOOP
# ============================================================

print(
    "\nWaiting for MQTT telemetry..."
)


client.loop_forever()