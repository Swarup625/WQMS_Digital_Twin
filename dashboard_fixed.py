from pathlib import Path
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DIGITAL_TWIN_DIR = PROJECT_DIR / "digital_twin"

DASHBOARD_DIR = PROJECT_DIR / "dashboard"
TEMPLATES_DIR = DASHBOARD_DIR / "templates"
STATIC_DIR = DASHBOARD_DIR / "static"

LOG_DIR = DIGITAL_TWIN_DIR / "dashboard_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="WQMS Secure Digital Twin",
    version="1.0"
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# ============================================================
# PROCESS TABLES
# ============================================================

script_processes = {
    "twin": None,
    "anomaly": None,
    "security": None,
    "semantic": None,
}

mqtt_processes = {
    "publisher": None,
    "bridge": None,
}


# ============================================================
# JSON READER
# ============================================================

def read_json(filename, retries=8, delay=0.05):

    path = DIGITAL_TWIN_DIR / filename

    if not path.exists():

        return {
            "status": "not_available",
            "message": f"{path.name} not found"
        }

    last_error = None

    for _ in range(retries):

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                return json.load(file)

        except (
            json.JSONDecodeError,
            PermissionError,
            OSError
        ) as exc:

            last_error = exc
            time.sleep(delay)

    return {
        "status": "temporarily_unavailable",
        "message": (
            f"Could not read {path.name}: "
            f"{last_error}"
        )
    }


# ============================================================
# MQTT STREAM READER
# ============================================================

def read_mqtt_stream(river):

    """
    Read the MQTT CSV for the current session.

    Invalid/partial rows are skipped individually rather than
    causing the complete MQTT session to disappear.
    """

    river = river.lower()

    if river not in ("han", "jin"):
        return []

    log_path = (
        DIGITAL_TWIN_DIR
        / "mqtt_logs"
        / f"{river}_mqtt_stream.csv"
    )

    if not log_path.exists():
        return []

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

    rows = []

    try:

        with open(
            log_path,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                return []

            required_columns = {
                "sequence",
                "timestamp",
                *parameters
            }

            if not required_columns.issubset(
                set(reader.fieldnames)
            ):
                return []

            for row in reader:

                if not row:
                    continue

                try:
                    sequence = int(
                        str(
                            row.get(
                                "sequence",
                                ""
                            )
                        ).strip()
                    )
                except (
                    TypeError,
                    ValueError
                ):
                    continue

                values = {}
                valid = True

                for parameter in parameters:

                    try:
                        value = float(
                            row.get(parameter)
                        )
                    except (
                        TypeError,
                        ValueError
                    ):
                        valid = False
                        break

                    if not math.isfinite(value):
                        valid = False
                        break

                    values[parameter] = value

                if not valid:
                    continue

                normalized_row = {
                    "sequence": str(sequence),
                    "timestamp": row.get(
                        "timestamp",
                        ""
                    )
                }

                normalized_row.update(values)
                rows.append(normalized_row)

    except (
        PermissionError,
        OSError,
        csv.Error
    ):
        return []

    rows.sort(
        key=lambda item:
            int(item["sequence"])
    )

    return rows

# ============================================================
# PROCESS HELPERS
# ============================================================

def process_running(process):

    return (
        process is not None
        and process.poll() is None
    )


def stop_process(process, timeout=5):

    if process is None:
        return False

    if process.poll() is not None:
        return False

    try:

        if os.name == "nt":
            process.terminate()
        else:
            process.send_signal(signal.SIGTERM)

        process.wait(timeout=timeout)

        return True

    except Exception:

        try:
            process.kill()
        except Exception:
            pass

        return True


def start_python_process(
    table,
    key,
    script_name,
    log_name
):

    existing = table.get(key)

    if process_running(existing):

        return {
            "success": True,
            "already_running": True,
            "message": f"{script_name} is already running.",
            "pid": existing.pid
        }

    script_path = DIGITAL_TWIN_DIR / script_name

    if not script_path.exists():

        return {
            "success": False,
            "message": f"Script not found: {script_path}"
        }

    log_path = LOG_DIR / log_name

    try:

        log_file = open(
            log_path,
            "a",
            encoding="utf-8",
            buffering=1
        )

        log_file.write(
            "\n\n"
            + "=" * 80
            + "\n"
            + f"STARTING {script_name}\n"
            + f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            + "=" * 80
            + "\n"
        )

        log_file.flush()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        creationflags = 0

        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        process = subprocess.Popen(
            [
                sys.executable,
                str(script_path)
            ],
            cwd=str(PROJECT_DIR),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            creationflags=creationflags
        )

        table[key] = process

        return {
            "success": True,
            "already_running": False,
            "message": f"{script_name} started successfully.",
            "pid": process.pid
        }

    except Exception as exc:

        return {
            "success": False,
            "message": str(exc)
        }


def process_info(process):

    if process is None:

        return {
            "running": False,
            "pid": None,
            "return_code": None
        }

    return {
        "running": process_running(process),
        "pid": process.pid,
        "return_code": process.poll()
    }


# ============================================================
# MAIN DASHBOARD
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )


# ============================================================
# SEMANTIC DASHBOARD
# ============================================================

@app.get("/semantic", response_class=HTMLResponse)
async def semantic_dashboard(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="semantic.html",
        context={"request": request}
    )


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
async def health():

    return {
        "status": "running",
        "project": "WQMS Secure Digital Twin"
    }


# ============================================================
# LIVE STATE
# ============================================================

@app.get("/api/live-state/{river}")
async def get_live_state(river: str):

    river = river.lower()

    files = {
        "han": "han_live_twin_state.json",
        "jin": "jin_live_twin_state.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# DIGITAL TWIN STATE
# ============================================================

@app.get("/api/state/{river}")
async def get_state(river: str):

    river = river.lower()

    files = {
        "han": "han_twin_state.json",
        "jin": "jin_twin_state.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# ANOMALY
# ============================================================

@app.get("/api/anomaly/{river}")
async def get_anomaly(river: str):

    river = river.lower()

    files = {
        "han": "han_anomaly_summary.json",
        "jin": "jin_anomaly_summary.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# SECURITY
# ============================================================

@app.get("/api/security/{river}")
async def get_security(river: str):

    river = river.lower()

    files = {
        "han": "han_hybrid_security_summary.json",
        "jin": "jin_hybrid_security_summary.json"
    }

    if river not in files:

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    return read_json(files[river])


# ============================================================
# STATIC SEMANTIC API
# ============================================================

@app.get("/api/semantic/{river}")
async def get_semantic(
    river: str,
    task: str = "DO_FORECASTING"
):

    river = river.lower()

    if river not in ("han", "jin"):

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    config_path = (
        DIGITAL_TWIN_DIR /
        "semantic_config.json"
    )

    if not config_path.exists():

        return JSONResponse(
            {
                "status": "error",
                "message": "semantic_config.json not found"
            },
            status_code=404
        )

    try:

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            config = json.load(file)

    except Exception as exc:

        return JSONResponse(
            {
                "status": "error",
                "message": str(exc)
            },
            status_code=500
        )

    tasks = config.get(
        "tasks",
        {}
    )

    if task not in tasks:

        return JSONResponse(
            {
                "status": "error",
                "message": f"Unknown semantic task: {task}",
                "available_tasks": list(tasks.keys())
            },
            status_code=400
        )

    task_config = tasks[task]

    dataset_name = river.capitalize()

    parameters = config.get(
        "parameters",
        [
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
    )

    ranking = (
        config
        .get("datasets", {})
        .get(dataset_name, {})
        .get("ranking", [])
    )

    selection_method = task_config.get(
        "selection_method",
        "ranked_top_k"
    )

    if selection_method == "all":

        selected_parameters = list(
            parameters
        )

    elif selection_method == "ranked_top_k":

        k = int(
            task_config.get(
                "k",
                len(parameters)
            )
        )

        selected_parameters = ranking[:k]

    else:

        return JSONResponse(
            {
                "status": "error",
                "message": (
                    f"Unsupported selection method: "
                    f"{selection_method}"
                )
            },
            status_code=500
        )

    total_parameters = len(
        parameters
    )

    selected_count = len(
        selected_parameters
    )

    parameter_reduction = (
        (
            total_parameters -
            selected_count
        )
        / total_parameters
        * 100
    )

    state = None

    for filename in (
        f"{river}_live_twin_state.json",
        f"{river}_twin_state.json"
    ):

        path = DIGITAL_TWIN_DIR / filename

        if not path.exists():
            continue

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                candidate = json.load(file)

            if isinstance(candidate, dict):

                state = candidate
                break

        except Exception:
            continue

    if state is None:

        return JSONResponse(
            {
                "status": "error",
                "message": (
                    f"No Digital Twin state available "
                    f"for {dataset_name}"
                )
            },
            status_code=404
        )

    if isinstance(
        state.get("current"),
        dict
    ):

        source_values = state["current"]

    elif isinstance(
        state.get("current_state"),
        dict
    ):

        source_values = state["current_state"]

    elif isinstance(
        state.get("state"),
        dict
    ):

        source_values = state["state"]

    else:

        source_values = state

    semantic_data = {}

    for parameter in selected_parameters:

        value = source_values.get(
            parameter
        )

        if value is None:
            continue

        try:

            semantic_data[
                parameter
            ] = float(value)

        except (
            TypeError,
            ValueError
        ):

            continue

    import struct

    parameter_ids = {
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

    full_payload = bytearray()

    full_payload.append(
        len(parameters)
    )

    for parameter in parameters:

        full_payload.append(
            parameter_ids[parameter]
        )

    for parameter in parameters:

        try:

            value = float(
                source_values.get(
                    parameter,
                    0.0
                )
            )

        except (
            TypeError,
            ValueError
        ):

            value = 0.0

        full_payload.extend(
            struct.pack(
                "<f",
                value
            )
        )

    semantic_payload = bytearray()

    semantic_payload.append(
        len(selected_parameters)
    )

    for parameter in selected_parameters:

        semantic_payload.append(
            parameter_ids[parameter]
        )

    for parameter in selected_parameters:

        value = semantic_data.get(
            parameter,
            0.0
        )

        semantic_payload.extend(
            struct.pack(
                "<f",
                value
            )
        )

    full_bytes = len(
        full_payload
    )

    semantic_bytes = len(
        semantic_payload
    )

    bytes_saved = (
        full_bytes -
        semantic_bytes
    )

    byte_reduction = (
        bytes_saved /
        full_bytes *
        100
    ) if full_bytes else 0

    reconstructed = {}

    offset = 1 + selected_count

    for parameter in selected_parameters:

        if offset + 4 > len(
            semantic_payload
        ):
            break

        decoded_value = struct.unpack(
            "<f",
            semantic_payload[
                offset:
                offset + 4
            ]
        )[0]

        original_value = semantic_data.get(
            parameter,
            0.0
        )

        error = abs(
            original_value -
            decoded_value
        )

        reconstructed[
            parameter
        ] = {
            "original": original_value,
            "decoded": decoded_value,
            "absolute_error": error,
            "match": error < 1e-4
        }

        offset += 4

    return {

        "status": "success",

        "dataset": dataset_name,

        "task": task,

        "description": task_config.get(
            "description",
            ""
        ),

        "selection_method": selection_method,

        "total_parameters": total_parameters,

        "selected_count": selected_count,

        "selected_parameters":
            selected_parameters,

        "feature_reduction_percent":
            parameter_reduction,

        "semantic_data":
            semantic_data,

        "comparison": {

            "full_parameter_count":
                total_parameters,

            "semantic_parameter_count":
                selected_count,

            "full_payload_bytes":
                full_bytes,

            "semantic_payload_bytes":
                semantic_bytes,

            "bytes_saved":
                bytes_saved,

            "byte_reduction_percent":
                byte_reduction,

            "full_payload_hex":
                full_payload.hex(),

            "semantic_payload_hex":
                semantic_payload.hex(),

            "reconstruction":
                reconstructed
        }
    }


# ============================================================
# LIVE MQTT SEMANTIC ANALYSIS
# ============================================================

@app.get("/api/semantic-stream/{river}")
async def get_semantic_stream(
    river: str,
    task: str = "DO_FORECASTING"
):

    river = river.lower()

    if river not in ("han", "jin"):

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    config_path = (
        DIGITAL_TWIN_DIR /
        "semantic_config.json"
    )

    if not config_path.exists():

        return JSONResponse(
            {
                "status": "error",
                "message": "semantic_config.json not found"
            },
            status_code=404
        )

    try:

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            config = json.load(file)

    except Exception as exc:

        return JSONResponse(
            {
                "status": "error",
                "message": str(exc)
            },
            status_code=500
        )

    tasks = config.get(
        "tasks",
        {}
    )

    if task not in tasks:

        return JSONResponse(
            {
                "status": "error",
                "message": f"Unknown task: {task}"
            },
            status_code=400
        )

    task_config = tasks[task]

    dataset_name = river.capitalize()

    parameters = config.get(
        "parameters",
        [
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
    )

    ranking = (
        config
        .get("datasets", {})
        .get(dataset_name, {})
        .get("ranking", [])
    )

    selection_method = task_config.get(
        "selection_method",
        "ranked_top_k"
    )

    if selection_method == "all":

        selected_parameters = list(
            parameters
        )

    elif selection_method == "ranked_top_k":

        k = int(
            task_config.get(
                "k",
                len(parameters)
            )
        )

        selected_parameters = ranking[:k]

    else:

        return JSONResponse(
            {
                "status": "error",
                "message": (
                    f"Unsupported selection method: "
                    f"{selection_method}"
                )
            },
            status_code=500
        )

    total_parameters = len(
        parameters
    )

    selected_count = len(
        selected_parameters
    )

    parameter_reduction = (
        (
            total_parameters -
            selected_count
        )
        / total_parameters
        * 100
    )

    rows = read_mqtt_stream(
        river
    )

    if not rows:

        mqtt_log_path = (
            DIGITAL_TWIN_DIR
            / "mqtt_logs"
            / f"{river}_mqtt_stream.csv"
        )

        return {
            "status": "no_data",

            "dataset": dataset_name,

            "task": task,

            "message": (
                "No valid MQTT observations are available "
                f"in {mqtt_log_path.name}."
            ),

            "mqtt_log_exists":
                mqtt_log_path.exists(),

            "mqtt_log_path":
                str(mqtt_log_path),

            "observation_count": 0,

            "selected_parameters":
                selected_parameters
        }

    import struct

    parameter_ids = {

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

    total_full_bytes = 0
    total_semantic_bytes = 0

    observations = []

    for row_index, row in enumerate(rows):

        semantic_data = {}

        valid = True

        for parameter in selected_parameters:

            raw_value = row.get(
                parameter
            )

            try:

                value = float(
                    raw_value
                )

            except (
                TypeError,
                ValueError
            ):

                valid = False
                break

            semantic_data[
                parameter
            ] = value

        if not valid:
            continue

        full_payload = bytearray()

        full_payload.append(
            len(parameters)
        )

        for parameter in parameters:

            full_payload.append(
                parameter_ids[parameter]
            )

        for parameter in parameters:

            try:

                value = float(
                    row.get(
                        parameter,
                        0
                    )
                )

            except (
                TypeError,
                ValueError
            ):

                value = 0.0

            full_payload.extend(
                struct.pack(
                    "<f",
                    value
                )
            )

        semantic_payload = bytearray()

        semantic_payload.append(
            len(selected_parameters)
        )

        for parameter in selected_parameters:

            semantic_payload.append(
                parameter_ids[parameter]
            )

        for parameter in selected_parameters:

            semantic_payload.extend(
                struct.pack(
                    "<f",
                    semantic_data[parameter]
                )
            )

        full_size = len(
            full_payload
        )

        semantic_size = len(
            semantic_payload
        )

        total_full_bytes += full_size
        total_semantic_bytes += semantic_size

        observations.append({

            "row": row_index,

            "sequence":
                row.get("sequence"),

            "timestamp":
                row.get("timestamp"),

            "values":
                semantic_data,

            "full_payload_bytes":
                full_size,

            "semantic_payload_bytes":
                semantic_size,

            "full_payload_hex":
                full_payload.hex(),

            "semantic_payload_hex":
                semantic_payload.hex()
        })

    observation_count = len(
        observations
    )

    bytes_saved = (
        total_full_bytes -
        total_semantic_bytes
    )

    byte_reduction = (

        bytes_saved /
        total_full_bytes *
        100

    ) if total_full_bytes else 0

    sequences = [

        item["sequence"]

        for item in observations

        if item["sequence"] is not None
    ]

    first_sequence = (

        sequences[0]

        if sequences

        else None
    )

    last_sequence = (

        sequences[-1]

        if sequences

        else None
    )

    return {

        "status": "success",

        "dataset":
            dataset_name,

        "task":
            task,

        "description":
            task_config.get(
                "description",
                ""
            ),

        "selection_method":
            selection_method,

        "total_parameters":
            total_parameters,

        "selected_count":
            selected_count,

        "selected_parameters":
            selected_parameters,

        "parameter_reduction_percent":
            parameter_reduction,

        "observation_count":
            observation_count,

        "first_sequence":
            first_sequence,

        "last_sequence":
            last_sequence,

        "total_full_payload_bytes":
            total_full_bytes,

        "total_semantic_payload_bytes":
            total_semantic_bytes,

        "total_bytes_saved":
            bytes_saved,

        "byte_reduction_percent":
            byte_reduction,

        # Frontend-compatible aliases.
        "total_full_bytes":
            total_full_bytes,

        "total_semantic_bytes":
            total_semantic_bytes,

        "bytes_saved":
            bytes_saved,

        "byte_reduction":
            byte_reduction,

        "parameter_reduction":
            parameter_reduction,

        "average_full_payload_bytes":
            (
                total_full_bytes /
                observation_count
            )
            if observation_count
            else 0,

        "average_semantic_payload_bytes":
            (
                total_semantic_bytes /
                observation_count
            )
            if observation_count
            else 0,

        "observations":
            observations
    }


# ============================================================
# MQTT STREAM DIAGNOSTICS
# ============================================================

@app.get("/api/mqtt/stream/{river}")
async def mqtt_stream_status(river: str):

    river = river.lower()

    if river not in ("han", "jin"):

        return JSONResponse(
            {
                "status": "error",
                "message": "Unknown river"
            },
            status_code=400
        )

    log_path = (
        DIGITAL_TWIN_DIR
        / "mqtt_logs"
        / f"{river}_mqtt_stream.csv"
    )

    rows = read_mqtt_stream(river)

    sequences = [
        int(row["sequence"])
        for row in rows
        if row.get("sequence") is not None
    ]

    return {
        "status": "ok",
        "river": river,
        "log_exists": log_path.exists(),
        "log_path": str(log_path),
        "observation_count": len(rows),
        "first_sequence": (
            min(sequences)
            if sequences
            else None
        ),
        "last_sequence": (
            max(sequences)
            if sequences
            else None
        )
    }


# ============================================================
# THRESHOLDS
# ============================================================

@app.get("/api/thresholds")
async def get_thresholds():

    return read_json(
        "anomaly_thresholds.json"
    )


# ============================================================
# RUN PROGRAMS
# ============================================================

@app.post("/api/run/twin")
async def run_twin():

    return start_python_process(
        script_processes,
        "twin",
        "digital_twin_core.py",
        "twin.log"
    )


@app.post("/api/run/anomaly")
async def run_anomaly():

    return start_python_process(
        script_processes,
        "anomaly",
        "anomaly_engine.py",
        "anomaly.log"
    )


@app.post("/api/run/security")
async def run_security():

    return start_python_process(
        script_processes,
        "security",
        "hybrid_security_engine.py",
        "security.log"
    )


@app.post("/api/run/semantic")
async def run_semantic():

    return start_python_process(
        script_processes,
        "semantic",
        "semantic_engine.py",
        "semantic.log"
    )


# ============================================================
# PROCESS STATUS
# ============================================================

@app.get("/api/processes")
async def process_status():

    return {

        "twin": process_info(
            script_processes["twin"]
        ),

        "anomaly": process_info(
            script_processes["anomaly"]
        ),

        "security": process_info(
            script_processes["security"]
        ),

        "semantic": process_info(
            script_processes["semantic"]
        ),

        "mqtt_publisher": process_info(
            mqtt_processes["publisher"]
        ),

        "mqtt_twin_bridge": process_info(
            mqtt_processes["bridge"]
        )
    }


# ============================================================
# MQTT START
# ============================================================

@app.post("/api/mqtt/start")
async def start_mqtt():

    mqtt_log_dir = (
        DIGITAL_TWIN_DIR /
        "mqtt_logs"
    )

    mqtt_log_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Fresh MQTT semantic-analysis session.
    # This ensures the semantic page only sees data
    # received after the current Start MQTT action.

    for river in ("han", "jin"):

        log_file = (
            mqtt_log_dir /
            f"{river}_mqtt_stream.csv"
        )

        if log_file.exists():

            try:
                log_file.unlink()

            except Exception:
                pass

    bridge = start_python_process(
        mqtt_processes,
        "bridge",
        "mqtt_twin_bridge.py",
        "bridge.log"
    )

    if not bridge["success"]:

        return {

            "success": False,

            "message":
                "Could not start MQTT Twin Bridge.",

            "details": {
                "bridge": bridge
            }
        }

    time.sleep(1)

    publisher = start_python_process(
        mqtt_processes,
        "publisher",
        "mqtt_publisher.py",
        "publisher.log"
    )

    if not publisher["success"]:

        return {

            "success": False,

            "message":
                (
                    "Bridge started but MQTT publisher "
                    "could not be started."
                ),

            "details": {

                "bridge":
                    bridge,

                "publisher":
                    publisher
            }
        }

    return {

        "success": True,

        "message":
            (
                "MQTT publisher and Digital Twin "
                "bridge are running."
            ),

        "details": {

            "bridge":
                bridge,

            "publisher":
                publisher
        }
    }


# ============================================================
# MQTT STOP
# ============================================================

@app.post("/api/mqtt/stop")
async def stop_mqtt():

    stopped = []

    if stop_process(
        mqtt_processes["publisher"]
    ):

        stopped.append(
            "publisher"
        )

    mqtt_processes["publisher"] = None

    if stop_process(
        mqtt_processes["bridge"]
    ):

        stopped.append(
            "bridge"
        )

    mqtt_processes["bridge"] = None

    return {

        "success": True,

        "message":
            (
                "MQTT publisher and Digital Twin "
                "bridge stopped."
            ),

        "stopped":
            stopped
    }


# ============================================================
# MQTT STATUS
# ============================================================

@app.get("/api/mqtt/status")
async def mqtt_status():

    publisher = process_running(
        mqtt_processes["publisher"]
    )

    bridge = process_running(
        mqtt_processes["bridge"]
    )

    return {

        "publisher_running":
            publisher,

        "bridge_running":
            bridge,

        "mqtt_running":
            publisher or bridge
    }


# ============================================================
# SHUTDOWN
# ============================================================

@app.on_event("shutdown")
def shutdown_event():

    stop_process(
        mqtt_processes["publisher"]
    )

    stop_process(
        mqtt_processes["bridge"]
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "dashboard:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )