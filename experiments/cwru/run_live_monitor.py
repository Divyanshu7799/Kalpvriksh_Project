"""Run the live monitor: judge a stream window by window and show it on a local web page.

Question answered: "What would a worker see if the model watched a machine continuously?"

Until a real sensor is connected the stream is a REPLAY of recorded CWRU signals, labelled as such on the page.
Run from the project root, after train_final_model.py:
    python experiments/cwru/run_live_monitor.py --config configs/cwru_drive_end.json \
        --healthy norml_99_DE --recording norml_99_DE --recording IR_171_DE --recording OR_237_DE --speed 5
then open http://127.0.0.1:8000 in a browser. Press Ctrl+C to stop.

The monitor refuses to start if the machine's configuration does not match what the model was trained on.
"""

import argparse
import logging
import sys
import threading
from pathlib import Path

from machineguard.config import CWRU_LABELS_FILE, CWRU_PROCESSED_MANIFEST_FILE, FINAL_MODEL_FILE, PROJECT_ROOT
from machineguard.data.recording_table import load_processed_signal, load_recording_table
from machineguard.live.machine_config import check_config, has_errors, load_machine_config
from machineguard.live.monitor import StreamMonitor, build_baseline
from machineguard.live.replay import replay_blocks, run_stream
from machineguard.live.server import make_server
from machineguard.models.final_model import load_model_bundle

logger = logging.getLogger(__name__)
PAGE_FILE = PROJECT_ROOT / "viewer" / "live.html"
ASSETS_DIR = PROJECT_ROOT / "viewer" / "assets"
BLOCK_SECONDS = 0.25  # how much signal arrives at a time, like a data logger sending small packets


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        run(arguments)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Monitor stopped: %s", error)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Stopped.")


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="machine configuration (JSON)")
    parser.add_argument(
        "--healthy", action="append", required=True, help="healthy recording of this machine (repeatable)"
    )
    parser.add_argument(
        "--recording", action="append", required=True, help="recording to replay, in order (repeatable)"
    )
    parser.add_argument("--speed", type=float, default=5.0, help="replay speed: 1 = real time (default 5)")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


# --- Start-up, step by step ----------------------------------------------------------------------
def run(arguments):
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    config = load_machine_config(arguments.config)
    issues = check_config(config, bundle)
    for issue in issues:
        logger.log(logging.ERROR if issue.level == "error" else logging.WARNING, "%s: %s", issue.level, issue.message)
    if has_errors(issues):
        raise ValueError(
            "This machine does not match the model. Fix the configuration or retrain; nothing was started."
        )

    table = load_recording_table(CWRU_PROCESSED_MANIFEST_FILE, CWRU_LABELS_FILE)
    healthy = [load_recording(table, name) for name in arguments.healthy]
    recordings = [load_recording(table, name) for name in arguments.recording]
    baseline = build_baseline(bundle, healthy)
    logger.info("Healthy baseline: %d windows at about %.0f rpm", baseline["windows"], baseline["rpm"])

    monitor = StreamMonitor(bundle, baseline, config.name, config_issues=issues, mode="replay")
    block_samples = int(BLOCK_SECONDS * bundle["sample_rate_hz"])
    blocks = replay_blocks(recordings, block_samples)
    stop = threading.Event()
    stream = threading.Thread(
        target=run_stream,
        args=(monitor, blocks, bundle["sample_rate_hz"], block_samples),
        kwargs={"speed": arguments.speed, "should_stop": stop.is_set, "sleep": stop.wait},
        daemon=True,
    )

    server = make_server(monitor, PAGE_FILE, port=arguments.port, assets_dir=ASSETS_DIR)
    logger.info("Open http://127.0.0.1:%d  (Ctrl+C to stop)", server.server_address[1])
    stream.start()
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()


def load_recording(table, name):
    matches = table[table["output_file"].map(lambda value: Path(str(value)).stem == name)]
    if matches.empty:
        raise ValueError(
            f"No processed recording named {name!r}. Names look like OR_237_DE (see the processed folder)."
        )
    row = matches.iloc[0]
    return {"name": name, "signal": load_processed_signal(row["output_file"]), "rpm": float(row["rpm"])}


if __name__ == "__main__":
    main()
