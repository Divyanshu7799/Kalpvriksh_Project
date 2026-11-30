"""Run the fleet monitor: many machines, each judged on its own, shown on one overview page.

Question answered: "What would a manager see if the model watched several machines at once?"

Until real sensors are connected every stream is a REPLAY of recorded CWRU signals, labelled as such on the page.
The machines are listed in a JSON file (see configs/demo_fleet.json): each has its own configuration file, healthy
recordings and recordings to replay. A machine whose bearing differs from the trained one is listed as 'Not supported'.
Run from the project root, after train_final_model.py:
    python experiments/cwru/run_fleet_monitor.py --fleet configs/demo_fleet.json --speed 5
then open http://127.0.0.1:8000 . Press Ctrl+C to stop.
Edit the recording names in the fleet file to names that exist in your processed folder.
"""

import argparse
import logging
import sys
import threading
from pathlib import Path

from machineguard.config import CWRU_LABELS_FILE, CWRU_PROCESSED_MANIFEST_FILE, FINAL_MODEL_FILE, PROJECT_ROOT
from machineguard.data.recording_table import load_processed_signal, load_recording_table
from machineguard.live.fleet import Fleet, load_fleet_file
from machineguard.live.machine_config import check_config, has_errors, load_machine_config
from machineguard.live.monitor import StreamMonitor, build_baseline
from machineguard.live.replay import replay_blocks, run_stream
from machineguard.live.server import make_fleet_server
from machineguard.models.final_model import load_model_bundle

logger = logging.getLogger(__name__)
FLEET_PAGE = PROJECT_ROOT / "viewer" / "fleet.html"
MACHINE_PAGE = PROJECT_ROOT / "viewer" / "live.html"
ASSETS_DIR = PROJECT_ROOT / "viewer" / "assets"
BLOCK_SECONDS = 0.25


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        run(arguments)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Fleet monitor stopped: %s", error)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Stopped.")


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fleet", type=Path, required=True, help="list of machines (JSON)")
    parser.add_argument("--speed", type=float, default=5.0, help="replay speed: 1 = real time (default 5)")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


# --- Start-up, step by step ----------------------------------------------------------------------
def run(arguments):
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    table = load_recording_table(CWRU_PROCESSED_MANIFEST_FILE, CWRU_LABELS_FILE)
    fleet, streams = Fleet(), []
    for spec in load_fleet_file(arguments.fleet):
        stream = add_machine(fleet, bundle, table, spec)
        if stream:
            streams.append(stream)

    stop = threading.Event()
    block_samples = int(BLOCK_SECONDS * bundle["sample_rate_hz"])
    for monitor, recordings in streams:
        threading.Thread(
            target=run_stream,
            args=(monitor, replay_blocks(recordings, block_samples), bundle["sample_rate_hz"], block_samples),
            kwargs={"speed": arguments.speed, "should_stop": stop.is_set, "sleep": stop.wait},
            daemon=True,
        ).start()

    server = make_fleet_server(fleet, FLEET_PAGE, MACHINE_PAGE, port=arguments.port, assets_dir=ASSETS_DIR)
    logger.info("Open http://127.0.0.1:%d  (Ctrl+C to stop)", server.server_address[1])
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()


def add_machine(fleet, bundle, table, spec):
    """Register one machine. Returns (monitor, recordings to replay), or None if the model cannot judge it."""
    config_path = Path(spec["config"])
    config = load_machine_config(config_path if config_path.is_absolute() else PROJECT_ROOT / config_path)
    issues = check_config(config, bundle)
    if has_errors(issues):
        logger.warning("%s is not supported by this model: %s", spec["id"], issues[0].message)
        fleet.add_unsupported(spec["id"], spec["name"], issues)
        return None

    healthy = [load_recording(table, name) for name in spec["healthy"]]
    recordings = [load_recording(table, name) for name in spec["replay"]]
    baseline = build_baseline(bundle, healthy)
    monitor = StreamMonitor(bundle, baseline, spec["name"], config_issues=issues, mode="replay")
    fleet.add_machine(spec["id"], spec["name"], monitor)
    logger.info("%s: baseline of %d windows, %d recordings to replay", spec["id"], baseline["windows"], len(recordings))
    return monitor, recordings


def load_recording(table, name):
    matches = table[table["output_file"].map(lambda value: Path(str(value)).stem == name)]
    if matches.empty:
        names = sorted(Path(str(value)).stem for value in table["output_file"])
        raise ValueError(f"No processed recording named {name!r}. Some that exist: {', '.join(names[:10])} ...")
    row = matches.iloc[0]
    return {"name": name, "signal": load_processed_signal(row["output_file"]), "rpm": float(row["rpm"])}


if __name__ == "__main__":
    main()
