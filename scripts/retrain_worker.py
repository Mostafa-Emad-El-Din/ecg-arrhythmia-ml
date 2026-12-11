"""Run one cancellable adaptation job in a dedicated process."""

import logging
import sys
from pathlib import Path
from threading import Timer

from src.ecgml.inference import ECGInputError
from src.ecgml.retrain import adapt, load_subset, worker_exit
from src.ecgml.utils import read_json, write_json


def main(directory: Path) -> None:
    spec = read_json(directory / "request.json")
    source = directory / "input.npz"
    try:
        x, y = load_subset(source)
    finally:
        source.unlink(missing_ok=True)
    path = directory / "status.json"
    watchdog = Timer(spec["timeout"], worker_exit, args=(path,))
    watchdog.daemon = True
    watchdog.start()
    curve = []

    def update(epoch, train_loss, val_loss, score):
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": score})
        write_json(path, {"state": "running", "curve": curve})

    try:
        staged = directory / directory.name
        result = adapt(x, y, spec["parent"], staged, spec["options"],
                       checkpoint=update)
        staged.rename(directory.parent.parent / directory.name)
        write_json(path, {"state": "done", "curve": curve, "result": result})
    except ECGInputError as error:
        write_json(path, {"state": "error", "curve": curve, "message": str(error)})
    except (ValueError, OSError, RuntimeError, KeyError):
        logging.exception("Adaptation failed")
        write_json(path, {"state": "error", "curve": curve,
                          "message": "Training could not complete. Try more distinct labeled beats or a smaller upload."})
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
