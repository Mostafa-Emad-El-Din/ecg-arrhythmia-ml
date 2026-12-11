"""Retrieve the public Kaggle ECG files without storing credentials."""

import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from src.ecgml.config import RAW
from src.ecgml.data import TEST_FILE, TRAIN_FILE

DATASET = "https://www.kaggle.com/datasets/shayanfazeli/heartbeat"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/shayanfazeli/heartbeat"


def main() -> None:
    names = (TRAIN_FILE, TEST_FILE)
    if all((RAW / name).is_file() for name in names):
        print(f"Both input files are already in {RAW}.")
        return
    try:
        with TemporaryDirectory() as temporary:
            archive, _ = urlretrieve(DOWNLOAD, f"{temporary}/heartbeat.zip")
            with ZipFile(archive) as zipped:
                RAW.mkdir(parents=True, exist_ok=True)
                for name in names:
                    with zipped.open(name) as source, (RAW / name).open("wb") as destination:
                        shutil.copyfileobj(source, destination)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Download failed ({error}). Visit {DATASET}, click Download, unzip, and place "
                         f"{TRAIN_FILE} and {TEST_FILE} in {RAW}.") from error


if __name__ == "__main__":
    main()
