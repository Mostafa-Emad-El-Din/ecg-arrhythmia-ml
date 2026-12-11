"""Train one, several, or all classifiers from the training CSV."""

import argparse
import logging

from src.ecgml.config import DEFAULT, load_config
from src.ecgml.constants import MODEL_IDS
from src.ecgml.train import train_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all", help="all or comma-separated bundle IDs")
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    settings = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive.")
        settings["deep"]["epochs"] = args.epochs
    names = MODEL_IDS if args.models == "all" else tuple(args.models.split(","))
    if not set(names) <= set(MODEL_IDS):
        parser.error(f"Valid models: {', '.join(MODEL_IDS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train_all(names, settings)
