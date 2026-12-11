"""Compute frozen test benchmarks and plots."""

import argparse
import logging

from src.ecgml.config import DEFAULT, load_config
from src.ecgml.constants import MODEL_IDS
from src.ecgml.evaluate import evaluate_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--models", default="all")
    args = parser.parse_args()
    names = MODEL_IDS if args.models == "all" else tuple(args.models.split(","))
    if not set(names) <= set(MODEL_IDS):
        parser.error(f"Valid models: {', '.join(MODEL_IDS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evaluate_all(load_config(args.config), names)
