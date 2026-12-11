"""Build app-ready subsets from the official CSVs."""

from src.ecgml.data import build_shipped

if __name__ == "__main__":
    print(build_shipped())
