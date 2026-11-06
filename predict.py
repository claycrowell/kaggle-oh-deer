"""Clone-and-run entry point: ``uv run predict.py <images> --csv rows.csv -o predictions.csv``.

uv builds the locked environment on first run; no install step. Same as ``oh-deer predict``.
"""

import sys

from oh_deer.cli import main

if __name__ == "__main__":
    sys.exit(main(["predict", *sys.argv[1:]]))
