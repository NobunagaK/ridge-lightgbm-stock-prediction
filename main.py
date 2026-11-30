"""Run the stock ranking project from a source checkout."""

import sys

from stockrank.cli import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["demo"]))
