"""Allow ``python -m chemlogic.experiments`` to run the CLI."""

import sys

from chemlogic.experiments.cli import main

if __name__ == "__main__":
    sys.exit(main())
