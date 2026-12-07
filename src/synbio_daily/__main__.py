"""Allow running via `python -m synbio_daily`."""

import sys
from .main import main

if __name__ == "__main__":
    sys.exit(main())
