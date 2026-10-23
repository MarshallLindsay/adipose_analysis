"""Start the chunk browser. Used as the Windows executable entry point."""

import sys
from pathlib import Path

from gui.window import main


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        results = Path(sys.executable).parent / "results"
        raise SystemExit(main(results_dir=str(results)))
    raise SystemExit(main())
