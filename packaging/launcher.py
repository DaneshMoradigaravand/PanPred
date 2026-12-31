"""Entry point for the frozen PanPred application.

PyInstaller needs a real script to start from, and a frozen process on macOS
must call ``multiprocessing.freeze_support`` before anything else or each worker
scikit-learn starts will relaunch the whole app.
"""

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from panpred.gui import app_main

    return app_main()


if __name__ == "__main__":
    sys.exit(main())
