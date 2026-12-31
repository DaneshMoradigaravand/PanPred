"""Starting the graphical interface.

The interface itself is the local web application in :mod:`panpred.server`. This
module is what turns it into something that feels like an application: it picks a
free port, starts the server in a background thread, and shows it either in a
native window (when ``pywebview`` is installed, which it is inside the macOS app
bundle) or in the user's browser.
"""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from panpred import __version__

LOG = logging.getLogger("panpred.gui")
WINDOW_TITLE = f"PanPred {__version__}"


def find_free_port(host: str, preferred: int) -> int:
    """Return ``preferred`` if it is free, otherwise any free port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("No free port could be found for the PanPred interface.")


def wait_until_ready(host: str, port: int, timeout: float = 30.0) -> bool:
    """Block until the server accepts connections, or give up."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.15)
    return False


def launch(
    *,
    host: str = "127.0.0.1",
    port: int = 8711,
    open_browser: bool = True,
    model_dir: str | os.PathLike[str] | None = None,
    panel: str | os.PathLike[str] | None = None,
    native: bool = True,
) -> int:
    """Start the interface and block until the window or server is closed."""
    try:
        import uvicorn
    except ImportError:  # pragma: no cover - depends on the install
        print(
            "The graphical interface needs the 'gui' extra. Install it with:\n"
            "  pip install 'panpred[gui]'",
            file=sys.stderr,
        )
        return 2

    from panpred.server.app import create_app

    port = find_free_port(host, port)
    url = f"http://{host}:{port}/"
    app = create_app(model_dir=model_dir, panel=panel)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="panpred-server", daemon=True)
    thread.start()

    if not wait_until_ready(host, port):
        print("The PanPred service did not start.", file=sys.stderr)
        return 1

    print(f"PanPred {__version__} is running at {url}")
    print("Press Ctrl+C to stop.")

    window_shown = False
    if native:
        window_shown = _show_native_window(url)
    if not window_shown and open_browser:
        webbrowser.open(url)

    if window_shown:
        # pywebview's event loop has returned, which means the user closed the
        # window; shutting the server down is what makes the app quit.
        server.should_exit = True
        thread.join(timeout=5)
        return 0

    try:
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nStopping PanPred.")
        server.should_exit = True
        thread.join(timeout=5)
    return 0


def _show_native_window(url: str) -> bool:
    """Show the interface in a native window, if pywebview is available."""
    try:  # pragma: no cover - depends on the install
        import webview
    except ImportError:
        return False
    try:  # pragma: no cover - needs a display
        webview.create_window(WINDOW_TITLE, url, width=1100, height=840, min_size=(760, 600))
        webview.start()
        return True
    except Exception as exc:
        LOG.warning("Falling back to the browser: %s", exc)
        return False


def app_main() -> int:  # pragma: no cover - entry point for the bundled app
    """Entry point used by the macOS/Windows application bundle.

    The bundle ships its models beside the executable, so the model directory is
    resolved relative to the bundle unless the user has overridden it.
    """
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        bundled_models = base / "models"
        if bundled_models.is_dir() and not os.environ.get("PANPRED_MODEL_DIR"):
            os.environ["PANPRED_MODEL_DIR"] = str(bundled_models)
        bundled_panel = base / "pan_genome_reference.fa"
        if bundled_panel.is_file() and not os.environ.get("PANPRED_PANEL"):
            os.environ["PANPRED_PANEL"] = str(bundled_panel)
    return launch()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(app_main())
