"""Starting the graphical interface.

The interface itself is the local web application in :mod:`panpred.server`. This
module is what turns it into something that feels like an application: it picks a
free port, starts the server in a background thread, and shows it either in a
native window (when ``pywebview`` is installed, which it is inside the macOS app
bundle) or in the user's browser.

A windowed application bundle has nowhere to print to, so anything that goes
wrong before the window appears would otherwise be invisible: the user sees an
icon bounce once and nothing else. Everything here is therefore also written to
a log file (:func:`log_file`), the server thread's exception is captured rather
than swallowed, and a failure to start raises a dialog that names the log.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

from panpred import __version__

LOG = logging.getLogger("panpred.gui")
WINDOW_TITLE = f"PanPred {__version__}"


def log_file() -> Path:
    """Where the application writes its own log.

    ``PANPRED_LOG_FILE`` overrides it. Otherwise this is the conventional place
    for the platform, so that someone can be pointed at it over email.
    """
    override = os.environ.get("PANPRED_LOG_FILE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "PanPred" / "panpred.log"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "PanPred" / "panpred.log"
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "panpred" / "panpred.log"


def start_logging() -> Path | None:
    """Send this module's log to :func:`log_file`. Returns the path, or None."""
    target = log_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(target, encoding="utf-8")
    except OSError as exc:  # pragma: no cover - unwritable home directory
        LOG.warning("Could not open the log file %s: %s", target, exc)
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger("panpred")
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return target


def report_failure(message: str, log_path: Path | None) -> None:
    """Tell the user that the application could not start.

    In a terminal that is a line on stderr. In a windowed bundle there is no
    terminal, so on macOS this puts the same words in a dialog; otherwise the
    log file is all there is, which is why its path is part of the message.
    """
    full = message
    if log_path is not None:
        full = f"{message}\n\nThe log is at {log_path}"
    LOG.error(message)
    print(full, file=sys.stderr)
    if not getattr(sys, "frozen", False) or sys.platform != "darwin":
        return
    try:  # pragma: no cover - needs a macOS window server
        import subprocess

        script = (
            f'display dialog {json.dumps(full)} with title "PanPred" '
            "buttons {\"OK\"} default button 1 with icon stop"
        )
        subprocess.run(["/usr/bin/osascript", "-e", script], timeout=120, check=False)
    except Exception as exc:  # pragma: no cover - dialog is a courtesy
        LOG.warning("Could not show the failure dialog: %s", exc)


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


def wait_until_ready(
    host: str,
    port: int,
    timeout: float = 30.0,
    alive: Callable[[], bool] | None = None,
) -> bool:
    """Block until the server accepts connections, or give up.

    ``alive`` is checked between attempts: when the server thread has already
    died there is nothing to wait for, so waiting out the timeout only delays
    the error the user needs to see.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        if alive is not None and not alive():
            return False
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
    headless: bool | None = None,
) -> int:
    """Start the interface and block until the window or server is closed.

    ``headless`` keeps the server running without opening a window or a
    browser; it defaults to the ``PANPRED_HEADLESS`` environment variable.
    """
    log_path = start_logging()
    if headless is None:
        headless = os.environ.get("PANPRED_HEADLESS", "").strip() not in ("", "0", "false")
    try:
        import uvicorn
    except ImportError:  # pragma: no cover - depends on the install
        report_failure(
            "The graphical interface needs the 'gui' extra. Install it with:\n"
            "  pip install 'panpred[gui]'",
            log_path,
        )
        return 2

    from panpred.server.app import create_app

    port = find_free_port(host, port)
    url = f"http://{host}:{port}/"
    app = create_app(model_dir=model_dir, panel=panel)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)

    failure: list[BaseException] = []

    def serve() -> None:
        try:
            server.run()
        except BaseException as exc:  # noqa: BLE001 - re-reported on the main thread
            failure.append(exc)
            LOG.exception("The PanPred server stopped")

    thread = threading.Thread(target=serve, name="panpred-server", daemon=True)
    thread.start()
    LOG.info("Starting the PanPred server on %s", url)

    if not wait_until_ready(host, port, alive=thread.is_alive):
        reason = f"{type(failure[0]).__name__}: {failure[0]}" if failure else "it did not respond"
        report_failure(
            f"PanPred could not start its own service on {url} ({reason}).",
            log_path,
        )
        return 1

    LOG.info("The PanPred server is answering on %s", url)
    print(f"PanPred {__version__} is running at {url}")
    print("Press Ctrl+C to stop.")

    if headless:
        # Used by the installer test, which has no window server and needs the
        # process to stay up while it checks that the interface really answers.
        try:
            while thread.is_alive():
                thread.join(timeout=0.5)
        except KeyboardInterrupt:
            server.should_exit = True
            thread.join(timeout=5)
        return 0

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
        bundled_examples = base / "examples"
        if bundled_examples.is_dir() and not os.environ.get("PANPRED_EXAMPLE_DIR"):
            os.environ["PANPRED_EXAMPLE_DIR"] = str(bundled_examples)
        bundled_panel = base / "pan_genome_reference.fa"
        if bundled_panel.is_file() and not os.environ.get("PANPRED_PANEL"):
            os.environ["PANPRED_PANEL"] = str(bundled_panel)
    port = 8711
    requested = os.environ.get("PANPRED_PORT", "").strip()
    if requested.isdigit():
        port = int(requested)
    return launch(port=port)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(app_main())
