from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser

import uvicorn


HOST = "127.0.0.1"
PORT = 8000


def _wait_for_gateway(timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((HOST, PORT), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def main() -> int:
    app_directory = (
        os.path.dirname(os.path.abspath(sys.executable))
        if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__))
    )
    os.environ.setdefault("FIREWALL_ENV_FILE", os.path.join(app_directory, ".env"))
    config = uvicorn.Config(
        "core.proxy:app",
        host=HOST,
        port=PORT,
        log_level="info",
        access_log=False,
        reload=False,
    )
    server = uvicorn.Server(config)
    worker = threading.Thread(target=server.run, name="firewall-api", daemon=True)
    worker.start()
    if not _wait_for_gateway():
        server.should_exit = True
        worker.join(timeout=5)
        print("The local gateway did not become ready.", file=sys.stderr)
        return 1
    url = f"http://{HOST}:{PORT}/dashboard"
    print(f"AI Security Firewall is available at {url}")
    webbrowser.open(url, new=2)
    try:
        worker.join()
    except KeyboardInterrupt:
        server.should_exit = True
        worker.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
