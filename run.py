"""
One-click launcher for HEIST RL — Escape del Museo Láser.
Starts the Python PyTorch DQN + Starlette WebSocket server and opens the browser.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def open_browser_later(url: str, delay: float = 1.2) -> None:
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="HEIST RL — Escape del Museo Láser")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 62)
    print("  HEIST RL — Escape del Museo Láser (PyTorch Double Dueling DQN)")
    print(f"  Servidor activo en: {url}")
    print("  Presiona Ctrl+C para detener.")
    print("=" * 62)

    if not args.no_browser:
        threading.Thread(target=open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run("backend.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
