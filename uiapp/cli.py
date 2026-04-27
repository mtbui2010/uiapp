"""
CLI — `uiapp run app.py`
Wraps streamlit run with sensible defaults and hot reload.
"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="uiapp",
        description="UIApp — run interactive Python UI apps",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ── run ──────────────────────────────────────────────────────────────────
    run_parser = subparsers.add_parser("run", help="Run an app file")
    run_parser.add_argument("file", help="Path to the Python app file")
    run_parser.add_argument(
        "--port", "-p", type=int, default=8501, help="Port (default 8501)"
    )
    run_parser.add_argument(
        "--no-reload", action="store_true", help="Disable hot reload"
    )
    run_parser.add_argument(
        "--renderer",
        default="streamlit",
        choices=["streamlit"],
        help="Renderer backend (default: streamlit)",
    )
    run_parser.add_argument(
        "--title", default=None, help="Override app title"
    )
    run_parser.add_argument(
        "--ssl-cert", default=None, metavar="FILE", help="Path to SSL certificate file (enables HTTPS)"
    )
    run_parser.add_argument(
        "--ssl-key", default=None, metavar="FILE", help="Path to SSL private key file"
    )

    # ── info ─────────────────────────────────────────────────────────────────
    subparsers.add_parser("info", help="Print package info")

    args = parser.parse_args()

    if args.command == "run":
        _run(args)
    elif args.command == "info":
        _info()
    else:
        parser.print_help()
        sys.exit(1)


def _run(args):
    app_path = Path(args.file).resolve()
    if not app_path.exists():
        print(f"[uiapp] Error: file not found: {app_path}", file=sys.stderr)
        sys.exit(1)

    if args.renderer == "streamlit":
        _run_streamlit(app_path, args)
    else:
        print(f"[uiapp] Unknown renderer: {args.renderer}", file=sys.stderr)
        sys.exit(1)


def _run_streamlit(app_path: Path, args):
    try:
        import streamlit
    except ImportError:
        print(
            "[uiapp] streamlit is not installed.\n"
            "Install it with:  pip install streamlit",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", str(args.port),
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
    ]

    if not args.no_reload:
        cmd += ["--server.runOnSave", "true"]

    if args.ssl_cert and args.ssl_key:
        cmd += ["--server.sslCertFile", str(Path(args.ssl_cert).resolve())]
        cmd += ["--server.sslKeyFile", str(Path(args.ssl_key).resolve())]

    if args.title:
        os.environ["UIAPP_TITLE"] = args.title

    scheme = "https" if (args.ssl_cert and args.ssl_key) else "http"
    print(f"[uiapp] Starting {app_path.name} on {scheme}://localhost:{args.port}")
    print(f"[uiapp] Hot reload: {'off' if args.no_reload else 'on'}")
    print(f"[uiapp] Press Ctrl+C to stop\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n[uiapp] Stopped.")
    except subprocess.CalledProcessError as e:
        print(f"[uiapp] Process exited with code {e.returncode}", file=sys.stderr)
        sys.exit(e.returncode)


def _info():
    from uiapp import __version__
    print(f"uiapp v{__version__}")
    print("Renderer: StreamlitRenderer")
    print("Docs: https://github.com/yourorg/uiapp")


if __name__ == "__main__":
    main()
