"""One-command zero-dependency desktop launcher for `ctxir-desk`.

Starts an embedded `ctxir.CtxirProxyServer` configured with CORS for localhost, serves the
zero-build `ctxir-desk` workbench UI on an ephemeral or fixed port, and launches the desktop
browser window pointing directly at the live sidecar.
"""

from __future__ import annotations

import argparse
import functools
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence

import ctxir
from ctxir_desk import __version__


def resolve_ui_dir() -> Path:
    """Locate the static `ui/` directory whether running from source checkout or installed wheel."""
    repo_ui = Path(__file__).resolve().parents[2] / "ui"
    if (repo_ui / "index.html").is_file():
        return repo_ui
    pkg_ui = Path(__file__).resolve().parent / "ui"
    if (pkg_ui / "index.html").is_file():
        return pkg_ui
    share_ui = Path(sys.prefix) / "share" / "ctxir-desk" / "ui"
    if (share_ui / "index.html").is_file():
        return share_ui
    raise FileNotFoundError("Could not locate ctxir-desk ui/index.html")


class DeskWorkbench:
    """Lifecycle wrapper running both `ctxir-proxy` and the local `ctxir-desk` static UI server."""

    def __init__(
        self,
        *,
        upstream: str = "http://127.0.0.1:11434",
        proxy_port: int = 8787,
        ui_port: int = 8795,
        pricing_profile: str = "vllm",
        compact_tool_chars: int = 0,
        fallback_upstream: str | None = None,
        spillover_above_tokens: int = 0,
        fallback_model: str | None = None,
        otlp_endpoint: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.ui_dir = resolve_ui_dir()
        self._proxy_cfg = ctxir.ProxyConfig(
            host="127.0.0.1",
            port=proxy_port,
            upstream_base_url=upstream,
            pricing_profile=pricing_profile,
            compact_tool_chars=compact_tool_chars,
            fallback_upstream=fallback_upstream,
            spillover_above_tokens=spillover_above_tokens,
            fallback_model=fallback_model,
            otlp_endpoint=otlp_endpoint,
            proxy_api_key=api_key,
            cors_allow_origin="*",
        )
        self.proxy = ctxir.CtxirProxyServer(self._proxy_cfg)
        self._ui_port_req = ui_port
        self._ui_httpd: ThreadingHTTPServer | None = None
        self._ui_thread: threading.Thread | None = None

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.proxy.port}"

    @property
    def ui_url(self) -> str:
        assert self._ui_httpd is not None
        port = self._ui_httpd.server_address[1]
        qs = urllib.parse.urlencode({"proxy": self.proxy_url})
        return f"http://127.0.0.1:{port}/?{qs}"

    def start(self) -> DeskWorkbench:
        self.proxy.start()
        handler = functools.partial(_QuietStaticHandler, directory=str(self.ui_dir))
        self._ui_httpd = ThreadingHTTPServer(("127.0.0.1", self._ui_port_req), handler)
        self._ui_thread = threading.Thread(target=self._ui_httpd.serve_forever, daemon=True)
        self._ui_thread.start()
        return self

    def shutdown(self) -> None:
        if self._ui_httpd is not None:
            self._ui_httpd.shutdown()
            self._ui_httpd.server_close()
            self._ui_httpd = None
        if self._ui_thread is not None:
            self._ui_thread.join(timeout=3.0)
            self._ui_thread = None
        self.proxy.shutdown()

    def __enter__(self) -> DeskWorkbench:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.shutdown()


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctxir-desk",
        description="Launch the ctxir-desk Prefix-Cache & FinOps Desktop Workbench",
    )
    parser.add_argument("--version", action="version", version=f"ctxir-desk {__version__}")
    parser.add_argument("--upstream", default="http://127.0.0.1:11434", help="Primary LLM upstream URL")
    parser.add_argument("--proxy-port", type=int, default=8787, help="Port for embedded ctxir-proxy")
    parser.add_argument("--ui-port", type=int, default=8795, help="Port for ctxir-desk workbench UI")
    parser.add_argument("--pricing-profile", default="vllm", choices=["vllm", "openai", "anthropic"])
    parser.add_argument("--compact-tool-chars", type=int, default=0)
    parser.add_argument("--fallback-upstream", default=None)
    parser.add_argument("--spillover-above-tokens", type=int, default=0)
    parser.add_argument("--fallback-model", default=None)
    parser.add_argument("--otlp-endpoint", default=None, help="Optional ctxir-pulse OTLP endpoint")
    parser.add_argument("--api-key", default=None, help="Optional inbound proxy API key")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the system browser")
    parser.add_argument("--smoke-test", action="store_true", help="Start, verify health & UI, and exit 0")
    args = parser.parse_args(argv)

    with DeskWorkbench(
        upstream=args.upstream,
        proxy_port=0 if args.smoke_test else args.proxy_port,
        ui_port=0 if args.smoke_test else args.ui_port,
        pricing_profile=args.pricing_profile,
        compact_tool_chars=args.compact_tool_chars,
        fallback_upstream=args.fallback_upstream,
        spillover_above_tokens=args.spillover_above_tokens,
        fallback_model=args.fallback_model,
        otlp_endpoint=args.otlp_endpoint,
        api_key=args.api_key,
    ) as desk:
        print(f"ctxir-desk {__version__} ready!", flush=True)
        print(f"  Workbench UI : {desk.ui_url}", flush=True)
        print(f"  Proxy Sidecar: {desk.proxy_url} -> {args.upstream}", flush=True)
        if args.smoke_test:
            return 0
        if not args.no_browser:
            webbrowser.open(desk.ui_url)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
