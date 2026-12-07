"""HTTP server and CLI entry for the local dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from portstudy.dotenv import load_dotenv
from portstudy.paths import data_dir

from .data import (
    account_detail,
    accounts_payload,
    book_payload,
    portfolio_detail,
    portfolios_payload,
    week_detail,
)
from .page import page_html


def _bad_week(week: str) -> bool:
    # empty, JS "undefined", or anything that looks like a path
    return (not week) or week in ("undefined", "null") or "/" in week or ".." in week


class Handler(BaseHTTPRequestHandler):
    roots: list[Path]

    def _root(self, qs: dict[str, list[str]]) -> Path:
        name = (qs.get("book") or [""])[0]
        for r in self.roots:
            if r.name == name or str(r) == name:
                return r
        return self.roots[-1] if self.roots else data_dir()

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/" or u.path.startswith("/?"):
            self._send(page_html().encode(), "text/html; charset=utf-8")
        elif u.path == "/api/books":
            self._send(
                json.dumps([{"name": r.name, "dir": str(r)} for r in self.roots]).encode(),
                "application/json",
            )
        elif u.path == "/api/data":
            self._send(
                json.dumps(book_payload(self._root(qs))).encode(), "application/json"
            )
        elif u.path == "/api/portfolios":
            week = (qs.get("week") or [""])[0]
            if _bad_week(week):
                self._send(
                    b'{"week":"","portfolios":[],"error":"bad week"}',
                    "application/json",
                )
                return
            self._send(
                json.dumps(portfolios_payload(self._root(qs), week)).encode(),
                "application/json",
            )
        elif u.path == "/api/portfolio":
            name = (qs.get("name") or [""])[0]
            week_values = qs.get("week")
            portfolio_week = week_values[0] if week_values else None
            if not name or "/" in name or ".." in name:
                self._send(b'{"error":"bad name"}', "application/json")
                return
            if portfolio_week is not None and _bad_week(portfolio_week):
                self._send(b'{"error":"bad week"}', "application/json")
                return
            self._send(
                json.dumps(
                    portfolio_detail(self._root(qs), name, portfolio_week)
                ).encode(),
                "application/json",
            )
        elif u.path == "/api/accounts":
            self._send(json.dumps(accounts_payload(self._root(qs))).encode(), "application/json")
        elif u.path == "/api/account":
            name = (qs.get("name") or [""])[0]
            self._send(
                json.dumps(account_detail(self._root(qs), name)).encode(), "application/json"
            )
        elif u.path == "/api/week":
            week = (qs.get("week") or [""])[0]
            if _bad_week(week):
                self._send(b'{"error":"bad week"}', "application/json")
                return
            self._send(
                json.dumps(week_detail(self._root(qs), week)).encode(), "application/json"
            )
        else:
            self.send_error(404)

    def log_message(self, *args: object) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--data-dir",
        action="append",
        default=None,
        help="data folder; repeat to compare books (default: PORTSTUDY_DATA_DIR or ./data)",
    )
    args = parser.parse_args(argv)
    roots = (
        [Path(p).resolve() for p in args.data_dir]
        if args.data_dir
        else [data_dir()]
    )
    Handler.roots = roots
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"dashboard: http://localhost:{args.port}  (books: {', '.join(str(r) for r in roots)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
