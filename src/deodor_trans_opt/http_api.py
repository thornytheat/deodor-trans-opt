"""Zero-dependency HTTP JSON API backed by ThreadingHTTPServer and SQLite WAL."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from deodor_trans_opt.refinery_store import StoreConflictError
from deodor_trans_opt.sparge_norm import scale_recipe_from_spec

from .pipeline import DeodorPipeline

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Process and SQLite WAL storage health"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/deodor/submit-batch", "summary": "Submit deodorizer tray micro-batch"},
    {"method": "GET", "path": "/deodor/checkpoints", "summary": "Query persisted deodorizer checkpoints"},
    {"method": "POST", "path": "/deodor/revoke-shard", "summary": "Revoke faulty/late shard and roll back"},
    {"method": "POST", "path": "/deodor/versions", "summary": "Register or update normalization recipe version"},
)


class DeodorHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a DeodorPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: DeodorPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, DeodorRequestHandler)


class DeodorRequestHandler(BaseHTTPRequestHandler):
    """JSON request handler for deodorizer optimization endpoints."""

    server: DeodorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length <= 0:
            return {}
        if length > 10 * 1024 * 1024:
            raise ValueError("request payload exceeds 10 MiB limit")
        raw_bytes = self.rfile.read(length)
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)

        if route == "/healthz":
            health = self.server.pipeline.store.health_snapshot()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "deodor_trans_opt",
                    "wal_mode": health.journal_mode,
                    "recipe_count": health.recipe_count,
                    "checkpoint_count": health.checkpoint_count,
                    "revocation_count": health.revocation_count,
                },
            )
            return

        if route == "/routes":
            self._send_json(
                HTTPStatus.OK,
                {
                    "service": "deodor_trans_opt",
                    "default_recipe_version": self.server.pipeline.default_recipe.recipe_version,
                    "routes": list(REGISTERED_ROUTES),
                },
            )
            return

        if route == "/deodor/checkpoints":
            column_group = query.get("column_group", [None])[0]
            recipe_version = query.get("recipe_version", [None])[0]
            limit_raw = query.get("limit", ["20"])[0]
            try:
                limit = int(limit_raw)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "limit must be an integer"})
                return
            items = self.server.pipeline.list_checkpoints(
                column_group=column_group,
                recipe_version=recipe_version,
                limit=limit,
            )
            self._send_json(HTTPStatus.OK, {"count": len(items), "checkpoints": items})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"route not found: {route}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/deodor/versions":
            try:
                if not body.get("recipe_version"):
                    raise ValueError("recipe_version is required")
                recipe = scale_recipe_from_spec(body)
                saved = self.server.pipeline.register_recipe_version(recipe)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.CREATED, {"recipe": saved})
            return

        if route == "/deodor/submit-batch":
            try:
                column_group = str(body.get("column_group", "")).strip()
                idempotency_key = str(body.get("idempotency_key", "")).strip()
                trays = body.get("trays")
                if not isinstance(trays, list):
                    raise ValueError("trays must be a list of tray telemetry objects")
                expected_rev_raw = body.get("expected_revision")
                expected_rev = None if expected_rev_raw is None else int(expected_rev_raw)
                result = self.server.pipeline.submit_batch(
                    column_group=column_group,
                    raw_trays=trays,
                    idempotency_key=idempotency_key,
                    recipe_version=body.get("recipe_version"),
                    expected_revision=expected_rev,
                    window_start_ms=body.get("window_start_ms"),
                    window_end_ms=body.get("window_end_ms"),
                    micro_batch_size=int(body.get("micro_batch_size", 8)),
                    apply_shard_penalty=bool(body.get("apply_shard_penalty", True)),
                )
            except StoreConflictError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "error": str(exc),
                        "column_group": exc.column_group,
                        "expected_revision": exc.expected_revision,
                        "actual_revision": exc.actual_revision,
                    },
                )
                return
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if route == "/deodor/revoke-shard":
            try:
                column_group = str(body.get("column_group", "")).strip()
                shard_id = str(body.get("shard_id", "")).strip()
                reason = str(body.get("reason", "operator_revocation")).strip() or "operator_revocation"
                if not column_group or not shard_id:
                    raise ValueError("column_group and shard_id are required")
                record = self.server.pipeline.revoke_shard(column_group, shard_id, reason)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"revocation": record})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"route not found: {route}"})


def create_http_server(host: str, port: int, db_path: str = ":memory:") -> DeodorHTTPServer:
    """Create a configured DeodorHTTPServer ready to serve_forever."""
    pipeline = DeodorPipeline(db_path=db_path)
    return DeodorHTTPServer((host, port), pipeline)
