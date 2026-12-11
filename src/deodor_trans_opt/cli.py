"""Command-line interface for deodor_trans_opt (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from deodor_trans_opt.lipid_reconcile import run_benchmark, run_fault_replay

from .http_api import create_http_server
from .pipeline import DeodorPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deodor_trans_opt",
        description="Refined edible oil deodorizer TFA suppression micro-batch gradient alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run end-to-end deodorizer batch alignment demo")
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:)")

    bench_cmd = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    bench_cmd.add_argument("--trays", type=int, default=600, help="Number of synthetic tray records")
    bench_cmd.add_argument("--batch-cap", type=int, default=12, help="Micro-batch slot capacity")

    sub.add_parser("fault-replay", help="Run fault-injection verification scenarios")

    serve_cmd = sub.add_parser("serve", help="Start HTTP JSON diagnostics and batch submission server")
    serve_cmd.add_argument(
        "--host",
        default=os.environ.get("DEODOR_HOST", "127.0.0.1"),
        help="Bind host address",
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DEODOR_PORT", "8080")),
        help="Bind TCP port",
    )
    serve_cmd.add_argument(
        "--db",
        default=os.environ.get("DEODOR_DB_PATH", ":memory:"),
        help="SQLite WAL file path",
    )
    return parser


def _print_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipeline = DeodorPipeline(db_path=args.db)
        try:
            report = pipeline.run_demo()
        finally:
            pipeline.close()
        _print_json(report)
        return 0 if report["five_mode_equivalence"]["equivalent"] else 1

    if args.command == "bench":
        metrics = run_benchmark(tray_count=args.trays, batch_cap=args.batch_cap)
        _print_json(metrics.to_dict())
        return 0

    if args.command == "fault-replay":
        summary = run_fault_replay()
        _print_json(summary.to_dict())
        return 0 if summary.all_passed else 1

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        bound_host, bound_port = server.server_address[:2]
        sys.stdout.write(
            json.dumps(
                {
                    "status": "listening",
                    "host": bound_host,
                    "port": bound_port,
                    "db": args.db,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        sys.stdout.flush()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    parser.print_help()
    return 2


def main() -> None:
    raise SystemExit(run_cli())
