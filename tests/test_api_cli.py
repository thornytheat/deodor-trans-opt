"""Integration tests for CLI commands and ThreadingHTTPServer JSON API."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from deodor_trans_opt.cli import run_cli
from deodor_trans_opt.http_api import create_http_server
from deodor_trans_opt.lipid_reconcile import generate_synthetic_trays


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "api_test.sqlite3")
        self._server = create_http_server("127.0.0.1", 0, db_path=self._db_path)
        self._port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._server.pipeline.close()
        self._thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self._port}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return (resp.status, json.loads(resp.read().decode("utf-8")))
        except urllib.error.HTTPError as err:
            return (err.code, json.loads(err.read().decode("utf-8")))

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = self._request("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["wal_mode"], "wal")

        code_r, routes = self._request("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/deodor/submit-batch", paths)
        self.assertIn("/deodor/revoke-shard", paths)

    def test_register_recipe_version_and_submit_batch_idempotency(self) -> None:
        code_v, ver_resp = self._request(
            "POST",
            "/deodor/versions",
            {
                "recipe_version": "recipe-api-v2",
                "centers": {"oil_temp_c": 220.0},
                "scales": {"oil_temp_c": 16.0},
            },
        )
        self.assertEqual(code_v, 201)
        self.assertEqual(ver_resp["recipe"]["recipe_version"], "recipe-api-v2")

        trays = [t.to_dict() for t in generate_synthetic_trays(count=12, seed=101)]
        payload = {
            "column_group": "line-west",
            "recipe_version": "recipe-api-v2",
            "idempotency_key": "west-batch-001",
            "expected_revision": 0,
            "micro_batch_size": 4,
            "trays": trays,
        }
        code_1, res_1 = self._request("POST", "/deodor/submit-batch", payload)
        self.assertEqual(code_1, 200)
        self.assertFalse(res_1["idempotent_replay"])
        self.assertEqual(res_1["checkpoint"]["revision_no"], 1)

        code_2, res_2 = self._request("POST", "/deodor/submit-batch", payload)
        self.assertEqual(code_2, 200)
        self.assertTrue(res_2["idempotent_replay"])
        self.assertEqual(res_2["checkpoint"]["checkpoint_id"], res_1["checkpoint"]["checkpoint_id"])

    def test_submit_batch_optimistic_conflict_returns_409(self) -> None:
        trays = [t.to_dict() for t in generate_synthetic_trays(count=8, seed=102)]
        self._request(
            "POST",
            "/deodor/submit-batch",
            {
                "column_group": "line-north",
                "idempotency_key": "north-1",
                "expected_revision": 0,
                "trays": trays,
            },
        )
        code, conflict = self._request(
            "POST",
            "/deodor/submit-batch",
            {
                "column_group": "line-north",
                "idempotency_key": "north-2",
                "expected_revision": 0,
                "trays": trays,
            },
        )
        self.assertEqual(code, 409)
        self.assertEqual(conflict["actual_revision"], 1)

    def test_checkpoints_query_and_revoke_shard_rollback(self) -> None:
        trays_1 = [t.to_dict() for t in generate_synthetic_trays(count=8, seed=201)]
        for item in trays_1:
            item["shard_id"] = "shard-good-1"
        trays_2 = [t.to_dict() for t in generate_synthetic_trays(count=8, seed=202)]
        for item in trays_2:
            item["shard_id"] = "shard-late-2"
        trays_3 = [t.to_dict() for t in generate_synthetic_trays(count=8, seed=203)]
        for item in trays_3:
            item["shard_id"] = "shard-after-3"

        self._request(
            "POST",
            "/deodor/submit-batch",
            {"column_group": "line-south", "idempotency_key": "s-1", "expected_revision": 0, "trays": trays_1},
        )
        self._request(
            "POST",
            "/deodor/submit-batch",
            {"column_group": "line-south", "idempotency_key": "s-2", "expected_revision": 1, "trays": trays_2},
        )
        self._request(
            "POST",
            "/deodor/submit-batch",
            {"column_group": "line-south", "idempotency_key": "s-3", "expected_revision": 2, "trays": trays_3},
        )

        code_rev, rev_resp = self._request(
            "POST",
            "/deodor/revoke-shard",
            {"column_group": "line-south", "shard_id": "shard-late-2", "reason": "late_pressure_drift"},
        )
        self.assertEqual(code_rev, 200)
        self.assertFalse(rev_resp["revocation"]["idempotent_replay"])
        replayed_keys = [item["idempotency_key"] for item in rev_resp["revocation"]["replayed_batches"]]
        # tainted batch and every later batch are replayed; the clean first batch is never touched
        self.assertEqual(replayed_keys, ["s-2", "s-3"])

        # retrying the same revocation returns the identical receipt without a second recovery
        code_retry, retry_resp = self._request(
            "POST",
            "/deodor/revoke-shard",
            {"column_group": "line-south", "shard_id": "shard-late-2", "reason": "late_pressure_drift"},
        )
        self.assertEqual(code_retry, 200)
        self.assertTrue(retry_resp["revocation"]["idempotent_replay"])
        self.assertEqual(
            retry_resp["revocation"]["revocation_id"],
            rev_resp["revocation"]["revocation_id"],
        )
        self.assertEqual(retry_resp["revocation"]["replayed_batches"], [])

        code_ck, ck_resp = self._request("GET", "/deodor/checkpoints?column_group=line-south&limit=20")
        self.assertEqual(code_ck, 200)
        statuses = {item["idempotency_key"]: item["status"] for item in ck_resp["checkpoints"]}
        self.assertEqual(statuses["s-1"], "ACTIVE")
        self.assertEqual(statuses["s-2"], "ROLLED_BACK")
        self.assertEqual(statuses["s-3"], "ROLLED_BACK")
        self.assertTrue(
            any(key.startswith("s-3#replay-") for key in statuses),
            "downstream batch must be replayed into a fresh checkpoint",
        )
        self.assertEqual(ck_resp["checkpoints"][0]["status"], "ACTIVE")

    def test_cli_demo_and_fault_replay_return_zero_and_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = run_cli(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_mode_equivalence"]["equivalent"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = run_cli(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_out = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_out["all_passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["bench", "--trays", "120", "--batch-cap", "10"])
        self.assertEqual(rc, 0)
        bench_out = json.loads(buf.getvalue())
        self.assertEqual(bench_out["trays_total"], 120)
        self.assertIn("trays_per_sec", bench_out)
        self.assertIn("p95_ms", bench_out)
        self.assertIn("peak_kb", bench_out)


if __name__ == "__main__":
    unittest.main()
