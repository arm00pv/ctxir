"""Standalone `PulseControlPlane` extending `ctxir.CtxirPulseServer` with Fleet Registry & Executive ROI APIs."""

from __future__ import annotations

import hmac
import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

import ctxir
from ctxir_pulse.dashboard import DASHBOARD_HTML
from ctxir_pulse.reporting import build_finops_report, render_report_csv


@dataclass(frozen=True)
class ClusterRecord:
    """Registered edge `ctxir-proxy` cluster tracked by `PulseControlPlane`."""

    name: str
    proxy_url: str
    region: str = "default"
    policy_file: str | None = None
    registered_at: float = 0.0


class PulseControlPlane(ctxir.CtxirPulseServer):
    """Multi-cluster AI FinOps collector, fleet registry, executive ROI API, and modern `/dashboard`."""

    def __init__(self, config: ctxir.PulseConfig | None = None) -> None:
        super().__init__(config or ctxir.PulseConfig())
        self._init_fleet_table()
        # Keep in-memory API keys for registered clusters (never echoed by GET /api/clusters!)
        self._cluster_api_keys: dict[str, str] = {}

    def _init_fleet_table(self) -> None:
        with self.store._lock:  # noqa: SLF001
            self.store._conn.execute(  # noqa: SLF001
                """
                CREATE TABLE IF NOT EXISTS fleet_clusters (
                    name TEXT PRIMARY KEY,
                    proxy_url TEXT NOT NULL,
                    region TEXT NOT NULL DEFAULT 'default',
                    policy_file TEXT,
                    registered_at REAL NOT NULL
                )
                """
            )
            self.store._conn.commit()  # noqa: SLF001

    def register_cluster(
        self,
        *,
        name: str,
        proxy_url: str,
        region: str = "default",
        policy_file: str | None = None,
        api_key: str | None = None,
    ) -> ClusterRecord:
        now = time.time()
        clean_name = name.strip()
        clean_url = proxy_url.strip().rstrip("/")
        if not clean_name or not clean_url:
            raise ValueError("cluster name and proxy_url are required")
        with self.store._lock:  # noqa: SLF001
            self.store._conn.execute(  # noqa: SLF001
                """
                INSERT INTO fleet_clusters (name, proxy_url, region, policy_file, registered_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    proxy_url = excluded.proxy_url,
                    region = excluded.region,
                    policy_file = excluded.policy_file,
                    registered_at = excluded.registered_at
                """,
                (clean_name, clean_url, region.strip() or "default", policy_file, now),
            )
            self.store._conn.commit()  # noqa: SLF001
        if api_key:
            self._cluster_api_keys[clean_name] = api_key
        return ClusterRecord(
            name=clean_name,
            proxy_url=clean_url,
            region=region.strip() or "default",
            policy_file=policy_file,
            registered_at=now,
        )

    def list_clusters(self, *, probe: bool = False) -> list[dict[str, Any]]:
        with self.store._lock:  # noqa: SLF001
            rows = self.store._conn.execute(  # noqa: SLF001
                "SELECT name, proxy_url, region, policy_file, registered_at FROM fleet_clusters ORDER BY name ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "name": str(row["name"]),
                "proxy_url": str(row["proxy_url"]),
                "region": str(row["region"]),
                "policy_file": row["policy_file"],
                "registered_at": float(row["registered_at"]),
                "healthy": None,
                "hit_ratio": None,
            }
            if probe:
                healthy, hit_ratio = self._probe_cluster(item["proxy_url"])
                item["healthy"] = healthy
                item["hit_ratio"] = hit_ratio
            out.append(item)
        return out

    @staticmethod
    def _probe_cluster(proxy_url: str) -> tuple[bool, float | None]:
        try:
            with urllib.request.urlopen(f"{proxy_url}/health", timeout=2.0) as resp:
                healthy = resp.status == 200
        except Exception:
            return False, None
        hit_ratio: float | None = None
        try:
            with urllib.request.urlopen(f"{proxy_url}/metrics", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_hr = data.get("real_upstream_cache_hit_ratio")
                if raw_hr is None:
                    raw_hr = data.get("avg_cache_hit_ratio")
                if isinstance(raw_hr, (int, float)):
                    hit_ratio = float(raw_hr)
        except Exception:
            pass
        return healthy, hit_ratio

    def _check_admin_auth(self, headers: Any) -> bool:
        expected = self.config.admin_api_key
        if not expected:
            return True
        provided = headers.get("X-Ctxir-Api-Key") or ""
        if not provided:
            auth = headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def _build_handler(self) -> type[Any]:
        base_handler_cls = super()._build_handler()
        control_plane = self

        class _ControlPlaneHandler(base_handler_cls):  # type: ignore[valid-type, misc]
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path in ("/", "/dashboard"):
                    body = DASHBOARD_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path in ("/api/report", "/api/report.csv"):
                    if not control_plane._check_admin_auth(self.headers):
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    try:
                        since_hours = float(qs.get("since_hours", ["24"])[0])
                    except ValueError:
                        since_hours = 24.0
                    summary = control_plane.store.summary(since_hours=since_hours)
                    report = build_finops_report(summary, since_hours=since_hours)
                    if path == "/api/report.csv":
                        csv_bytes = render_report_csv(report).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", 'attachment; filename="ctxir-pulse-finops.csv"')
                        self.send_header("Content-Length", str(len(csv_bytes)))
                        self.end_headers()
                        self.wfile.write(csv_bytes)
                        return
                    self._send_json(200, report)
                    return

                if path == "/api/clusters":
                    if not control_plane._check_admin_auth(self.headers):
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    probe = qs.get("probe", ["0"])[0] in ("1", "true", "yes")
                    self._send_json(200, {"clusters": control_plane.list_clusters(probe=probe)})
                    return

                super().do_GET()

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path == "/api/clusters/register":
                    if not control_plane._check_admin_auth(self.headers):
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    n = int(self.headers.get("Content-Length") or "0")
                    try:
                        req_obj = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                        rec = control_plane.register_cluster(
                            name=str(req_obj.get("name") or ""),
                            proxy_url=str(req_obj.get("proxy_url") or ""),
                            region=str(req_obj.get("region") or "default"),
                            policy_file=req_obj.get("policy_file"),
                            api_key=req_obj.get("api_key"),
                        )
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    self._send_json(200, {"registered": True, "cluster": asdict(rec)})
                    return

                if path == "/api/clusters/broadcast-policy":
                    if not control_plane._check_admin_auth(self.headers):
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    n = int(self.headers.get("Content-Length") or "0")
                    try:
                        req_obj = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                    except json.JSONDecodeError:
                        self._send_json(400, {"error": "invalid_json"})
                        return
                    policy_obj = req_obj.get("policy")
                    if not isinstance(policy_obj, dict):
                        self._send_json(400, {"error": "missing_policy_object"})
                        return
                    clusters = control_plane.list_clusters(probe=False)
                    results: list[dict[str, Any]] = []
                    for cl in clusters:
                        c_url = str(cl["proxy_url"]).rstrip("/")
                        c_key = control_plane._cluster_api_keys.get(cl["name"])
                        hdrs = {"Content-Type": "application/json"}
                        if c_key:
                            hdrs["X-Ctxir-Api-Key"] = c_key
                        req = urllib.request.Request(
                            f"{c_url}/admin/policy/reload",
                            data=b"{}",
                            headers=hdrs,
                            method="POST",
                        )
                        try:
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                body = json.loads(resp.read().decode("utf-8") or "{}")
                                results.append({"cluster": cl["name"], "url": c_url, "ok": resp.status == 200, "response": body})
                        except Exception as exc:
                            results.append({"cluster": cl["name"], "url": c_url, "ok": False, "error": str(exc)})
                    sha = control_plane.store.record_policy_revision(policy_obj, results)
                    self._send_json(200, {"pushed": True, "policy_sha256": sha, "results": results})
                    return

                super().do_POST()

        return _ControlPlaneHandler
