"""ctxir-pulse: Zero-Dependency Multi-Cluster FinOps, Governance & Compliance Control Plane.

Self-hostable SQLite-backed collector and control plane server that closes the loop
with fleets of `ctxir-proxy` edge sidecars:
  - `POST /ingest/webhook`  : Verifies `X-Ctxir-Signature-256` HMAC-SHA256 webhooks
  - `POST /ingest/audit`    : Ingests sanitized metadata-only JSON/JSONL audit logs (zero PII)
  - `POST /ingest/otlp`     : Ingests OTLP/JSON traces (`POST /v1/traces` alias)
  - `GET  /api/summary`     : Org-wide FinOps spend/savings rollup by tenant & cluster
  - `GET  /api/alerts`      : Filterable governance alerts & audit trail
  - `POST /api/policies/push`: Centralized policy distribution + live reload to edge proxies
  - `GET  /ui`              : Built-in Fleet FinOps & Governance dashboard (in-memory API key)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ctxir.proxy import hmac_sha256_hex


@dataclass(frozen=True)
class PulseConfig:
    """Runtime configuration for [`CtxirPulseServer`]."""

    host: str = "127.0.0.1"
    port: int = 8790
    db_path: str = ":memory:"
    webhook_secret: str | None = None
    admin_api_key: str | None = None
    cors_allow_origin: str | None = None
    alert_webhook_url: str | None = None
    alert_min_hit_ratio: float | None = None
    alert_max_tenant_cost_usd: float | None = None
    alert_max_latency_ms: float | None = None


def _extract_otlp_attr_value(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in val:
            raw = val[key]
            if key == "intValue":
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    return raw
            if key == "doubleValue":
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    return raw
            return raw
    return val


def _otlp_attrs_to_dict(attrs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(attrs, list):
        return out
    for item in attrs:
        if isinstance(item, dict) and "key" in item:
            out[str(item["key"])] = _extract_otlp_attr_value(item.get("value"))
    return out


class PulseStore:
    """Thread-safe SQLite store for org-wide FinOps spans, sanitized audit logs, webhooks, and policies."""

    def __init__(self, db_path: str = ":memory:") -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_epoch REAL NOT NULL,
                    source TEXT NOT NULL,
                    cluster TEXT NOT NULL,
                    tenant TEXT NOT NULL,
                    model TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    http_status INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    hit_ratio REAL NOT NULL,
                    est_cost_usd REAL NOT NULL,
                    est_savings_usd REAL NOT NULL,
                    real_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    real_cached_tokens INTEGER NOT NULL DEFAULT 0,
                    real_cost_usd REAL NOT NULL DEFAULT 0.0,
                    real_savings_usd REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS governance_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_epoch REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    tenant TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cluster TEXT NOT NULL,
                    signature_verified INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS policy_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_epoch REAL NOT NULL,
                    sha256 TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    targets_json TEXT NOT NULL
                );
                """
            )
            existing_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(telemetry_events)").fetchall()
            }
            for col_name, col_ddl in (
                ("real_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ("real_cached_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ("real_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("real_savings_usd", "REAL NOT NULL DEFAULT 0.0"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE telemetry_events ADD COLUMN {col_name} {col_ddl}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record_audit_event(self, raw: dict[str, Any], *, cluster: str = "default") -> None:
        # Strict metadata-only allowlist (zero prompt/response/credential storage)
        ts = float(raw.get("ts_epoch") or time.time())
        src_cluster = str(raw.get("cluster") or raw.get("service") or cluster)
        tenant = str(raw.get("tenant") or "default")
        model = str(raw.get("model") or "unknown")
        decision = str(raw.get("event") or raw.get("decision") or "allowed")
        status = int(raw.get("status") or raw.get("http_status") or 200)
        input_tokens = int(raw.get("input_tokens") or raw.get("est_tokens") or 0)
        cached_tokens = int(raw.get("cached_tokens") or 0)
        hit_ratio = float(raw.get("hit_ratio") or raw.get("prefix_hit_ratio") or 0.0)
        if cached_tokens == 0 and input_tokens > 0 and hit_ratio > 0.0:
            cached_tokens = int(round(input_tokens * hit_ratio))
        est_cost = float(raw.get("est_cost_usd") or raw.get("estimated_cost_usd") or 0.0)
        est_savings = float(raw.get("est_savings_usd") or raw.get("estimated_savings_usd") or 0.0)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry_events (
                    ts_epoch, source, cluster, tenant, model, decision, http_status,
                    input_tokens, cached_tokens, hit_ratio, est_cost_usd, est_savings_usd
                ) VALUES (?, 'audit', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    src_cluster,
                    tenant,
                    model,
                    decision,
                    status,
                    input_tokens,
                    cached_tokens,
                    hit_ratio,
                    est_cost,
                    est_savings,
                ),
            )
            self._conn.commit()

    def ingest_otlp_payload(self, payload: dict[str, Any]) -> int:
        ingested = 0
        resource_spans = payload.get("resourceSpans")
        if not isinstance(resource_spans, list):
            return 0
        now = time.time()
        rows: list[tuple[Any, ...]] = []
        for rs in resource_spans:
            if not isinstance(rs, dict):
                continue
            res_attrs = _otlp_attrs_to_dict((rs.get("resource") or {}).get("attributes"))
            cluster = str(res_attrs.get("service.name") or "ctxir-proxy")
            for ss in rs.get("scopeSpans") or []:
                if not isinstance(ss, dict):
                    continue
                for span in ss.get("spans") or []:
                    if not isinstance(span, dict):
                        continue
                    attrs = _otlp_attrs_to_dict(span.get("attributes"))
                    tenant = str(attrs.get("ctxir.tenant") or attrs.get("tenant") or "default")
                    model = str(attrs.get("ctxir.model") or attrs.get("gen_ai.request.model") or "unknown")
                    status = int(attrs.get("http.response.status_code") or attrs.get("http.status_code") or 200)
                    input_tokens = int(attrs.get("ctxir.est_tokens") or attrs.get("ctxir.input_tokens") or 0)
                    hit_ratio = float(
                        attrs.get("ctxir.prefix_hit_ratio")
                        or attrs.get("ctxir.sim_cache_hit_ratio")
                        or attrs.get("ctxir.hit_ratio")
                        or 0.0
                    )
                    cached_tokens = int(round(input_tokens * hit_ratio)) if input_tokens > 0 else 0
                    est_cost = float(attrs.get("ctxir.actual_cost_usd") or attrs.get("ctxir.est_cost_usd") or 0.0)
                    est_savings = float(attrs.get("ctxir.saved_usd") or attrs.get("ctxir.est_savings_usd") or 0.0)
                    real_pt = int(attrs.get("ctxir.upstream_prompt_tokens") or 0)
                    real_ct = int(attrs.get("ctxir.upstream_cached_tokens") or 0)
                    real_cost = float(attrs.get("ctxir.real_upstream_cost_usd") or 0.0)
                    real_sav = float(attrs.get("ctxir.real_upstream_savings_usd") or 0.0)
                    decision = "allowed" if status < 400 else f"http_{status}"
                    rows.append(
                        (
                            now,
                            "otlp",
                            cluster,
                            tenant,
                            model,
                            decision,
                            status,
                            input_tokens,
                            cached_tokens,
                            hit_ratio,
                            est_cost,
                            est_savings,
                            real_pt,
                            real_ct,
                            real_cost,
                            real_sav,
                        )
                    )
                    ingested += 1
        if rows:
            with self._lock:
                self._conn.executemany(
                    """
                    INSERT INTO telemetry_events (
                        ts_epoch, source, cluster, tenant, model, decision, http_status,
                        input_tokens, cached_tokens, hit_ratio, est_cost_usd, est_savings_usd,
                        real_prompt_tokens, real_cached_tokens, real_cost_usd, real_savings_usd
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._conn.commit()
        return ingested

    def record_webhook(
        self,
        *,
        event_type: str,
        payload: dict[str, Any],
        signature_verified: bool,
        cluster: str = "default",
    ) -> None:
        nested = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        tenant = str(nested.get("tenant") or payload.get("tenant") or "default")
        model = str(nested.get("model") or payload.get("model") or "unknown")
        src_cluster = str(payload.get("service") or payload.get("cluster") or nested.get("cluster") or cluster)
        summary = str(
            nested.get("detail")
            or nested.get("reason")
            or nested.get("error")
            or payload.get("detail")
            or payload.get("reason")
            or payload.get("error")
            or event_type
        )
        # Keep only metadata keys
        safe_payload = {
            k: v
            for k, v in payload.items()
            if k not in ("messages", "prompt", "content", "authorization", "api_key")
        }
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO governance_alerts (
                    ts_epoch, event_type, tenant, model, cluster, signature_verified, summary, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    event_type,
                    tenant,
                    model,
                    src_cluster,
                    1 if signature_verified else 0,
                    summary,
                    json.dumps(safe_payload, sort_keys=True),
                ),
            )
            self._conn.commit()

    def record_policy_revision(self, policy_obj: dict[str, Any], targets: list[dict[str, Any]]) -> str:
        canonical = json.dumps(policy_obj, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO policy_revisions (ts_epoch, sha256, policy_json, targets_json)
                VALUES (?, ?, ?, ?)
                """,
                (time.time(), digest, canonical, json.dumps(targets)),
            )
            self._conn.commit()
        return digest

    def summary(self, *, since_hours: float | None = None) -> dict[str, Any]:
        cutoff: float | None = None
        if since_hours is not None and since_hours > 0:
            cutoff = time.time() - (since_hours * 3600.0)
        where_ts = "WHERE ts_epoch >= ?" if cutoff is not None else ""
        ts_params: tuple[Any, ...] = (cutoff,) if cutoff is not None else ()

        with self._lock:
            tot = self._conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_events,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS total_cached_tokens,
                    COALESCE(AVG(hit_ratio), 0.0) AS avg_hit_ratio,
                    COALESCE(SUM(est_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(est_savings_usd), 0.0) AS total_savings_usd,
                    COALESCE(SUM(real_prompt_tokens), 0) AS real_prompt_tokens,
                    COALESCE(SUM(real_cached_tokens), 0) AS real_cached_tokens,
                    COALESCE(SUM(real_cost_usd), 0.0) AS real_cost_usd,
                    COALESCE(SUM(real_savings_usd), 0.0) AS real_savings_usd
                FROM telemetry_events
                {where_ts}
                """,
                ts_params,
            ).fetchone()

            tenant_rows = self._conn.execute(
                f"""
                SELECT
                    tenant,
                    COUNT(*) AS requests,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(AVG(hit_ratio), 0.0) AS avg_hit_ratio,
                    COALESCE(SUM(est_cost_usd), 0.0) AS est_cost_usd,
                    COALESCE(SUM(est_savings_usd), 0.0) AS est_savings_usd,
                    COALESCE(SUM(real_cost_usd), 0.0) AS real_cost_usd,
                    COALESCE(SUM(real_savings_usd), 0.0) AS real_savings_usd
                FROM telemetry_events
                {where_ts}
                GROUP BY tenant
                ORDER BY est_cost_usd DESC, requests DESC
                """,
                ts_params,
            ).fetchall()

            cluster_rows = self._conn.execute(
                f"""
                SELECT
                    cluster,
                    COUNT(*) AS requests,
                    COALESCE(AVG(hit_ratio), 0.0) AS avg_hit_ratio,
                    COALESCE(SUM(est_cost_usd), 0.0) AS est_cost_usd,
                    COALESCE(SUM(est_savings_usd), 0.0) AS est_savings_usd,
                    COALESCE(SUM(real_cost_usd), 0.0) AS real_cost_usd,
                    COALESCE(SUM(real_savings_usd), 0.0) AS real_savings_usd
                FROM telemetry_events
                {where_ts}
                GROUP BY cluster
                ORDER BY requests DESC
                """,
                ts_params,
            ).fetchall()

            alert_rows = self._conn.execute(
                f"""
                SELECT event_type, COUNT(*) AS cnt
                FROM governance_alerts
                {where_ts}
                GROUP BY event_type
                ORDER BY cnt DESC
                """,
                ts_params,
            ).fetchall()

            rev_count = self._conn.execute("SELECT COUNT(*) FROM policy_revisions").fetchone()[0]

        total_in = int(tot["total_input_tokens"])
        total_cached = int(tot["total_cached_tokens"])
        weighted_hit = (total_cached / total_in) if total_in > 0 else float(tot["avg_hit_ratio"])
        real_pt = int(tot["real_prompt_tokens"])
        real_ct = int(tot["real_cached_tokens"])
        real_hit = round(real_ct / real_pt, 6) if real_pt > 0 else None
        return {
            "since_hours": since_hours,
            "total_events": int(tot["total_events"]),
            "total_input_tokens": total_in,
            "total_cached_tokens": total_cached,
            "fleet_hit_ratio": weighted_hit,
            "total_est_cost_usd": float(tot["total_cost_usd"]),
            "total_est_savings_usd": float(tot["total_savings_usd"]),
            "real_upstream_prompt_tokens": real_pt,
            "real_upstream_cached_tokens": real_ct,
            "real_upstream_hit_ratio": real_hit,
            "real_upstream_cost_usd": round(float(tot["real_cost_usd"]), 6),
            "real_upstream_savings_usd": round(float(tot["real_savings_usd"]), 6),
            "policy_revisions_pushed": int(rev_count),
            "alerts_by_type": {str(r["event_type"]): int(r["cnt"]) for r in alert_rows},
            "tenants": [dict(r) for r in tenant_rows],
            "clusters": [dict(r) for r in cluster_rows],
        }

    def prometheus_metrics(self) -> str:
        s = self.summary()
        def _esc(val: str) -> str:
            return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")

        lines = [
            "# HELP ctxir_pulse_events_total Total telemetry events ingested by ctxir-pulse.",
            "# TYPE ctxir_pulse_events_total counter",
            f"ctxir_pulse_events_total {s['total_events']}",
            "# HELP ctxir_pulse_fleet_hit_ratio Weighted fleet-wide KV-cache hit ratio.",
            "# TYPE ctxir_pulse_fleet_hit_ratio gauge",
            f"ctxir_pulse_fleet_hit_ratio {s['fleet_hit_ratio']:.6f}",
            "# HELP ctxir_pulse_total_cost_usd Total estimated input USD spend across fleet.",
            "# TYPE ctxir_pulse_total_cost_usd gauge",
            f"ctxir_pulse_total_cost_usd {s['total_est_cost_usd']:.6f}",
            "# HELP ctxir_pulse_total_savings_usd Total estimated KV-cache USD savings across fleet.",
            "# TYPE ctxir_pulse_total_savings_usd gauge",
            f"ctxir_pulse_total_savings_usd {s['total_est_savings_usd']:.6f}",
            "# HELP ctxir_pulse_real_upstream_hit_ratio Fleet-wide real upstream-reported KV-cache hit ratio.",
            "# TYPE ctxir_pulse_real_upstream_hit_ratio gauge",
            f"ctxir_pulse_real_upstream_hit_ratio {(s['real_upstream_hit_ratio'] or 0.0):.6f}",
            "# HELP ctxir_pulse_real_upstream_cost_usd Fleet-wide reconciled real upstream USD input cost.",
            "# TYPE ctxir_pulse_real_upstream_cost_usd gauge",
            f"ctxir_pulse_real_upstream_cost_usd {s['real_upstream_cost_usd']:.6f}",
            "# HELP ctxir_pulse_real_upstream_savings_usd Fleet-wide reconciled real upstream KV-cache USD savings.",
            "# TYPE ctxir_pulse_real_upstream_savings_usd gauge",
            f"ctxir_pulse_real_upstream_savings_usd {s['real_upstream_savings_usd']:.6f}",
            "# HELP ctxir_pulse_policy_revisions_total Total centralized policy revisions pushed.",
            "# TYPE ctxir_pulse_policy_revisions_total counter",
            f"ctxir_pulse_policy_revisions_total {s['policy_revisions_pushed']}",
            "# HELP ctxir_pulse_tenant_cost_usd Estimated input USD spend per tenant.",
            "# TYPE ctxir_pulse_tenant_cost_usd gauge",
        ]
        for t in s["tenants"]:
            lbl = _esc(str(t["tenant"]))
            lines.append(f'ctxir_pulse_tenant_cost_usd{{tenant="{lbl}"}} {float(t["est_cost_usd"]):.6f}')
        lines.extend(
            [
                "# HELP ctxir_pulse_tenant_savings_usd Estimated KV-cache USD savings per tenant.",
                "# TYPE ctxir_pulse_tenant_savings_usd gauge",
            ]
        )
        for t in s["tenants"]:
            lbl = _esc(str(t["tenant"]))
            lines.append(f'ctxir_pulse_tenant_savings_usd{{tenant="{lbl}"}} {float(t["est_savings_usd"]):.6f}')
        lines.extend(
            [
                "# HELP ctxir_pulse_alerts_total Governance alerts recorded by event type.",
                "# TYPE ctxir_pulse_alerts_total counter",
            ]
        )
        for ev, cnt in s["alerts_by_type"].items():
            lines.append(f'ctxir_pulse_alerts_total{{event="{_esc(ev)}"}} {cnt}')
        return "\n".join(lines) + "\n"

    def list_alerts(
        self,
        *,
        limit: int = 50,
        tenant: str | None = None,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if tenant:
            clauses.append("tenant = ?")
            params.append(tenant)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, ts_epoch, event_type, tenant, model, cluster, signature_verified, summary, payload_json
                FROM governance_alerts
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["signature_verified"] = bool(item["signature_verified"])
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out


_PULSE_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ctxir-pulse — Fleet FinOps & Governance Control Plane</title>
  <style>
    :root { --bg:#090e1c; --card:#11192e; --border:#213055; --text:#eaf0ff; --muted:#91a4cc; --accent:#f97316; }
    body { margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:var(--bg); color:var(--text); }
    header { display:flex; justify-content:space-between; align-items:center; padding:14px 20px; border-bottom:1px solid var(--border); background:#0d1427; }
    main { max-width:1240px; margin:0 auto; padding:20px; display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    h2 { margin:0 0 12px; font-size:.9rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
    .kpis { display:grid; grid-template-columns:repeat(2,1fr); gap:10px; }
    .kpi { background:#0c1324; border:1px solid var(--border); border-radius:8px; padding:10px; }
    .kpi .v { font-size:1.3rem; font-weight:700; margin-top:4px; }
    table { width:100%; border-collapse:collapse; font-size:.85rem; }
    th,td { text-align:left; padding:6px 4px; border-bottom:1px solid var(--border); }
    input,button { background:#0c1324; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 10px; }
    button { background:var(--accent); color:#090e1c; border-color:var(--accent); font-weight:600; cursor:pointer; }
  </style>
</head>
<body>
  <header>
    <strong>ctxir-pulse — Fleet FinOps &amp; Governance Control Plane</strong>
    <div>
      <input id="key" type="password" placeholder="Admin X-Ctxir-Api-Key (memory only)" size="30" />
      <button id="btn" type="button">Refresh</button>
    </div>
  </header>
  <main>
    <section class="card">
      <h2>Org-Wide FinOps Summary</h2>
      <div class="kpis">
        <div class="kpi"><div>Fleet Hit Ratio</div><div id="hit" class="v">—</div></div>
        <div class="kpi"><div>Events Ingested</div><div id="ev" class="v">—</div></div>
        <div class="kpi"><div>Total Spend ($)</div><div id="cost" class="v">—</div></div>
        <div class="kpi"><div>Total KV Savings ($)</div><div id="save" class="v">—</div></div>
      </div>
    </section>
    <section class="card">
      <h2>Tenant FinOps Attribution</h2>
      <table><thead><tr><th>Tenant</th><th>Reqs</th><th>Cost ($)</th><th>Saved ($)</th></tr></thead>
      <tbody id="tenants"><tr><td colspan="4">Loading…</td></tr></tbody></table>
    </section>
    <section class="card" style="grid-column:1 / -1;">
      <h2>Verified Governance Alerts</h2>
      <table><thead><tr><th>Event</th><th>Tenant</th><th>Model</th><th>HMAC</th><th>Summary</th></tr></thead>
      <tbody id="alerts"><tr><td colspan="5">Loading…</td></tr></tbody></table>
    </section>
  </main>
  <script>
    const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    async function load() {
      const k = document.getElementById('key').value.trim();
      const h = k ? {'X-Ctxir-Api-Key': k} : {};
      const [sRes, aRes] = await Promise.all([fetch('/api/summary', {headers:h}), fetch('/api/alerts?limit=25', {headers:h})]);
      if (!sRes.ok) return;
      const s = await sRes.json();
      const hasReal = s.real_upstream_hit_ratio !== null && s.real_upstream_hit_ratio !== undefined;
      const hitVal = hasReal ? Number(s.real_upstream_hit_ratio) : Number(s.fleet_hit_ratio || 0);
      document.getElementById('hit').textContent = (hitVal * 100).toFixed(1) + '% (' + (hasReal ? 'real' : 'sim') + ')';
      document.getElementById('ev').textContent = s.total_events;
      const costVal = Number(s.real_upstream_cost_usd || s.total_est_cost_usd || 0);
      const saveVal = Number(s.real_upstream_savings_usd || s.total_est_savings_usd || 0);
      document.getElementById('cost').textContent = '$' + costVal.toFixed(4);
      document.getElementById('save').textContent = '$' + saveVal.toFixed(4);
      document.getElementById('tenants').innerHTML = (s.tenants || []).map((t) =>
        `<tr><td>${esc(t.tenant)}</td><td>${t.requests}</td><td>$${Number(t.est_cost_usd).toFixed(4)}</td><td>$${Number(t.est_savings_usd).toFixed(4)}</td></tr>`
      ).join('') || '<tr><td colspan="4">No events yet.</td></tr>';
      if (aRes.ok) {
        const a = await aRes.json();
        document.getElementById('alerts').innerHTML = (a.alerts || []).map((x) =>
          `<tr><td>${esc(x.event_type)}</td><td>${esc(x.tenant)}</td><td>${esc(x.model)}</td><td>${x.signature_verified ? 'OK' : 'none'}</td><td>${esc(x.summary)}</td></tr>`
        ).join('') || '<tr><td colspan="5">No governance alerts recorded.</td></tr>';
      }
    }
    document.getElementById('btn').addEventListener('click', load);
    load();
  </script>
</body>
</html>
"""


class CtxirPulseServer:
    """Thread-safe self-hostable `ctxir-pulse` FinOps & Governance Control Plane HTTP server."""

    def __init__(self, config: PulseConfig | None = None) -> None:
        self.config = config or PulseConfig()
        self.store = PulseStore(self.config.db_path)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            return f"http://{self.config.host}:{self.config.port}"
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        pulse = self
        cfg = self.config

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                if cfg.cors_allow_origin:
                    self.send_header("Access-Control-Allow-Origin", cfg.cors_allow_origin)
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, status: int, html: str) -> None:
                body = html.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
                )
                self.end_headers()
                self.wfile.write(body)

            def _check_admin_auth(self) -> bool:
                if not cfg.admin_api_key:
                    return True
                provided = self.headers.get("X-Ctxir-Api-Key") or ""
                if not provided:
                    auth = self.headers.get("Authorization") or ""
                    if auth.lower().startswith("bearer "):
                        provided = auth[7:].strip()
                if not provided or not hmac.compare_digest(provided, cfg.admin_api_key):
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length > 0 else b""

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                if cfg.cors_allow_origin:
                    self.send_header("Access-Control-Allow-Origin", cfg.cors_allow_origin)
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Ctxir-Api-Key, Authorization")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path

                if route == "/health":
                    summary = pulse.store.summary()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "service": "ctxir-pulse",
                            "db_path": cfg.db_path,
                            "webhook_hmac_required": bool(cfg.webhook_secret),
                            "admin_auth_enabled": bool(cfg.admin_api_key),
                            "total_events": summary["total_events"],
                        },
                    )
                    return

                if route in ("/", "/ui"):
                    self._send_html(200, _PULSE_UI_HTML)
                    return

                if route == "/metrics/prometheus":
                    body = pulse.store.prometheus_metrics().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if route == "/api/summary":
                    if not self._check_admin_auth():
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    since_raw = (qs.get("since_hours") or [None])[0]
                    since_hours = float(since_raw) if since_raw is not None else None
                    self._send_json(200, pulse.store.summary(since_hours=since_hours))
                    return

                if route == "/api/alerts":
                    if not self._check_admin_auth():
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    limit = int((qs.get("limit") or ["50"])[0])
                    tenant = (qs.get("tenant") or [None])[0]
                    ev_type = (qs.get("event") or [None])[0]
                    alerts = pulse.store.list_alerts(limit=limit, tenant=tenant, event_type=ev_type)
                    self._send_json(200, {"alerts": alerts, "count": len(alerts)})
                    return

                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                raw = self._read_body()

                if route == "/ingest/webhook":
                    verified = False
                    if cfg.webhook_secret:
                        sig_hdr = (self.headers.get("X-Ctxir-Signature-256") or "").strip()
                        expected = f"sha256={hmac_sha256_hex(cfg.webhook_secret.encode('utf-8'), raw)}"
                        if not sig_hdr or not hmac.compare_digest(sig_hdr, expected):
                            self._send_json(401, {"error": "invalid_webhook_signature"})
                            return
                        verified = True
                    try:
                        payload = json.loads(raw.decode("utf-8") or "{}")
                    except json.JSONDecodeError:
                        self._send_json(400, {"error": "invalid_json"})
                        return
                    ev_type = self.headers.get("X-Ctxir-Event") or str(payload.get("event") or "unknown")
                    cluster = self.headers.get("X-Ctxir-Cluster") or "default"
                    pulse.store.record_webhook(
                        event_type=ev_type,
                        payload=payload if isinstance(payload, dict) else {"raw": payload},
                        signature_verified=verified,
                        cluster=cluster,
                    )
                    pulse._dispatch_outbound_alert(
                        severity="warning" if ev_type != "policy_reloaded" else "info",
                        event_type=ev_type,
                        text=f"[ctxir-pulse] Governance event `{ev_type}` on cluster `{cluster}`",
                        details=payload if isinstance(payload, dict) else {"raw": payload},
                    )
                    self._send_json(202, {"accepted": True, "event": ev_type, "signature_verified": verified})
                    return

                if route == "/ingest/audit":
                    if not self._check_admin_auth():
                        return
                    cluster = self.headers.get("X-Ctxir-Cluster") or "default"
                    text = raw.decode("utf-8").strip()
                    if not text:
                        self._send_json(400, {"error": "empty_body"})
                        return
                    ingested = 0
                    try:
                        obj = json.loads(text)
                        items = obj if isinstance(obj, list) else [obj]
                    except json.JSONDecodeError:
                        items = [json.loads(line) for line in text.splitlines() if line.strip()]
                    for item in items:
                        if isinstance(item, dict):
                            pulse.store.record_audit_event(item, cluster=cluster)
                            ingested += 1
                            if cfg.alert_min_hit_ratio is not None:
                                hr = float(item.get("hit_ratio") or item.get("prefix_hit_ratio") or 0.0)
                                if hr + 1e-9 < cfg.alert_min_hit_ratio:
                                    tenant = str(item.get("tenant") or "default")
                                    pulse._dispatch_outbound_alert(
                                        severity="warning",
                                        event_type="cache_hit_degraded",
                                        text=(
                                            f"[ctxir-pulse] KV-cache hit ratio dropped to {hr * 100:.1f}% "
                                            f"for tenant `{tenant}` on `{cluster}` "
                                            f"(threshold: {cfg.alert_min_hit_ratio * 100:.1f}%)"
                                        ),
                                        details={"tenant": tenant, "cluster": cluster, "hit_ratio": hr},
                                    )
                    self._send_json(202, {"accepted": True, "ingested": ingested})
                    return

                if route in ("/ingest/otlp", "/v1/traces"):
                    try:
                        payload = json.loads(raw.decode("utf-8") or "{}")
                    except json.JSONDecodeError:
                        self._send_json(400, {"error": "invalid_json"})
                        return
                    ingested = pulse.store.ingest_otlp_payload(payload if isinstance(payload, dict) else {})
                    if ingested > 0:
                        if cfg.alert_min_hit_ratio is not None or cfg.alert_max_tenant_cost_usd is not None:
                            s_now = pulse.store.summary()
                            if cfg.alert_min_hit_ratio is not None:
                                eff_hr = (
                                    s_now["real_upstream_hit_ratio"]
                                    if s_now.get("real_upstream_hit_ratio") is not None
                                    else s_now.get("fleet_hit_ratio", 1.0)
                                )
                                if float(eff_hr) + 1e-9 < cfg.alert_min_hit_ratio:
                                    pulse._dispatch_outbound_alert(
                                        severity="warning",
                                        event_type="cache_hit_degraded",
                                        text=(
                                            f"[ctxir-pulse] Fleet KV-cache hit ratio at {float(eff_hr) * 100:.1f}% "
                                            f"(threshold: {cfg.alert_min_hit_ratio * 100:.1f}%)"
                                        ),
                                        details={
                                            "hit_ratio": float(eff_hr),
                                            "real_upstream": s_now.get("real_upstream_hit_ratio") is not None,
                                        },
                                    )
                            if cfg.alert_max_tenant_cost_usd is not None:
                                for trow in s_now.get("tenants") or []:
                                    t_cost = max(
                                        float(trow.get("real_cost_usd") or 0.0),
                                        float(trow.get("est_cost_usd") or 0.0),
                                    )
                                    if t_cost > cfg.alert_max_tenant_cost_usd:
                                        t_name = str(trow.get("tenant") or "default")
                                        pulse._dispatch_outbound_alert(
                                            severity="critical",
                                            event_type="tenant_spend_exceeded",
                                            text=(
                                                f"[ctxir-pulse] Tenant `{t_name}` spend ${t_cost:.4f} exceeded "
                                                f"alert threshold ${cfg.alert_max_tenant_cost_usd:.4f}"
                                            ),
                                            details={
                                                "tenant": t_name,
                                                "cost_usd": round(t_cost, 6),
                                                "threshold_usd": cfg.alert_max_tenant_cost_usd,
                                            },
                                        )
                        if cfg.alert_max_latency_ms is not None and isinstance(payload, dict):
                            for rspan in payload.get("resourceSpans") or []:
                                for sspan in (rspan.get("scopeSpans") or []) if isinstance(rspan, dict) else []:
                                    for sp in (sspan.get("spans") or []) if isinstance(sspan, dict) else []:
                                        if not isinstance(sp, dict):
                                            continue
                                        try:
                                            s_ns = int(sp.get("startTimeUnixNano") or 0)
                                            e_ns = int(sp.get("endTimeUnixNano") or 0)
                                        except (TypeError, ValueError):
                                            continue
                                        dur_ms = (e_ns - s_ns) / 1e6 if e_ns > s_ns else 0.0
                                        if dur_ms > cfg.alert_max_latency_ms:
                                            attrs = _otlp_attrs_to_dict(sp.get("attributes"))
                                            t_name = str(attrs.get("ctxir.tenant") or "default")
                                            model = str(attrs.get("gen_ai.request.model") or "unknown")
                                            pulse._dispatch_outbound_alert(
                                                severity="warning",
                                                event_type="latency_anomaly",
                                                text=(
                                                    f"[ctxir-pulse] High LLM latency {dur_ms:.1f}ms for "
                                                    f"tenant `{t_name}` model `{model}` "
                                                    f"(threshold: {cfg.alert_max_latency_ms:.1f}ms)"
                                                ),
                                                details={
                                                    "tenant": t_name,
                                                    "model": model,
                                                    "latency_ms": round(dur_ms, 2),
                                                    "threshold_ms": cfg.alert_max_latency_ms,
                                                },
                                            )
                    self._send_json(202, {"accepted": True, "spans_ingested": ingested})
                    return

                if route == "/api/policies/push":
                    if not self._check_admin_auth():
                        return
                    try:
                        req_obj = json.loads(raw.decode("utf-8") or "{}")
                    except json.JSONDecodeError:
                        self._send_json(400, {"error": "invalid_json"})
                        return
                    policy_obj = req_obj.get("policy")
                    if not isinstance(policy_obj, dict):
                        self._send_json(400, {"error": "missing_policy_object"})
                        return
                    targets = req_obj.get("targets") or []
                    results: list[dict[str, Any]] = []
                    for tgt in targets:
                        if not isinstance(tgt, dict) or not tgt.get("url"):
                            continue
                        target_url = str(tgt["url"]).rstrip("/")
                        policy_file = tgt.get("policy_file")
                        if policy_file:
                            Path(str(policy_file)).write_text(
                                json.dumps(policy_obj, indent=2), encoding="utf-8"
                            )
                        headers = {"Content-Type": "application/json"}
                        if tgt.get("api_key"):
                            headers["X-Ctxir-Api-Key"] = str(tgt["api_key"])
                        req = urllib.request.Request(
                            f"{target_url}/admin/policy/reload",
                            data=b"{}",
                            headers=headers,
                            method="POST",
                        )
                        try:
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                body = json.loads(resp.read().decode("utf-8") or "{}")
                                results.append(
                                    {"url": target_url, "ok": resp.status == 200, "status": resp.status, "response": body}
                                )
                        except Exception as exc:
                            results.append({"url": target_url, "ok": False, "error": str(exc)})
                    sha = pulse.store.record_policy_revision(policy_obj, results)
                    self._send_json(200, {"pushed": True, "policy_sha256": sha, "results": results})
                    return

                self._send_json(404, {"error": "not_found"})

        return _Handler

    def _dispatch_outbound_alert(
        self,
        *,
        severity: str,
        event_type: str,
        text: str,
        details: dict[str, Any],
    ) -> None:
        url = self.config.alert_webhook_url
        if not url:
            return
        body = json.dumps(
            {
                "text": text,
                "severity": severity,
                "event": event_type,
                "timestamp_epoch": time.time(),
                "details": details,
            }
        ).encode("utf-8")

        def _send() -> None:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5):
                    pass
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_send, daemon=True).start()

    def start(self) -> CtxirPulseServer:
        if self._httpd is not None:
            return self
        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), self._build_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        if self._httpd is None:
            self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), self._build_handler())
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        self.store.close()

    def __enter__(self) -> CtxirPulseServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
