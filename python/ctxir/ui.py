"""Phase 19: Zero-Dependency Built-In Web UI HTML for `ctxir proxy`."""

from __future__ import annotations

from pathlib import Path

_DASHBOARD_FALLBACK_PATH = (
    Path(__file__).resolve().parents[2] / "crates" / "ctxir-proxy" / "src" / "dashboard.html"
)

DASHBOARD_CSP = (
    "default-src 'self' 'unsafe-inline'; "
    "connect-src 'self' https://api.github.com; "
    "frame-ancestors 'none'"
)

# Embedded self-contained HTML so installed wheels work with zero external assets or repo files.
_EMBEDDED_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ctxir — Prefix-Cache Proxy Dashboard</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #131b2e; --panel-alt: #18223a; --border: #263354;
      --text: #e6edf7; --muted: #8ea0c0; --accent: #38bdf8; --good: #34d399;
      --warn: #fbbf24; --bad: #f87171;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: radial-gradient(circle at top right, #162242 0%, var(--bg) 55%); color: var(--text); font-family: var(--sans); line-height: 1.45; }
    header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 16px 24px; border-bottom: 1px solid var(--border); background: rgba(11,16,32,0.85); backdrop-filter: blur(8px); position: sticky; top: 0; z-index: 10; }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand h1 { margin: 0; font-size: 1.15rem; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-family: var(--mono); background: rgba(56,189,248,0.14); color: var(--accent); border: 1px solid rgba(56,189,248,0.35); }
    .badge.good { background: rgba(52,211,153,0.14); color: var(--good); border-color: rgba(52,211,153,0.35); }
    .badge.warn { background: rgba(251,191,36,0.14); color: var(--warn); border-color: rgba(251,191,36,0.35); }
    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    button, select, input { background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 0.82rem; }
    button, select { cursor: pointer; }
    button:hover { border-color: var(--accent); }
    button.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: transparent; font-weight: 600; }
    main { max-width: 1240px; margin: 0 auto; padding: 20px 24px 40px; display: grid; gap: 18px; }
    .grid-top { display: grid; grid-template-columns: 260px 1fr; gap: 18px; }
    @media (max-width: 820px) { .grid-top { grid-template-columns: 1fr; } }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }
    .card h2 { margin: 0 0 12px; font-size: 0.92rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .gauge-wrap { display: flex; flex-direction: column; align-items: center; justify-content: center; }
    .gauge-val { font-size: 1.85rem; font-weight: 700; font-family: var(--mono); }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
    .kpi { background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
    .kpi .label { font-size: 0.76rem; color: var(--muted); }
    .kpi .val { font-size: 1.45rem; font-weight: 700; font-family: var(--mono); margin-top: 4px; }
    .proto-bars { display: grid; gap: 8px; margin-top: 14px; }
    .proto-row { display: grid; grid-template-columns: 145px 1fr 48px; align-items: center; gap: 10px; font-size: 0.82rem; font-family: var(--mono); }
    .bar-track { height: 10px; background: #0d1426; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--good)); width: 0%; transition: width 0.25s ease; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-family: var(--mono); }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .playground { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 900px) { .playground { grid-template-columns: 1fr; } }
    textarea { width: 100%; min-height: 210px; background: #0a1020; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-family: var(--mono); font-size: 0.8rem; resize: vertical; }
    pre { margin: 0; min-height: 210px; max-height: 320px; overflow: auto; background: #0a1020; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-family: var(--mono); font-size: 0.78rem; white-space: pre-wrap; word-break: break-word; }
    .row-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
    .update-banner { display: none; padding: 10px 14px; border-radius: 10px; border: 1px solid rgba(56,189,248,0.45); background: rgba(56,189,248,0.1); font-size: 0.85rem; }
    .update-banner code { font-family: var(--mono); background: rgba(0,0,0,0.3); padding: 2px 6px; border-radius: 4px; }
    .muted { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>ctxir proxy</h1>
      <span id="version-badge" class="badge">v...</span>
      <span id="engine-badge" class="badge good">live</span>
      <span id="upstream-text" class="muted"></span>
    </div>
    <div class="controls">
      <button id="toggle-poll">Pause (2s)</button>
      <button id="check-update">Check Updates</button>
      <a href="/openapi.json" target="_blank" style="color:var(--accent);font-size:0.82rem;text-decoration:none;">/openapi.json</a>
      <a href="/metrics/prometheus" target="_blank" style="color:var(--accent);font-size:0.82rem;text-decoration:none;">/metrics/prometheus</a>
    </div>
  </header>
  <main>
    <div id="update-banner" class="update-banner"></div>
    <section class="grid-top">
      <div class="card gauge-wrap">
        <h2 id="gauge-title">KV-Cache Hit (Simulated)</h2>
        <svg viewBox="0 0 140 140" width="140" height="140" aria-label="Cache Hit Gauge">
          <circle cx="70" cy="70" r="56" fill="none" stroke="#1d2845" stroke-width="12"/>
          <circle id="gauge-arc" cx="70" cy="70" r="56" fill="none" stroke="#34d399" stroke-width="12" stroke-linecap="round" stroke-dasharray="351.86" stroke-dashoffset="351.86" transform="rotate(-90 70 70)"/>
        </svg>
        <div id="hit-pct" class="gauge-val">0.0%</div>
        <div id="hit-sub" class="muted" style="font-family:var(--mono);margin-top:2px;">real: — · sim: 0.0%</div>
        <div id="prefix-hash" class="muted" style="font-family:var(--mono);margin-top:4px;">prefix: —</div>
      </div>
      <div class="card">
        <h2>Live Proxy Telemetry</h2>
        <div class="kpis">
          <div class="kpi"><div class="label">Total Requests</div><div id="k-total" class="val">0</div></div>
          <div class="kpi"><div class="label">Auto-Healed</div><div id="k-healed" class="val" style="color:var(--good)">0</div></div>
          <div class="kpi"><div class="label">Volatile Lines Moved</div><div id="k-vol" class="val" style="color:var(--accent)">0</div></div>
          <div class="kpi"><div class="label">Diff-Healed Lines</div><div id="k-diff" class="val" style="color:var(--good)">0</div></div>
          <div class="kpi"><div class="label">Compacted Tools</div><div id="k-compact" class="val" style="color:var(--accent)">0</div></div>
          <div class="kpi"><div class="label">Avg TTFT (ms)</div><div id="k-ttft" class="val">0.0</div></div>
          <div class="kpi"><div class="label">Queue Coalesced</div><div id="k-queue" class="val">0</div></div>
          <div class="kpi"><div class="label">Unique Prefixes</div><div id="k-uniq" class="val">0</div></div>
          <div class="kpi"><div class="label">Passthrough</div><div id="k-pass" class="val">0</div></div>
          <div class="kpi"><div class="label">Failovers</div><div id="k-failover" class="val" style="color:var(--warn)">0</div></div>
          <div class="kpi"><div class="label">Errors</div><div id="k-err" class="val" style="color:var(--bad)">0</div></div>
        </div>
        <div id="proto-bars" class="proto-bars"></div>
        <div id="replica-bars" class="proto-bars"></div>
      </div>
    </section>
    <section class="card">
      <h2>Recent Auto-Healed Requests (Sanitized Metadata Only)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Protocol</th><th>Path</th><th>Healed</th><th>Extracted</th><th>Stable Prefix</th><th>Sim Hit</th></tr></thead>
          <tbody id="events-body"><tr><td colspan="6" class="muted">No LLM requests observed yet.</td></tr></tbody>
        </table>
      </div>
    </section>
    <section id="governance-section" class="card">
      <h2>Tenant Governance &amp; Live Policy Control (/admin/tenants &amp; /admin/policy/reload)</h2>
      <div class="row-actions">
        <input id="admin-key-input" type="password" placeholder="Optional X-Ctxir-Api-Key (in-memory only)" autocomplete="off" style="min-width:260px;">
        <button id="refresh-tenants-btn">Refresh Tenants</button>
        <button id="reload-policy-btn" class="primary">Reload Policy</button>
        <span id="gov-status" class="muted"></span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Tenant</th><th>Daily Tokens Used / Limit</th><th>Utilization</th><th>Est. Cost / Saved ($)</th><th>RPM / Burst</th><th>Allowed Models</th></tr></thead>
          <tbody id="tenants-body"><tr><td colspan="6" class="muted">No tenant quota or policy tiers loaded yet.</td></tr></tbody>
        </table>
      </div>
    </section>
    <section class="card">
      <h2>Interactive Prefix-Heal Playground (POST /ui/inspect)</h2>
      <div class="row-actions">
        <select id="inspect-path">
          <option value="/v1/chat/completions">OpenAI Chat (/v1/chat/completions)</option>
          <option value="/v1/responses">OpenAI Responses (/v1/responses)</option>
          <option value="/v1/messages">Anthropic Messages (/v1/messages)</option>
        </select>
        <button id="load-sample">Load Cache-Busting Sample</button>
        <label class="muted" style="display:inline-flex;align-items:center;gap:5px;"><input id="inspect-compact" type="checkbox"> Preview Tool Compaction (400 chars)</label>
        <button id="run-inspect" class="primary">Inspect &amp; Auto-Heal</button>
      </div>
      <div class="playground">
        <div><div class="muted" style="margin-bottom:6px;">Raw Client Request JSON</div><textarea id="inspect-in"></textarea></div>
        <div><div class="muted" style="margin-bottom:6px;">Healed &amp; Compiled Output (Prefix-Cache-Safe)</div><pre id="inspect-out">Click "Inspect &amp; Auto-Heal" to preview how ctxir rewrites the request.</pre></div>
      </div>
    </section>
  </main>
  <script>
    const CIRC = 2 * Math.PI * 56;
    let polling = true, currentVersion = "0.0.0";
    const SAMPLES = {
      "/v1/chat/completions": { model: "gpt-4o", messages: [{ role: "system", content: "You are a deterministic SRE copilot.\nrequest_id: req-9042\n2026-12-22T15:30:00Z\nAlways cite metrics." }, { role: "user", content: "Summarize cluster KV-cache efficiency." }], tools: [{ type: "function", function: { name: "z_metrics", description: "Read metrics", parameters: { type: "object", properties: { b: { type: "string" }, a: { type: "string" } } } } }, { type: "function", function: { name: "a_status", description: "Check status", parameters: { type: "object", properties: {} } } }] },
      "/v1/responses": { model: "gpt-5-mini", instructions: "Follow strict runbook.\nsession_id=sess-42\n2026-12-22T15:30:00Z", input: "Check GPU memory pressure." },
      "/v1/messages": { model: "claude-sonnet-4-5", max_tokens: 1024, system: "You are a security reviewer.\nrequest_id: req-ant-77\nCheck all patches.", messages: [{ role: "user", content: "Audit PR #108." }] }
    };
    const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
    const setSample = () => { document.getElementById("inspect-in").value = JSON.stringify(SAMPLES[document.getElementById("inspect-path").value], null, 2); };
    async function loadHealth() {
      try {
        const h = await (await fetch("/health")).json();
        currentVersion = h.version || "0.0.0";
        document.getElementById("version-badge").textContent = "v" + currentVersion;
        const eng = h.engine || "python-stdlib";
        document.getElementById("engine-badge").textContent = h.tls_enabled ? (eng + " + TLS") : eng;
        document.getElementById("upstream-text").textContent = "upstream: " + (h.upstream || "—");
      } catch (_) {}
    }
    async function refreshMetrics() {
      if (!polling) return;
      try {
        const m = await (await fetch("/metrics")).json();
        const hasReal = m.real_upstream_cache_hit_ratio !== null && m.real_upstream_cache_hit_ratio !== undefined;
        const simPct = Math.max(0, Math.min(1, Number(m.avg_simulated_cache_hit_ratio || 0)));
        const pct = hasReal ? Math.max(0, Math.min(1, Number(m.real_upstream_cache_hit_ratio))) : simPct;
        document.getElementById("gauge-title").textContent = hasReal ? "Real Upstream KV-Cache Hit" : "Simulated KV-Cache Hit";
        document.getElementById("gauge-arc").setAttribute("stroke-dashoffset", String(CIRC * (1 - pct)));
        document.getElementById("hit-pct").textContent = (pct * 100).toFixed(1) + "%";
        document.getElementById("hit-sub").textContent = `real: ${hasReal ? (pct * 100).toFixed(1) + "%" : "—"} · sim: ${(simPct * 100).toFixed(1)}%`;
        document.getElementById("prefix-hash").textContent = "prefix: " + (m.last_stable_prefix_hash ? m.last_stable_prefix_hash.slice(0, 12) : "—");
        document.getElementById("k-total").textContent = m.requests_total ?? 0;
        document.getElementById("k-healed").textContent = m.healed_requests ?? 0;
        document.getElementById("k-vol").textContent = m.volatile_lines_extracted ?? 0;
        document.getElementById("k-diff").textContent = m.diff_healed_lines_total ?? 0;
        document.getElementById("k-compact").textContent = m.compacted_tool_outputs_total ?? 0;
        document.getElementById("k-ttft").textContent = Number(m.avg_ttft_ms || 0).toFixed(1);
        document.getElementById("k-queue").textContent = m.prefix_queue_reordered_total ?? 0;
        document.getElementById("k-uniq").textContent = m.unique_stable_prefixes ?? 0;
        document.getElementById("k-pass").textContent = m.passthrough_requests ?? 0;
        document.getElementById("k-failover").textContent = m.failover_events ?? 0;
        document.getElementById("k-err").textContent = m.error_requests ?? 0;
        const protos = m.requests_by_protocol || {};
        const maxC = Math.max(1, ...Object.values(protos));
        document.getElementById("proto-bars").innerHTML = Object.entries(protos).map(([k, v]) => `<div class="proto-row"><span>${esc(k)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round((v/maxC)*100)}%"></div></div><span>${v}</span></div>`).join("") || '<div class="muted">Waiting for protocol traffic…</div>';
        const reps = m.requests_by_replica || {}, repHealth = m.replica_health || {};
        const allReps = Array.from(new Set([...Object.keys(repHealth), ...Object.keys(reps)])).sort();
        const maxR = Math.max(1, ...allReps.map(k => reps[k] || 0));
        document.getElementById("replica-bars").innerHTML = allReps.map(k => { const v = reps[k] || 0; const ok = repHealth[k] !== false; return `<div class="proto-row"><span title="${esc(k)}"><span style="color:${ok?"var(--good)":"var(--bad)"}">●</span> ${esc(k.replace(/^https?:\/\//,""))}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round((v/maxR)*100)}%"></div></div><span>${v}</span></div>`; }).join("");
        const events = m.recent_events || [];
        document.getElementById("events-body").innerHTML = events.length ? events.slice().reverse().map(ev => `<tr><td>${esc(ev.protocol||"-")}</td><td>${esc(ev.path||"-")}</td><td><span class="badge ${ev.auto_healed?"good":"warn"}">${ev.auto_healed?"healed":"clean"}</span></td><td>${ev.extracted_count??0}</td><td>${esc((ev.stable_prefix_hash||"-").slice(0,12))}</td><td>${((ev.simulated_cache_hit_ratio||0)*100).toFixed(1)}%</td></tr>`).join("") : '<tr><td colspan="6" class="muted">No LLM requests observed yet.</td></tr>';
      } catch (_) {}
    }
    function adminHeaders(extra) { const h = Object.assign({}, extra || {}); const k = (document.getElementById("admin-key-input").value || "").trim(); if (k) h["X-Ctxir-Api-Key"] = k; return h; }
    async function refreshTenants() {
      const s = document.getElementById("gov-status"), tb = document.getElementById("tenants-body");
      try {
        const res = await fetch("/admin/tenants", { headers: adminHeaders() });
        if (res.status === 401) { s.textContent = "Proxy auth enabled — enter X-Ctxir-Api-Key to view tenants or reload policy."; return; }
        if (!res.ok) { s.textContent = "Governance API HTTP " + res.status; return; }
        const data = await res.json(), rows = data.tenants || [];
        s.textContent = `Tenants: ${rows.length} · Spend: $${Number(data.total_estimated_cost_usd_today||0).toFixed(4)} · Saved: $${Number(data.total_estimated_savings_usd_today||0).toFixed(4)} · State file: ${data.state_file_enabled ? "on" : "off"}`;
        tb.innerHTML = rows.length ? rows.map(t => { const lim = t.daily_tokens_limit > 0 ? String(t.daily_tokens_limit) : "unlimited"; const pct = t.quota_utilization_ratio != null ? Math.min(100, Math.round(Number(t.quota_utilization_ratio)*100)) : 0; const pl = t.quota_utilization_ratio != null ? (Number(t.quota_utilization_ratio)*100).toFixed(1)+"%" : "—"; const cs = "$" + Number(t.estimated_cost_usd_today||0).toFixed(4), ss = "$" + Number(t.estimated_savings_usd_today||0).toFixed(4); const mods = (t.allowed_models && t.allowed_models.length) ? t.allowed_models.join(", ") : "* (all)"; return `<tr><td>${esc(t.tenant)}</td><td>${esc(t.tokens_used_today)} / ${esc(lim)}</td><td><div class="bar-track" style="width:110px;display:inline-block;vertical-align:middle;margin-right:6px;"><div class="bar-fill" style="width:${pct}%"></div></div>${esc(pl)}</td><td>${esc(cs)} <span style="color:var(--good)">(${esc(ss)} saved)</span></td><td>${esc(t.rpm_limit||"∞")} / ${esc(t.burst_limit||"—")}</td><td>${esc(mods)}</td></tr>`; }).join("") : '<tr><td colspan="6" class="muted">No tenant usage or per-tenant policy overrides recorded yet.</td></tr>';
      } catch (_) {}
    }
    async function reloadPolicy() {
      const s = document.getElementById("gov-status"); s.textContent = "Reloading policy file…";
      try {
        const res = await fetch("/admin/policy/reload", { method: "POST", headers: adminHeaders() });
        const d = await res.json();
        if (res.ok && d.reloaded) { s.textContent = `Policy reloaded (#${d.reload_count}, ${d.tenants_count} tenants).`; refreshTenants(); }
        else { s.textContent = "Reload failed (" + res.status + "): " + (d.error || "unknown error"); }
      } catch (err) { s.textContent = "Reload error: " + err; }
    }
    async function runInspect() {
      const outEl = document.getElementById("inspect-out");
      try {
        const res = await fetch("/ui/inspect", { method: "POST", headers: adminHeaders({ "Content-Type": "application/json" }), body: JSON.stringify({ path: document.getElementById("inspect-path").value, compact_preview: Boolean(document.getElementById("inspect-compact")?.checked), body: JSON.parse(document.getElementById("inspect-in").value) }) });
        outEl.textContent = JSON.stringify(await res.json(), null, 2);
      } catch (err) { outEl.textContent = "Error: " + err; }
    }
    async function checkUpdates() {
      const b = document.getElementById("update-banner");
      b.style.display = "block"; b.textContent = "Checking latest public release on github.com/arm00pv/ctxir…";
      try {
        const res = await fetch("https://api.github.com/repos/arm00pv/ctxir/releases/latest");
        if (!res.ok) throw new Error("HTTP " + res.status);
        const rel = await res.json();
        const latest = String(rel.tag_name || "").replace(/^v/, "");
        b.innerHTML = latest && latest !== currentVersion ? `Update available: <strong>v${esc(currentVersion)} → v${esc(latest)}</strong>. Run <code>ctxir update</code> or view <a href="${esc(rel.html_url||"#")}" target="_blank" style="color:var(--accent)">release notes</a>.` : `You are on the latest release (<strong>v${esc(currentVersion)}</strong>).`;
      } catch (err) { b.textContent = "Could not reach GitHub Releases API: " + err; }
    }
    document.getElementById("toggle-poll").addEventListener("click", e => { polling = !polling; e.target.textContent = polling ? "Pause (2s)" : "Resume (2s)"; if (polling) refreshMetrics(); });
    document.getElementById("check-update").addEventListener("click", checkUpdates);
    document.getElementById("inspect-path").addEventListener("change", setSample);
    document.getElementById("load-sample").addEventListener("click", setSample);
    document.getElementById("run-inspect").addEventListener("click", runInspect);
    document.getElementById("refresh-tenants-btn").addEventListener("click", refreshTenants);
    document.getElementById("reload-policy-btn").addEventListener("click", reloadPolicy);
    setSample(); loadHealth(); refreshMetrics(); refreshTenants(); setInterval(() => { refreshMetrics(); if (polling) refreshTenants(); }, 2000);
  </script>
</body>
</html>
"""


def get_dashboard_html() -> str:
    """Return the self-contained HTML for the built-in `ctxir proxy` Web UI."""
    if _DASHBOARD_FALLBACK_PATH.is_file():
        return _DASHBOARD_FALLBACK_PATH.read_text(encoding="utf-8")
    return _EMBEDDED_DASHBOARD_HTML


__all__ = ["DASHBOARD_CSP", "get_dashboard_html"]
