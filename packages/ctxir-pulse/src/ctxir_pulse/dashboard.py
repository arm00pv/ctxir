"""Zero-build dark glassmorphic executive FinOps & Fleet Control Plane dashboard HTML."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>ctxir-pulse — AI FinOps & Fleet Control Plane</title>
  <style>
    :root {
      --bg: #0b1020; --card: #121a30; --border: #243154;
      --text: #e6ecff; --muted: #8fa1c7; --accent: #38bdf8;
      --green: #34d399; --amber: #fbbf24; --red: #f87171;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { display: flex; justify-content: space-between; align-items: center; padding: 18px 28px; border-bottom: 1px solid var(--border); background: #0e1529; }
    header h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.02em; }
    header h1 span { color: var(--accent); }
    .controls { display: flex; gap: 10px; align-items: center; }
    input, select, button { background: #0b1224; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; font-size: 0.85rem; }
    button { background: #1d4ed8; border-color: #2563eb; cursor: pointer; font-weight: 600; }
    button.secondary { background: #16213d; border-color: var(--border); }
    main { max-width: 1240px; margin: 22px auto; padding: 0 24px 40px; display: grid; gap: 18px; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }
    .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-val { font-size: 1.75rem; font-weight: 700; margin-top: 6px; }
    .kpi-sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
    .green { color: var(--green); } .accent { color: var(--accent); } .amber { color: var(--amber); } .red { color: var(--red); }
    h2 { margin: 0 0 12px; font-size: 0.98rem; color: #c7d6fa; display: flex; justify-content: space-between; align-items: center; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid #1d2948; }
    th { color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }
    .pill.ok { background: rgba(52,211,153,0.16); color: var(--green); }
    .pill.bad { background: rgba(248,113,113,0.16); color: var(--red); }
    .pill.sim { background: rgba(56,189,248,0.16); color: var(--accent); }
    .grid-2 { display: grid; grid-template-columns: 1.4fr 1fr; gap: 18px; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    textarea { width: 100%; min-height: 96px; background: #0b1224; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px; font-family: ui-monospace, monospace; font-size: 0.8rem; }
  </style>
</head>
<body>
  <header>
    <h1><span>ctxir-pulse</span> · AI FinOps &amp; Fleet Control Plane</h1>
    <div class="controls">
      <select id="windowSel">
        <option value="1">Last 1h</option>
        <option value="24" selected>Last 24h</option>
        <option value="168">Last 7d</option>
        <option value="720">Last 30d</option>
      </select>
      <input id="apiKey" type="password" placeholder="Admin API Key (in-memory)" />
      <button class="secondary" onclick="refreshAll()">Refresh</button>
      <button onclick="downloadCsv()">Export CSV</button>
    </div>
  </header>

  <main>
    <section class="kpis">
      <div class="card">
        <div class="kpi-label">Reconciled KV-Cache Hit</div>
        <div class="kpi-val green" id="kHit">—</div>
        <div class="kpi-sub" id="kHitSub">Loading...</div>
      </div>
      <div class="card">
        <div class="kpi-label">Window Spend / Savings</div>
        <div class="kpi-val accent" id="kSpend">—</div>
        <div class="kpi-sub" id="kSavSub">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Projected Annual Savings</div>
        <div class="kpi-val green" id="kAnnual">—</div>
        <div class="kpi-sub" id="kDiscSub">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Requests / Active Fleet</div>
        <div class="kpi-val" id="kReqs">—</div>
        <div class="kpi-sub" id="kFleetSub">—</div>
      </div>
    </section>

    <section class="card">
      <h2>Per-Tenant FinOps Attribution <span class="kpi-sub" id="srcBadge"></span></h2>
      <table>
        <thead>
          <tr><th>Tenant</th><th>Requests</th><th>Input Tokens</th><th>Hit Ratio</th><th>Spend (USD)</th><th>Saved (USD)</th><th>Discount</th><th>Est. Annual Saved</th></tr>
        </thead>
        <tbody id="tenantBody"><tr><td colspan="8" style="color:var(--muted)">Loading telemetry...</td></tr></tbody>
      </table>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2>Registered Edge Clusters (Live Health)</h2>
        <table>
          <thead><tr><th>Cluster</th><th>Proxy URL</th><th>Status</th><th>Active Hit Ratio</th></tr></thead>
          <tbody id="clusterBody"><tr><td colspan="4" style="color:var(--muted)">No clusters registered yet.</td></tr></tbody>
        </table>
      </section>

      <section class="card">
        <h2>Broadcast Fleet Policy Reload</h2>
        <textarea id="policyJson">{ "default": { "rpm": 120, "burst": 20, "daily_budget_usd": 50.0 } }</textarea>
        <div style="margin-top:10px;display:flex;gap:10px;align-items:center;">
          <button onclick="broadcastPolicy()">Push &amp; Reload Fleet</button>
          <span id="pushStatus" class="kpi-sub"></span>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>Recent Governance Alerts &amp; Anomalies</h2>
      <table>
        <thead><tr><th>Type</th><th>Tenant</th><th>Cluster</th><th>Summary</th></tr></thead>
        <tbody id="alertBody"><tr><td colspan="4" style="color:var(--muted)">No alerts recorded.</td></tr></tbody>
      </table>
    </section>
  </main>

  <script>
    function authHeaders() {
      const k = document.getElementById("apiKey").value.trim();
      return k ? { "X-Ctxir-Api-Key": k } : {};
    }
    async function refreshAll() {
      const h = document.getElementById("windowSel").value;
      const [repRes, clRes, alRes] = await Promise.all([
        fetch(`/api/report?since_hours=${h}`, { headers: authHeaders() }),
        fetch(`/api/clusters?probe=1`, { headers: authHeaders() }),
        fetch(`/api/alerts?limit=15`, { headers: authHeaders() }),
      ]);
      if (repRes.ok) {
        const rep = await repRes.json();
        const t = rep.totals;
        document.getElementById("kHit").textContent = (t.reconciled_hit_ratio * 100).toFixed(1) + "%";
        document.getElementById("kHitSub").textContent = `source=${rep.telemetry_source} · sim=${(t.sim_hit_ratio * 100).toFixed(1)}%`;
        document.getElementById("kSpend").textContent = "$" + t.reconciled_cost_usd.toFixed(4);
        document.getElementById("kSavSub").textContent = `saved $${t.reconciled_savings_usd.toFixed(4)} in ${rep.window_hours}h`;
        document.getElementById("kAnnual").textContent = "$" + t.annualized_savings_usd.toLocaleString();
        document.getElementById("kDiscSub").textContent = `${t.effective_discount_pct}% effective KV-cache discount`;
        document.getElementById("kReqs").textContent = String(t.requests);
        document.getElementById("srcBadge").textContent = `Source: ${rep.telemetry_source}`;
        const tb = document.getElementById("tenantBody");
        tb.innerHTML = (rep.by_tenant.length ? rep.by_tenant : []).map(r => `
          <tr>
            <td><strong>${r.tenant}</strong></td>
            <td>${r.requests}</td>
            <td>${r.input_tokens.toLocaleString()}</td>
            <td class="green">${(r.reconciled_hit_ratio * 100).toFixed(1)}%</td>
            <td>$${r.reconciled_cost_usd.toFixed(5)}</td>
            <td class="green">$${r.reconciled_savings_usd.toFixed(5)}</td>
            <td>${r.effective_discount_pct}%</td>
            <td>$${r.annualized_savings_usd.toLocaleString()}</td>
          </tr>`).join("") || `<tr><td colspan="8" style="color:var(--muted)">No telemetry events in window.</td></tr>`;
      }
      if (clRes.ok) {
        const cl = await clRes.json();
        const list = cl.clusters || [];
        const healthy = list.filter(c => c.healthy).length;
        document.getElementById("kFleetSub").textContent = `${healthy}/${list.length} registered clusters healthy`;
        document.getElementById("clusterBody").innerHTML = list.map(c => `
          <tr>
            <td><strong>${c.name}</strong></td>
            <td>${c.proxy_url}</td>
            <td><span class="pill ${c.healthy ? 'ok' : 'bad'}">${c.healthy ? 'healthy' : 'unreachable'}</span></td>
            <td>${c.hit_ratio !== null && c.hit_ratio !== undefined ? (c.hit_ratio * 100).toFixed(1) + '%' : '—'}</td>
          </tr>`).join("") || `<tr><td colspan="4" style="color:var(--muted)">No clusters registered yet.</td></tr>`;
      }
      if (alRes.ok) {
        const al = await alRes.json();
        const rows = al.alerts || [];
        document.getElementById("alertBody").innerHTML = rows.map(a => `
          <tr>
            <td><span class="pill sim">${a.event_type}</span></td>
            <td>${a.tenant}</td>
            <td>${a.cluster}</td>
            <td>${a.summary}</td>
          </tr>`).join("") || `<tr><td colspan="4" style="color:var(--muted)">No alerts recorded.</td></tr>`;
      }
    }
    function downloadCsv() {
      const h = document.getElementById("windowSel").value;
      window.location.href = `/api/report.csv?since_hours=${h}`;
    }
    async function broadcastPolicy() {
      const st = document.getElementById("pushStatus");
      try {
        const policy = JSON.parse(document.getElementById("policyJson").value);
        const res = await fetch("/api/clusters/broadcast-policy", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ policy }),
        });
        const data = await res.json();
        st.textContent = res.ok ? `Broadcasted sha=${String(data.policy_sha256 || '').slice(0, 12)} (${(data.results || []).length} targets)` : `Error: ${data.error || res.status}`;
      } catch (e) {
        st.textContent = "Invalid JSON: " + e;
      }
    }
    document.getElementById("windowSel").addEventListener("change", refreshAll);
    refreshAll();
  </script>
</body>
</html>
"""
