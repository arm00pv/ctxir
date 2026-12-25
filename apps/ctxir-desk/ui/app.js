// ctxir-desk zero-dependency UI controller (keeps API key strictly in DOM memory)
const $ = (id) => document.getElementById(id);

function baseUrl() {
  return ($("proxy-url").value || "http://127.0.0.1:8787").replace(/\/+$/, "");
}

function authHeaders() {
  const key = ($("api-key").value || "").trim();
  return key ? { "X-Ctxir-Api-Key": key } : {};
}

async function fetchJson(path, opts = {}) {
  const res = await fetch(`${baseUrl()}${path}`, {
    ...opts,
    headers: { ...authHeaders(), ...(opts.headers || {}) },
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return res.json();
}

async function refreshAll() {
  const pill = $("status-pill");
  try {
    const [health, metrics] = await Promise.all([fetchJson("/health"), fetchJson("/metrics")]);
    pill.textContent = `Online v${health.version || "?"} (${health.pricing_profile || "vllm"})`;
    pill.className = "pill ok";
    const hasReal = metrics.real_upstream_cache_hit_ratio !== null && metrics.real_upstream_cache_hit_ratio !== undefined;
    const hitRatio = hasReal
      ? Number(metrics.real_upstream_cache_hit_ratio)
      : Number(metrics.avg_simulated_cache_hit_ratio ?? metrics.overall_hit_ratio ?? metrics.avg_prefix_hit_ratio ?? 0);
    const hitPct = (hitRatio * 100).toFixed(1);
    $("kpi-hit").textContent = `${hitPct}% (${hasReal ? "real" : "sim"})`;
    $("kpi-reqs").textContent = String(metrics.requests_total ?? metrics.total_requests ?? 0);
    const costVal = Number(metrics.real_upstream_cost_usd_today || metrics.total_estimated_cost_usd_today || 0);
    const savVal = Number(metrics.real_upstream_savings_usd_today || metrics.total_estimated_savings_usd_today || 0);
    $("kpi-cost").textContent = `$${costVal.toFixed(4)}`;
    $("kpi-saved").textContent = `$${savVal.toFixed(4)}`;
    if ($("kpi-diff")) $("kpi-diff").textContent = String(metrics.diff_healed_lines_total ?? 0);
    if ($("kpi-compact")) $("kpi-compact").textContent = String(metrics.compacted_tool_outputs_total ?? 0);
    if ($("kpi-ttft")) $("kpi-ttft").textContent = Number(metrics.avg_ttft_ms || 0).toFixed(1);
    if ($("kpi-queue")) $("kpi-queue").textContent = String(metrics.prefix_queue_reordered_total ?? 0);

    try {
      const tenants = await fetchJson("/admin/tenants");
      const tbody = $("tenants-body");
      const list = tenants.tenants || [];
      if (!list.length) {
        tbody.innerHTML = '<tr><td colspan="4">No active tenant usage recorded yet.</td></tr>';
      } else {
        tbody.innerHTML = list
          .map(
            (t) =>
              `<tr><td>${escapeHtml(t.tenant)}</td><td>${Number(t.tokens_used_today ?? 0).toLocaleString()}</td>` +
              `<td>$${Number(t.estimated_cost_usd_today ?? 0).toFixed(4)}</td>` +
              `<td>$${Number(t.estimated_savings_usd_today ?? 0).toFixed(4)}</td></tr>`,
          )
          .join("");
      }
    } catch (_err) {
      $("tenants-body").innerHTML = '<tr><td colspan="4">Set X-Ctxir-Api-Key to view tenant governance.</td></tr>';
    }
  } catch (err) {
    pill.textContent = `Offline (${err.message})`;
    pill.className = "pill bad";
  }
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

$("refresh-btn").addEventListener("click", refreshAll);

$("reload-policy-btn").addEventListener("click", async () => {
  try {
    const out = await fetchJson("/admin/policy/reload", { method: "POST" });
    $("inspect-output").textContent = JSON.stringify(out, null, 2);
    await refreshAll();
  } catch (err) {
    $("inspect-output").textContent = `Policy reload failed: ${err.message}`;
  }
});

$("inspect-btn").addEventListener("click", async () => {
  try {
    const raw = $("inspect-input").value.trim();
    let payload;
    try {
      const parsed = JSON.parse(raw);
      payload = parsed.messages ? { path: "/v1/chat/completions", body: parsed } : parsed;
    } catch (_e) {
      payload = {
        path: "/v1/chat/completions",
        body: { model: "gpt-4o", messages: [{ role: "system", content: raw }, { role: "user", content: "Inspect" }] },
      };
    }
    const out = await fetchJson("/ui/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("inspect-output").textContent = JSON.stringify(out, null, 2);
  } catch (err) {
    $("inspect-output").textContent = `Inspect failed: ${err.message}`;
  }
});

refreshAll();
setInterval(refreshAll, 5000);
