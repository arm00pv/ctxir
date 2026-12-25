"""Executive FinOps ROI & CSV reporting built on `ctxir.PulseStore` summaries."""

from __future__ import annotations

import csv
import io
from typing import Any


def build_finops_report(summary: dict[str, Any], *, since_hours: float = 24.0) -> dict[str, Any]:
    """Enrich a `ctxir.PulseStore.summary(...)` snapshot with executive FinOps ROI & annualized projections."""
    totals = summary.get("totals") if isinstance(summary.get("totals"), dict) else summary
    requests = int(totals.get("total_events") or totals.get("requests") or 0)
    est_in = int(totals.get("total_input_tokens") or totals.get("input_tokens") or 0)
    est_cached = int(totals.get("total_cached_tokens") or totals.get("cached_tokens") or 0)
    est_cost = float(totals.get("total_est_cost_usd") or totals.get("est_cost_usd") or 0.0)
    est_savings = float(totals.get("total_est_savings_usd") or totals.get("est_savings_usd") or 0.0)
    real_pt = int(totals.get("real_upstream_prompt_tokens") or totals.get("real_prompt_tokens") or 0)
    real_ct = int(totals.get("real_upstream_cached_tokens") or totals.get("real_cached_tokens") or 0)
    real_cost = float(totals.get("real_upstream_cost_usd") or totals.get("real_cost_usd") or 0.0)
    real_savings = float(totals.get("real_upstream_savings_usd") or totals.get("real_savings_usd") or 0.0)

    has_real = real_pt > 0
    has_real_usd = (real_cost > 0.0) or (real_savings > 0.0)
    reconciled_cost = real_cost if has_real_usd else est_cost
    reconciled_savings = real_savings if has_real_usd else est_savings
    gross_without_cache = reconciled_cost + reconciled_savings
    effective_discount_pct = (
        round((reconciled_savings / gross_without_cache) * 100.0, 2) if gross_without_cache > 0 else 0.0
    )

    window_h = max(0.01, float(since_hours or summary.get("since_hours") or 24.0))
    scale_year = (24.0 * 365.0) / window_h
    annualized_spend = round(reconciled_cost * scale_year, 2)
    annualized_savings = round(reconciled_savings * scale_year, 2)

    sim_hit = float(totals.get("fleet_hit_ratio") or totals.get("avg_hit_ratio") or 0.0)
    real_hit = totals.get("real_upstream_hit_ratio")
    reconciled_hit = float(real_hit) if (has_real and real_hit is not None) else sim_hit

    tenants_raw = summary.get("tenants") or summary.get("by_tenant") or []
    tenants_out: list[dict[str, Any]] = []
    for row in tenants_raw:
        t_real_cost = float(row.get("real_cost_usd") or 0.0)
        t_real_sav = float(row.get("real_savings_usd") or 0.0)
        t_has_real = (int(row.get("real_prompt_tokens") or 0) > 0) or (t_real_cost > 0.0 or t_real_sav > 0.0)
        t_cost = t_real_cost if t_has_real else float(row.get("est_cost_usd") or 0.0)
        t_sav = t_real_sav if t_has_real else float(row.get("est_savings_usd") or 0.0)
        t_gross = t_cost + t_sav
        t_disc = round((t_sav / t_gross) * 100.0, 2) if t_gross > 0 else 0.0
        t_in = int(row.get("real_prompt_tokens") or row.get("input_tokens") or 0)
        t_ct = int(row.get("real_cached_tokens") or row.get("cached_tokens") or 0)
        t_hit = (
            float(row.get("real_upstream_hit_ratio"))
            if (row.get("real_upstream_hit_ratio") is not None)
            else (round(t_ct / t_in, 4) if t_in > 0 else float(row.get("avg_hit_ratio") or 0.0))
        )
        tenants_out.append(
            {
                "tenant": str(row.get("tenant") or "default"),
                "requests": int(row.get("requests") or 0),
                "input_tokens": t_in,
                "cached_tokens": t_ct,
                "reconciled_hit_ratio": round(t_hit, 4),
                "reconciled_cost_usd": round(t_cost, 6),
                "reconciled_savings_usd": round(t_sav, 6),
                "effective_discount_pct": t_disc,
                "annualized_savings_usd": round(t_sav * scale_year, 2),
                "source": "real_upstream" if t_has_real else "simulated",
            }
        )
    tenants_out.sort(key=lambda r: r["reconciled_cost_usd"], reverse=True)

    return {
        "schema": "ctxir-pulse.finops-report.v1",
        "window_hours": window_h,
        "telemetry_source": "real_upstream" if has_real else "simulated",
        "totals": {
            "requests": requests,
            "input_tokens": real_pt if has_real else est_in,
            "cached_tokens": real_ct if has_real else est_cached,
            "sim_hit_ratio": round(sim_hit, 4),
            "real_upstream_hit_ratio": round(float(real_hit), 4) if real_hit is not None else None,
            "reconciled_hit_ratio": round(reconciled_hit, 4),
            "reconciled_cost_usd": round(reconciled_cost, 6),
            "reconciled_savings_usd": round(reconciled_savings, 6),
            "effective_discount_pct": effective_discount_pct,
            "annualized_spend_usd": annualized_spend,
            "annualized_savings_usd": annualized_savings,
        },
        "by_tenant": tenants_out,
        "by_cluster": summary.get("clusters") or summary.get("by_cluster") or [],
    }


def render_report_csv(report: dict[str, Any]) -> str:
    """Render an executive FinOps report as Finance-ready CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "tenant",
            "requests",
            "input_tokens",
            "cached_tokens",
            "reconciled_hit_ratio",
            "reconciled_cost_usd",
            "reconciled_savings_usd",
            "effective_discount_pct",
            "annualized_savings_usd",
            "telemetry_source",
        ]
    )
    for row in report.get("by_tenant") or []:
        writer.writerow(
            [
                row["tenant"],
                row["requests"],
                row["input_tokens"],
                row["cached_tokens"],
                row["reconciled_hit_ratio"],
                row["reconciled_cost_usd"],
                row["reconciled_savings_usd"],
                row["effective_discount_pct"],
                row["annualized_savings_usd"],
                row["source"],
            ]
        )
    return buf.getvalue()
