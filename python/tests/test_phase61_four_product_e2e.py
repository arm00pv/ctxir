"""Phase 61 E2E integration test verifying all 4 standalone ctxir products compose seamlessly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def test_full_four_product_ecosystem_integration() -> None:
    root = Path(__file__).resolve().parents[2]
    script = root / "examples" / "phase61_full_4product_live_e2e.py"
    spec = importlib.util.spec_from_file_location("phase61_e2e", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase61_e2e"] = mod
    spec.loader.exec_module(mod)

    summary = mod.run_full_4product_e2e(live_cloud=False)
    assert summary["layer1_proxy"]["cluster_healthy"] is True
    assert summary["layer1_proxy"]["requests_total"] == 2
    assert summary["layer2a_flow"]["root_prefix_preserved"] is True
    assert summary["layer2a_flow"]["warm_sim_hit_pct"] >= 75.0
    assert summary["layer2b_gate"]["passed"] is True
    assert summary["layer2b_gate"]["report_bytes"] > 100
    assert summary["layer3_pulse"]["ingested_spans"] >= 2
    assert "platform-eng" in summary["layer3_pulse"]["tenants"]
