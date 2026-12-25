"""Verify the entire 5-product `ctxir` ecosystem in one local command.

Runs:
  1. `ctxir-flow` Python pytest suite (packages/ctxir-flow/tests)
  2. `@ctxir/flow` TypeScript Node 24 test suite (packages/ctxir-flow/ts/test/flow.test.ts)
  3. `ctxir-pulse` Python pytest suite + CLI demo (packages/ctxir-pulse/tests)
  4. `ctxir-desk` Python pytest suite + CLI smoke test (apps/ctxir-desk/tests)
  5. `ctxir-gate` Action runner self-test (actions/ctxir-gate/gate_runner.py)
  6. Core `ctxir` 4-product integration test (python/tests/test_phase61_four_product_e2e.py)
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(label: str, cmd: list[str], *, extra_pythonpath: list[Path] | None = None) -> None:
    env = dict(os.environ)
    if extra_pythonpath:
        parts = [str(p) for p in extra_pythonpath]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
    print(f"\n==> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"FAILED [{label}] with exit code {proc.returncode}")


def main() -> int:
    py = sys.executable
    _run("ctxir-flow (Python)", [py, "-m", "pytest", "-q", "packages/ctxir-flow/tests"], extra_pythonpath=[ROOT / "packages/ctxir-flow/src"])
    _run("@ctxir/flow (TypeScript)", ["node", "--test", "packages/ctxir-flow/ts/test/flow.test.ts"])
    _run("ctxir-pulse (Python)", [py, "-m", "pytest", "-q", "packages/ctxir-pulse/tests"], extra_pythonpath=[ROOT / "packages/ctxir-pulse/src"])
    _run("ctxir-pulse demo", [py, "-m", "ctxir_pulse.cli", "demo"], extra_pythonpath=[ROOT / "packages/ctxir-pulse/src"])
    _run("ctxir-desk (Python)", [py, "-m", "pytest", "-q", "apps/ctxir-desk/tests"], extra_pythonpath=[ROOT / "apps/ctxir-desk/src"])
    _run("ctxir-desk smoke", [py, "-m", "ctxir_desk.launcher", "--smoke-test"], extra_pythonpath=[ROOT / "apps/ctxir-desk/src"])
    with tempfile.TemporaryDirectory() as td:
        _run(
            "ctxir-gate Action runner",
            [
                py,
                "actions/ctxir-gate/gate_runner.py",
                "actions/ctxir-gate/samples/sample_flow_trace.json",
                "--baseline",
                "actions/ctxir-gate/samples/sample_flow_trace.json",
                "--min-hit-ratio",
                "0.75",
                "--markdown-out",
                str(Path(td) / "gate.md"),
            ],
        )
    _run("Full 4-product E2E", [py, "-m", "pytest", "-q", "python/tests/test_phase61_four_product_e2e.py"])
    print("\nALL 5 ECOSYSTEM PRODUCTS VERIFIED GREEN!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
