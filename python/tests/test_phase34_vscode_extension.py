"""VS Code extension (`extensions/vscode/`) manifest & live proxy E2E verification."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ctxir import CtxirProxyServer, ProxyConfig


def test_vscode_extension_manifest_and_live_proxy_e2e(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    ext_dir = root / "extensions" / "vscode"
    pkg = json.loads((ext_dir / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "ctxir-vscode"
    assert pkg["publisher"] == "arm00pv"
    assert not pkg.get("dependencies"), "VS Code extension must have 0 runtime npm dependencies"
    commands = {c["command"] for c in pkg["contributes"]["commands"]}
    assert {
        "ctxir.refresh",
        "ctxir.inspectSelection",
        "ctxir.openDashboard",
        "ctxir.startLocalProxy",
        "ctxir.reloadPolicy",
        "ctxir.setProxyApiKey",
    }.issubset(commands)

    node_bin = shutil.which("node")
    if not node_bin:
        return
    major = int(subprocess.check_output([node_bin, "--version"], text=True).strip().lstrip("v").split(".")[0])
    if major < 22:
        return

    policy_file = tmp_path / "vscode_policy.json"
    policy_file.write_text(
        json.dumps({"tenants": {"dev-team": {"daily_tokens": 10000, "daily_budget_usd": 5.0}}}),
        encoding="utf-8",
    )
    cfg = ProxyConfig(
        upstream_base_url="http://127.0.0.1:11434",
        host="127.0.0.1",
        port=0,
        proxy_api_key="vscode-e2e-key",
        policy_file=str(policy_file),
    )
    with CtxirProxyServer(cfg) as proxy:
        svc_url = (ext_dir / "src" / "proxyService.ts").as_uri()
        script = f"""
import assert from "node:assert/strict";
import {{ CtxirProxyService, formatInspectReport }} from {json.dumps(svc_url)};
const svc = new CtxirProxyService({json.dumps(proxy.base_url)});
const snap = await svc.fetchSnapshot("vscode-e2e-key");
assert.equal(snap.online, true);
assert.equal(snap.tenants?.tenant_count, 1);
const inspected = await svc.inspectText("You are an assistant.\\nrequest_id: req-vs-99", "vscode-e2e-key");
assert.equal(inspected.auto_healed, true);
assert.equal(inspected.extracted_volatile_lines.length, 1);
assert.ok(formatInspectReport(inspected).includes("req-vs-99"));
const rel = await svc.reloadPolicy("vscode-e2e-key");
assert.equal(rel.reloaded, true);
console.log("VSCODE_E2E_OK");
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        assert "VSCODE_E2E_OK" in proc.stdout


def test_license_crates_metadata_and_multiregistry_release_gates() -> None:
    root = Path(__file__).resolve().parents[2]
    for rel in ("LICENSE", "extensions/vscode/LICENSE", "sdks/ts/LICENSE"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "Apache License" in text and "Version 2.0" in text

    for crate in ("ctxir-cli", "ctxir-proxy"):
        cargo = (root / "crates" / crate / "Cargo.toml").read_text(encoding="utf-8")
        assert 'ctxir-core = { version = "' in cargo, f"{crate} must specify ctxir-core version for crates.io"

    release_wf = (root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for needle in (
        "build_vscode:",
        "SHA256SUMS.txt",
        "ENABLE_PYPI_PUBLISH",
        "ENABLE_NPM_PUBLISH",
        "ENABLE_CRATES_PUBLISH",
        "ENABLE_VSCE_PUBLISH",
        "ENABLE_OVSX_PUBLISH",
    ):
        assert needle in release_wf

    arch = (root / "docs" / "ECOSYSTEM_ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "```mermaid" in arch
    assert "ctxir-evals" in arch and "ctxir-agents" in arch and "ctxir Flame" in arch
