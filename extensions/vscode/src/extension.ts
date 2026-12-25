import * as vscode from "vscode";
import {
  CtxirProxyService,
  DashboardSnapshot,
  formatInspectReport,
  formatStatusBarText,
} from "./proxyService";

const SECRET_KEY_ID = "ctxir.proxyApiKey";

class SimpleTreeItem extends vscode.TreeItem {
  constructor(label: string, description?: string, iconId?: string, tooltip?: string) {
    super(label, vscode.TreeItemCollapsibleState.None);
    if (description !== undefined) this.description = description;
    if (iconId) this.iconPath = new vscode.ThemeIcon(iconId);
    if (tooltip) this.tooltip = tooltip;
  }
}

class OverviewTreeProvider implements vscode.TreeDataProvider<SimpleTreeItem> {
  private readonly emitter = new vscode.EventEmitter<SimpleTreeItem | undefined>();
  readonly onDidChangeTreeData = this.emitter.event;
  private snap: DashboardSnapshot = { online: false };

  update(snap: DashboardSnapshot): void {
    this.snap = snap;
    this.emitter.fire(undefined);
  }

  getTreeItem(element: SimpleTreeItem): vscode.TreeItem {
    return element;
  }

  getChildren(): SimpleTreeItem[] {
    if (!this.snap.online || !this.snap.health || !this.snap.metrics) {
      return [
        new SimpleTreeItem(
          "Proxy Offline",
          this.snap.error ? this.snap.error.slice(0, 48) : "Not reachable",
          "debug-disconnect",
          "Run 'ctxir: Start Local Proxy in Terminal' or check ctxir.proxyUrl setting.",
        ),
      ];
    }
    const h = this.snap.health;
    const m = this.snap.metrics;
    const hasReal =
      m.real_upstream_cache_hit_ratio !== null && m.real_upstream_cache_hit_ratio !== undefined;
    const hitPct = `${(((hasReal ? Number(m.real_upstream_cache_hit_ratio) : Number(m.avg_simulated_cache_hit_ratio || 0))) * 100).toFixed(1)}% (${hasReal ? "real" : "sim"})`;
    const cost = Number(m.real_upstream_cost_usd_today || m.total_estimated_cost_usd_today || 0);
    const saved = Number(m.real_upstream_savings_usd_today || m.total_estimated_savings_usd_today || 0);

    const items: SimpleTreeItem[] = [
      new SimpleTreeItem("Status", `Online · v${h.version} (${h.engine})`, "pass"),
      new SimpleTreeItem("Upstream", h.upstream, "globe"),
      new SimpleTreeItem("Pricing Profile", h.pricing_profile || "vllm", "credit-card"),
      new SimpleTreeItem("KV-Cache Hit", hitPct, "flame"),
      new SimpleTreeItem("Requests / Auto-Healed", `${m.requests_total} / ${m.healed_requests}`, "pulse"),
      new SimpleTreeItem(
        "Diff-Healed / Compacted",
        `${m.diff_healed_lines_total ?? 0} lines · ${m.compacted_tool_outputs_total ?? 0} tools`,
        "sparkle",
      ),
      new SimpleTreeItem(
        "Avg TTFT / Queue Coalesced",
        `${Number(m.avg_ttft_ms || 0).toFixed(1)} ms · ${m.prefix_queue_reordered_total ?? 0} coalesced`,
        "dashboard",
      ),
      new SimpleTreeItem(
        "Today Spend / Saved",
        `$${cost.toFixed(4)} / $${saved.toFixed(4)} saved`,
        "graph",
      ),
      new SimpleTreeItem(
        "Governance Blocks",
        `403:${m.policy_denied_requests ?? 0} · quota:${m.quota_exceeded_requests ?? 0} · budget:${m.budget_exceeded_requests ?? 0}`,
        "shield",
      ),
    ];

    const replicas = h.replica_health ?? {};
    for (const [url, healthy] of Object.entries(replicas)) {
      items.push(
        new SimpleTreeItem(
          `Replica ${url.replace(/^https?:\/\//, "")}`,
          healthy ? "healthy" : "unhealthy",
          healthy ? "circle-filled" : "error",
          url,
        ),
      );
    }
    return items;
  }
}

class TenantsTreeProvider implements vscode.TreeDataProvider<SimpleTreeItem> {
  private readonly emitter = new vscode.EventEmitter<SimpleTreeItem | undefined>();
  readonly onDidChangeTreeData = this.emitter.event;
  private snap: DashboardSnapshot = { online: false };

  update(snap: DashboardSnapshot): void {
    this.snap = snap;
    this.emitter.fire(undefined);
  }

  getTreeItem(element: SimpleTreeItem): vscode.TreeItem {
    return element;
  }

  getChildren(): SimpleTreeItem[] {
    if (!this.snap.online) {
      return [new SimpleTreeItem("Proxy Offline", "Start ctxir proxy to view tenants", "debug-disconnect")];
    }
    if (this.snap.tenantsAuthRequired) {
      return [
        new SimpleTreeItem(
          "Proxy Auth Required",
          "Run 'ctxir: Set or Clear Proxy API Key'",
          "lock",
        ),
      ];
    }
    const rows = this.snap.tenants?.tenants ?? [];
    if (rows.length === 0) {
      return [new SimpleTreeItem("No Tenants Observed", "Send traffic or configure --policy-file", "info")];
    }
    return rows.map((t) => {
      const lim = t.daily_tokens_limit > 0 ? `${t.tokens_used_today}/${t.daily_tokens_limit} tok` : `${t.tokens_used_today} tok`;
      const cost = `$${Number(t.estimated_cost_usd_today ?? 0).toFixed(4)}`;
      const saved = `$${Number(t.estimated_savings_usd_today ?? 0).toFixed(4)} saved`;
      const budget =
        t.daily_budget_usd_limit && t.daily_budget_usd_limit > 0
          ? ` · cap $${t.daily_budget_usd_limit.toFixed(2)}`
          : "";
      const models = t.allowed_models.length ? t.allowed_models.join(", ") : "* (all)";
      return new SimpleTreeItem(
        t.tenant,
        `${lim} · ${cost} (${saved})${budget}`,
        "organization",
        `Tenant: ${t.tenant}\nModels: ${models}\nRPM: ${t.rpm_limit || "unlimited"}`,
      );
    });
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBar.command = "ctxir.openDashboard";
  statusBar.text = "$(sync~spin) ctxir…";
  statusBar.tooltip = "ctxir Prefix-Cache AI Proxy — click to open live /ui dashboard";
  statusBar.show();

  const overviewProvider = new OverviewTreeProvider();
  const tenantsProvider = new TenantsTreeProvider();

  const getConfig = () => vscode.workspace.getConfiguration("ctxir");
  const getProxyUrl = () => (getConfig().get<string>("proxyUrl") || "http://127.0.0.1:8787").replace(/\/+$/, "");
  const getService = () => new CtxirProxyService(getProxyUrl());

  const refresh = async (): Promise<void> => {
    const apiKey = await context.secrets.get(SECRET_KEY_ID);
    const snap = await getService().fetchSnapshot(apiKey);
    statusBar.text = formatStatusBarText(snap);
    overviewProvider.update(snap);
    tenantsProvider.update(snap);
  };

  let timer: NodeJS.Timeout | undefined;
  const resetTimer = (): void => {
    if (timer) clearInterval(timer);
    const secs = Math.max(1, Number(getConfig().get<number>("pollIntervalSeconds") || 5));
    timer = setInterval(() => {
      void refresh();
    }, secs * 1000);
  };

  context.subscriptions.push(
    statusBar,
    vscode.window.registerTreeDataProvider("ctxir.overviewView", overviewProvider),
    vscode.window.registerTreeDataProvider("ctxir.tenantsView", tenantsProvider),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("ctxir")) {
        resetTimer();
        void refresh();
      }
    }),
    vscode.commands.registerCommand("ctxir.refresh", async () => {
      await refresh();
    }),
    vscode.commands.registerCommand("ctxir.openDashboard", async () => {
      const url = `${getProxyUrl()}/ui`;
      await vscode.env.openExternal(vscode.Uri.parse(url));
    }),
    vscode.commands.registerCommand("ctxir.startLocalProxy", () => {
      const cfg = getConfig();
      const cmd = cfg.get<string>("proxyCommand") || "ctxir proxy";
      const upstream = cfg.get<string>("defaultUpstream") || "http://127.0.0.1:11434";
      const pricing = cfg.get<string>("pricingProfile") || "vllm";
      const parsed = new URL(getProxyUrl());
      const port = parsed.port || "8787";
      const term = vscode.window.createTerminal({ name: "ctxir proxy" });
      term.show();
      term.sendText(`${cmd} --port ${port} --upstream ${upstream} --pricing-profile ${pricing}`);
      setTimeout(() => {
        void refresh();
      }, 2500);
    }),
    vscode.commands.registerCommand("ctxir.setProxyApiKey", async () => {
      const value = await vscode.window.showInputBox({
        prompt: "Enter X-Ctxir-Api-Key for admin governance & /ui/inspect (leave empty to clear)",
        password: true,
        ignoreFocusOut: true,
      });
      if (value === undefined) return;
      if (value.trim() === "") {
        await context.secrets.delete(SECRET_KEY_ID);
        vscode.window.showInformationMessage("ctxir: Cleared stored Proxy API key.");
      } else {
        await context.secrets.store(SECRET_KEY_ID, value.trim());
        vscode.window.showInformationMessage("ctxir: Saved Proxy API key securely in OS keychain.");
      }
      await refresh();
    }),
    vscode.commands.registerCommand("ctxir.reloadPolicy", async () => {
      try {
        const apiKey = await context.secrets.get(SECRET_KEY_ID);
        const res = await getService().reloadPolicy(apiKey);
        vscode.window.showInformationMessage(
          `ctxir: Policy reloaded (#${res.reload_count ?? 1}, ${res.tenants_count ?? 0} tenants).`,
        );
        await refresh();
      } catch (err) {
        vscode.window.showErrorMessage(
          `ctxir policy reload failed: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }),
    vscode.commands.registerCommand("ctxir.inspectSelection", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor) {
        vscode.window.showWarningMessage("ctxir: Open a file or highlight a prompt/JSON payload to inspect.");
        return;
      }
      const rawText = editor.selection.isEmpty
        ? editor.document.getText()
        : editor.document.getText(editor.selection);
      try {
        const apiKey = await context.secrets.get(SECRET_KEY_ID);
        const result = await getService().inspectText(rawText, apiKey);
        const doc = await vscode.workspace.openTextDocument({
          language: "markdown",
          content: formatInspectReport(result),
        });
        await vscode.window.showTextDocument(doc, { viewColumn: vscode.ViewColumn.Beside, preview: true });
      } catch (err) {
        vscode.window.showErrorMessage(
          `ctxir inspect failed: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }),
    {
      dispose: () => {
        if (timer) clearInterval(timer);
      },
    },
  );

  resetTimer();
  void refresh();
}

export function deactivate(): void {
  // Subscriptions handle cleanup
}
