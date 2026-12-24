import type { CtxirClient } from "./client.ts";

export interface FlowMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

export interface FlowState {
  userInput: string;
  artifacts: Record<string, unknown>;
  stepOutputs: Record<string, string>;
}

export type FlowHandlerOutput = string | { output: string; [key: string]: unknown };
export type FlowHandler = (
  messages: FlowMessage[],
  state: FlowState,
) => FlowHandlerOutput | Promise<FlowHandlerOutput>;
export type FlowRouter = (output: string, state: FlowState) => string | null;

export interface FlowAgent {
  name: string;
  rolePrompt: string;
  model?: string;
  client?: CtxirClient;
  handler?: FlowHandler;
  maxTokens?: number;
  nextAgent?: string | FlowRouter | null;
}

export interface FlowParallelGroup {
  name: string;
  agents: readonly string[];
  nextAgent?: string | FlowRouter | null;
}

export interface FlowStepRecord {
  stepIndex: number;
  agentName: string;
  outputText: string;
  prefixHash: string | null;
  estimatedCostUsd: number;
  estimatedSavingsUsd: number;
  rootPrefixPreserved: boolean;
  latencyMs: number;
}

export interface FlowRunResult {
  finalOutput: string;
  steps: FlowStepRecord[];
  artifacts: Record<string, unknown>;
  totalEstimatedCostUsd: number;
  totalEstimatedSavingsUsd: number;
  allRootPrefixesPreserved: boolean;
  haltedByBudget: boolean;
  budgetReason: string | null;
}

export interface PrefixFlowOptions {
  rootSystemPrompt: string;
  memoryContext?: string;
  tools?: unknown[];
  maxSteps?: number;
  maxCostUsd?: number;
  defaultClient?: CtxirClient;
  defaultModel?: string;
  tenantId?: string;
}

interface BranchExecution {
  agent: FlowAgent;
  outputText: string;
  artifactsUpdate: Record<string, unknown>;
  prefixHash: string | null;
  estimatedCostUsd: number;
  estimatedSavingsUsd: number;
  rootPrefixPreserved: boolean;
  latencyMs: number;
}

function extractAssistantText(payload: unknown): string {
  if (!payload || typeof payload !== "object") {
    return String(payload ?? "");
  }
  const obj = payload as Record<string, unknown>;
  const choices = obj.choices;
  if (Array.isArray(choices) && choices.length > 0) {
    const first = choices[0] as Record<string, unknown>;
    const msg = first?.message as Record<string, unknown> | undefined;
    if (msg && typeof msg.content === "string") {
      return msg.content;
    }
  }
  if (typeof obj.output_text === "string") {
    return obj.output_text;
  }
  return JSON.stringify(payload);
}

/**
 * Zero-dependency TypeScript prefix-native multi-agent workflow orchestrator.
 *
 * Keeps the leading root system + memory messages 100% byte-identical across
 * every sequential, conditionally branching, and parallel fan-out handoff so
 * `ctxir-proxy` and upstream LLM providers reuse the shared KV-cache prefix.
 */
export class PrefixFlow {
  private readonly rootSystemMessage: FlowMessage;
  private readonly tools?: unknown[];
  private readonly maxSteps: number;
  private readonly maxCostUsd?: number;
  private readonly defaultClient?: CtxirClient;
  private readonly defaultModel: string;
  private readonly tenantId?: string;
  private readonly agents = new Map<string, FlowAgent>();
  private readonly parallelGroups = new Map<string, FlowParallelGroup>();

  constructor(options: PrefixFlowOptions) {
    if (!options.rootSystemPrompt) {
      throw new Error("rootSystemPrompt must be non-empty");
    }
    const maxSteps = options.maxSteps ?? 12;
    if (maxSteps <= 0) {
      throw new Error("maxSteps must be positive");
    }
    const combinedRoot = options.memoryContext
      ? `${options.rootSystemPrompt}\n\n[Shared Memory]\n${options.memoryContext}`
      : options.rootSystemPrompt;
    this.rootSystemMessage = { role: "system", content: combinedRoot };
    this.tools = options.tools;
    this.maxSteps = maxSteps;
    this.maxCostUsd = options.maxCostUsd;
    this.defaultClient = options.defaultClient;
    this.defaultModel = options.defaultModel ?? "gpt-4o-mini";
    this.tenantId = options.tenantId;
  }

  addAgent(agent: FlowAgent): this {
    if (this.agents.has(agent.name) || this.parallelGroups.has(agent.name)) {
      throw new Error(`flow node '${agent.name}' is already registered`);
    }
    if (!agent.handler && !agent.client && !this.defaultClient) {
      throw new Error(`flow agent '${agent.name}' requires a handler or CtxirClient`);
    }
    this.agents.set(agent.name, agent);
    return this;
  }

  addParallel(group: FlowParallelGroup): this {
    if (this.agents.has(group.name) || this.parallelGroups.has(group.name)) {
      throw new Error(`flow node '${group.name}' is already registered`);
    }
    if (!group.agents.length) {
      throw new Error(`parallel group '${group.name}' must include at least one agent`);
    }
    this.parallelGroups.set(group.name, {
      ...group,
      agents: [...group.agents],
    });
    return this;
  }

  private buildMessages(history: readonly FlowMessage[], agent: FlowAgent, taskText: string): FlowMessage[] {
    const recent = history.slice(-4);
    return [
      this.rootSystemMessage,
      ...recent,
      {
        role: "user",
        content: `[Agent: ${agent.name}]\n${agent.rolePrompt}\n\nTask:\n${taskText}`,
      },
    ];
  }

  private async executeAgent(
    agent: FlowAgent,
    messages: FlowMessage[],
    state: FlowState,
  ): Promise<BranchExecution> {
    const t0 = Date.now();
    const firstMsg = messages[0];
    const rootPrefixPreserved =
      firstMsg !== undefined &&
      firstMsg.role === this.rootSystemMessage.role &&
      firstMsg.content === this.rootSystemMessage.content;

    if (agent.handler) {
      const raw = await agent.handler(messages, state);
      let outputText: string;
      const artifactsUpdate: Record<string, unknown> = {};
      if (typeof raw === "string") {
        outputText = raw;
      } else {
        Object.assign(artifactsUpdate, raw);
        outputText = String(raw.output ?? "");
      }
      return {
        agent,
        outputText,
        artifactsUpdate,
        prefixHash: null,
        estimatedCostUsd: 0,
        estimatedSavingsUsd: 0,
        rootPrefixPreserved,
        latencyMs: Math.max(1, Date.now() - t0),
      };
    }

    const client = agent.client ?? this.defaultClient;
    if (!client) {
      throw new Error(`flow agent '${agent.name}' has no handler or CtxirClient`);
    }
    const payload: Record<string, unknown> = {
      model: agent.model ?? this.defaultModel,
      messages,
      max_tokens: agent.maxTokens ?? 256,
    };
    if (this.tools && this.tools.length > 0) {
      payload.tools = this.tools;
    }
    const res = await client.chatCompletions(payload, {
      tenant: this.tenantId,
    });
    return {
      agent,
      outputText: extractAssistantText(res.data),
      artifactsUpdate: {},
      prefixHash: res.meta.stablePrefixHash ?? null,
      estimatedCostUsd: res.meta.estimatedCostUsd ?? 0,
      estimatedSavingsUsd: res.meta.estimatedSavingsUsd ?? 0,
      rootPrefixPreserved,
      latencyMs: Math.max(1, Date.now() - t0),
    };
  }

  async run(
    entryNode: string,
    userInput: string,
    initialArtifacts: Record<string, unknown> = {},
  ): Promise<FlowRunResult> {
    if (!this.agents.has(entryNode) && !this.parallelGroups.has(entryNode)) {
      throw new Error(`unknown entry node '${entryNode}'`);
    }
    const state: FlowState = {
      userInput,
      artifacts: { ...initialArtifacts },
      stepOutputs: {},
    };
    const history: FlowMessage[] = [{ role: "user", content: userInput }];
    const steps: FlowStepRecord[] = [];
    let currentName: string | null = entryNode;
    let currentTask = userInput;
    let totalCost = 0;
    let totalSavings = 0;
    let haltedByBudget = false;
    let budgetReason: string | null = null;
    let finalOutput = "";
    let stepIndex = 0;

    while (currentName !== null) {
      if (stepIndex >= this.maxSteps) {
        haltedByBudget = true;
        budgetReason = `maxSteps (${this.maxSteps}) reached`;
        break;
      }
      if (this.maxCostUsd !== undefined && totalCost >= this.maxCostUsd) {
        haltedByBudget = true;
        budgetReason = `maxCostUsd ($${this.maxCostUsd.toFixed(6)}) reached (spent $${totalCost.toFixed(6)})`;
        break;
      }

      const parallel = this.parallelGroups.get(currentName);
      if (parallel) {
        const branchAgents = parallel.agents.map((name) => {
          const ag = this.agents.get(name);
          if (!ag) {
            throw new Error(`parallel group '${parallel.name}' references unknown agent '${name}'`);
          }
          return ag;
        });
        const branchMessages = branchAgents.map((ag) => this.buildMessages(history, ag, currentTask));
        const results = await Promise.all(
          branchAgents.map((ag, idx) => this.executeAgent(ag, branchMessages[idx] ?? [], state)),
        );

        // Deterministic merge strictly in declared parallel.agents order
        const mergedParts: string[] = [];
        for (let i = 0; i < results.length; i += 1) {
          const r = results[i];
          if (!r) {
            continue;
          }
          Object.assign(state.artifacts, r.artifactsUpdate);
          state.stepOutputs[r.agent.name] = r.outputText;
          totalCost += r.estimatedCostUsd;
          totalSavings += r.estimatedSavingsUsd;
          steps.push({
            stepIndex: stepIndex + i,
            agentName: r.agent.name,
            outputText: r.outputText,
            prefixHash: r.prefixHash,
            estimatedCostUsd: r.estimatedCostUsd,
            estimatedSavingsUsd: r.estimatedSavingsUsd,
            rootPrefixPreserved: r.rootPrefixPreserved,
            latencyMs: r.latencyMs,
          });
          mergedParts.push(`[${r.agent.name}]: ${r.outputText}`);
        }

        const mergedOutput = mergedParts.join("\n");
        state.stepOutputs[parallel.name] = mergedOutput;
        finalOutput = mergedOutput;
        history.push({ role: "assistant", content: mergedOutput });
        currentTask = mergedOutput;
        currentName =
          typeof parallel.nextAgent === "function"
            ? parallel.nextAgent(mergedOutput, state)
            : (parallel.nextAgent ?? null);
        stepIndex += results.length;
        continue;
      }

      const agent = this.agents.get(currentName);
      if (!agent) {
        throw new Error(`flow routed to unknown node '${currentName}'`);
      }
      const msgs = this.buildMessages(history, agent, currentTask);
      const r = await this.executeAgent(agent, msgs, state);
      Object.assign(state.artifacts, r.artifactsUpdate);
      state.stepOutputs[agent.name] = r.outputText;
      totalCost += r.estimatedCostUsd;
      totalSavings += r.estimatedSavingsUsd;
      steps.push({
        stepIndex,
        agentName: agent.name,
        outputText: r.outputText,
        prefixHash: r.prefixHash,
        estimatedCostUsd: r.estimatedCostUsd,
        estimatedSavingsUsd: r.estimatedSavingsUsd,
        rootPrefixPreserved: r.rootPrefixPreserved,
        latencyMs: r.latencyMs,
      });
      finalOutput = r.outputText;
      history.push({ role: "assistant", content: `[${agent.name}]: ${r.outputText}` });
      currentTask = r.outputText;
      currentName =
        typeof agent.nextAgent === "function"
          ? agent.nextAgent(r.outputText, state)
          : (agent.nextAgent ?? null);
      stepIndex += 1;
    }

    return {
      finalOutput,
      steps,
      artifacts: state.artifacts,
      totalEstimatedCostUsd: totalCost,
      totalEstimatedSavingsUsd: totalSavings,
      allRootPrefixesPreserved: steps.every((s) => s.rootPrefixPreserved),
      haltedByBudget,
      budgetReason,
    };
  }
}
