"""ctxir-mesh: Distributed Multi-Region KV-Affinity Router & GPU Autoscaling Controller.

Layer 3 infrastructure primitive for multi-cluster vLLM / SGLang / Ollama inference
fleets, powered by `ctxir-core`'s BLAKE3 Rendezvous (HRW) hashing:
  - Deterministic prefix-sticky routing preferring local regions while gracefully
    shedding load to the next HRW replica when a node saturates concurrency or KV RAM.
  - TTL-bounded hot-prefix residency tracking per GPU node.
  - Kubernetes HPA / KEDA autoscaling recommendations (`scale_up` / `scale_down` / `hold`)
    and Prometheus exposition (`to_prometheus_metrics()`).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from ctxir._core import rank_replicas_hrw


@dataclass
class MeshNode:
    """Live telemetry state of one inference replica in a `ctxir-mesh` GPU fleet."""

    node_id: str
    url: str
    region: str = "default"
    gpu_pool: str = "default"
    healthy: bool = True
    in_flight: int = 0
    max_concurrency: int = 64
    kv_cache_utilization: float = 0.0

    def is_saturated(self, max_utilization: float = 0.90) -> bool:
        return self.in_flight >= self.max_concurrency or self.kv_cache_utilization >= max_utilization


@dataclass(frozen=True)
class MeshRouteDecision:
    """Routing decision returned by [`MeshClusterRouter.route`]."""

    node_id: str
    url: str
    region: str
    hrw_rank: int
    spilled_over: bool
    region_matched: bool
    prefix_warm_on_node: bool
    reason: str


@dataclass(frozen=True)
class MeshScalingAdvice:
    """Kubernetes HPA / KEDA autoscaling recommendation from [`MeshClusterRouter.evaluate_scaling`]."""

    action: str  # "scale_up" | "scale_down" | "hold"
    current_healthy_replicas: int
    desired_replicas: int
    avg_kv_utilization: float
    avg_concurrency_ratio: float
    hot_prefix_count: int
    reason: str


class MeshClusterRouter:
    """Thread-safe region-aware, load-shedding BLAKE3 HRW KV-affinity router."""

    def __init__(self, *, prefix_ttl_seconds: float = 300.0) -> None:
        self.prefix_ttl_seconds = max(1.0, prefix_ttl_seconds)
        self._lock = threading.Lock()
        self._nodes: dict[str, MeshNode] = {}
        # prefix_hash -> (node_id, last_seen_epoch)
        self._hot_prefixes: dict[str, tuple[str, float]] = {}

    def register_node(self, node: MeshNode) -> MeshClusterRouter:
        with self._lock:
            self._nodes[node.node_id] = node
        return self

    def remove_node(self, node_id: str) -> None:
        with self._lock:
            self._nodes.pop(node_id, None)

    def update_node_load(
        self,
        node_id: str,
        *,
        healthy: bool | None = None,
        in_flight: int | None = None,
        kv_cache_utilization: float | None = None,
    ) -> None:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                raise KeyError(f"unknown mesh node `{node_id}`")
            if healthy is not None:
                node.healthy = healthy
            if in_flight is not None:
                node.in_flight = max(0, in_flight)
            if kv_cache_utilization is not None:
                node.kv_cache_utilization = max(0.0, min(1.0, kv_cache_utilization))

    def _prune_expired_prefixes_locked(self, now: float) -> None:
        cutoff = now - self.prefix_ttl_seconds
        expired = [k for k, (_, ts) in self._hot_prefixes.items() if ts < cutoff]
        for k in expired:
            del self._hot_prefixes[k]

    def route(
        self,
        prefix_hash: str,
        *,
        preferred_region: str | None = None,
        gpu_pool: str | None = None,
        max_utilization: float = 0.90,
    ) -> MeshRouteDecision:
        """Select the highest-affinity non-saturated healthy node for `prefix_hash`."""
        now = time.time()
        with self._lock:
            self._prune_expired_prefixes_locked(now)
            candidates = [
                n
                for n in self._nodes.values()
                if n.healthy and (gpu_pool is None or n.gpu_pool == gpu_pool)
            ]
            if not candidates:
                raise RuntimeError("no healthy mesh nodes available for routing")

            # Region preference: rank preferred-region nodes first, then cross-region fallbacks
            regional = [n for n in candidates if preferred_region and n.region == preferred_region]
            fallback = [n for n in candidates if not (preferred_region and n.region == preferred_region)]

            def _rank_group(group: list[MeshNode]) -> list[MeshNode]:
                if not group:
                    return []
                by_id = {n.node_id: n for n in group}
                ordered_ids = rank_replicas_hrw(prefix_hash, sorted(by_id.keys()))
                return [by_id[nid] for nid in ordered_ids]

            ordered = _rank_group(regional) + _rank_group(fallback)
            warm_entry = self._hot_prefixes.get(prefix_hash)
            warm_node_id = warm_entry[0] if warm_entry is not None else None

            chosen: MeshNode | None = None
            chosen_rank = 0
            spilled = False
            reason = "primary_hrw_affinity"

            for idx, node in enumerate(ordered):
                if not node.is_saturated(max_utilization=max_utilization):
                    chosen = node
                    chosen_rank = idx
                    spilled = idx > 0
                    if spilled:
                        reason = f"spillover_hrw_rank_{idx}"
                    break

            if chosen is None:
                # All healthy nodes saturated — route to least-loaded node to avoid cascading failures
                chosen = min(ordered, key=lambda n: (n.kv_cache_utilization, n.in_flight))
                chosen_rank = ordered.index(chosen)
                spilled = chosen_rank > 0
                reason = "all_nodes_saturated_least_loaded"

            region_matched = preferred_region is None or chosen.region == preferred_region
            prefix_warm = warm_node_id == chosen.node_id
            self._hot_prefixes[prefix_hash] = (chosen.node_id, now)

            return MeshRouteDecision(
                node_id=chosen.node_id,
                url=chosen.url,
                region=chosen.region,
                hrw_rank=chosen_rank,
                spilled_over=spilled,
                region_matched=region_matched,
                prefix_warm_on_node=prefix_warm,
                reason=reason,
            )

    def evaluate_scaling(
        self,
        *,
        scale_up_kv_utilization: float = 0.80,
        scale_down_kv_utilization: float = 0.25,
        scale_up_concurrency_ratio: float = 0.80,
        min_replicas: int = 1,
        max_replicas: int = 16,
    ) -> MeshScalingAdvice:
        """Compute KEDA / HPA autoscaling advice from live fleet KV-cache pressure and concurrency."""
        now = time.time()
        with self._lock:
            self._prune_expired_prefixes_locked(now)
            healthy = [n for n in self._nodes.values() if n.healthy]
            hot_count = len(self._hot_prefixes)

        cur = len(healthy)
        if cur == 0:
            return MeshScalingAdvice(
                action="scale_up",
                current_healthy_replicas=0,
                desired_replicas=max(1, min_replicas),
                avg_kv_utilization=0.0,
                avg_concurrency_ratio=0.0,
                hot_prefix_count=hot_count,
                reason="zero_healthy_replicas",
            )

        avg_kv = sum(n.kv_cache_utilization for n in healthy) / cur
        avg_conc = sum(
            (n.in_flight / n.max_concurrency) if n.max_concurrency > 0 else 1.0 for n in healthy
        ) / cur

        if avg_kv >= scale_up_kv_utilization or avg_conc >= scale_up_concurrency_ratio:
            desired = min(max_replicas, cur + max(1, (cur + 1) // 2))
            if desired > cur:
                return MeshScalingAdvice(
                    action="scale_up",
                    current_healthy_replicas=cur,
                    desired_replicas=desired,
                    avg_kv_utilization=avg_kv,
                    avg_concurrency_ratio=avg_conc,
                    hot_prefix_count=hot_count,
                    reason=(
                        f"kv_util={avg_kv * 100:.1f}% / conc={avg_conc * 100:.1f}% "
                        f"exceeds scale-up threshold"
                    ),
                )

        if avg_kv <= scale_down_kv_utilization and avg_conc <= scale_down_kv_utilization and cur > min_replicas:
            desired = max(min_replicas, cur - 1)
            return MeshScalingAdvice(
                action="scale_down",
                current_healthy_replicas=cur,
                desired_replicas=desired,
                avg_kv_utilization=avg_kv,
                avg_concurrency_ratio=avg_conc,
                hot_prefix_count=hot_count,
                reason=f"fleet underutilized (kv_util={avg_kv * 100:.1f}%, conc={avg_conc * 100:.1f}%)",
            )

        return MeshScalingAdvice(
            action="hold",
            current_healthy_replicas=cur,
            desired_replicas=cur,
            avg_kv_utilization=avg_kv,
            avg_concurrency_ratio=avg_conc,
            hot_prefix_count=hot_count,
            reason="fleet within target KV utilization band",
        )

    def to_prometheus_metrics(self) -> str:
        advice = self.evaluate_scaling()
        with self._lock:
            nodes = list(self._nodes.values())
        lines = [
            "# HELP ctxir_mesh_nodes_healthy Number of healthy GPU nodes in the mesh.",
            "# TYPE ctxir_mesh_nodes_healthy gauge",
            f"ctxir_mesh_nodes_healthy {advice.current_healthy_replicas}",
            "# HELP ctxir_mesh_desired_replicas Recommended target replica count for HPA/KEDA.",
            "# TYPE ctxir_mesh_desired_replicas gauge",
            f"ctxir_mesh_desired_replicas {advice.desired_replicas}",
            "# HELP ctxir_mesh_hot_prefixes Active hot KV prefixes tracked within TTL.",
            "# TYPE ctxir_mesh_hot_prefixes gauge",
            f"ctxir_mesh_hot_prefixes {advice.hot_prefix_count}",
            "# HELP ctxir_mesh_node_kv_utilization Live KV-cache memory utilization per node.",
            "# TYPE ctxir_mesh_node_kv_utilization gauge",
        ]
        for n in nodes:
            lines.append(
                f'ctxir_mesh_node_kv_utilization{{node="{n.node_id}",region="{n.region}",pool="{n.gpu_pool}"}} '
                f"{n.kv_cache_utilization:.4f}"
            )
        return "\n".join(lines) + "\n"
