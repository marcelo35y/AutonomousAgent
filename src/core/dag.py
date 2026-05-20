"""Directed Acyclic Graph (DAG) execution engine.

This module implements the core DAG data structure and execution engine used
to represent and run workflow step dependencies. The DAG ensures topological
ordering, detects cycles, computes critical paths, and supports parallel
execution of independent nodes.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class DAGNode:
    """A node in the execution DAG representing a single task.

    Attributes:
        id: Unique node identifier.
        name: Human-readable node name.
        dependencies: Set of node IDs this node depends on.
        dependents: Set of node IDs that depend on this node.
        data: Arbitrary data associated with this node.
        metadata: Additional metadata for tracking and analysis.
    """

    id: str
    name: str = ""
    dependencies: set[str] = field(default_factory=set)
    dependents: set[str] = field(default_factory=set)
    data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class DAGValidationError(Exception):
    """Raised when the DAG structure is invalid (e.g., contains cycles)."""
    pass


class DAG:
    """Directed Acyclic Graph for workflow execution ordering.

    Manages the dependency graph between workflow steps, provides topological
    sorting, cycle detection, critical path analysis, and supports parallel
    execution of independent nodes.

    Attributes:
        nodes: Dictionary mapping node IDs to DAGNode objects.
        _adjacency: Forward adjacency list (node -> set of dependents).
        _reverse_adjacency: Reverse adjacency list (node -> set of dependencies).
    """

    def __init__(self) -> None:
        """Initialize an empty DAG."""
        self.nodes: dict[str, DAGNode] = {}
        self._adjacency: dict[str, set[str]] = defaultdict(set)
        self._reverse_adjacency: dict[str, set[str]] = defaultdict(set)

    def add_node(self, node_id: str, name: str = "", data: Optional[dict[str, Any]] = None,
                 metadata: Optional[dict[str, Any]] = None) -> DAGNode:
        """Add a node to the DAG.

        Args:
            node_id: Unique identifier for the node.
            name: Human-readable name for the node.
            data: Optional data dictionary to attach to the node.
            metadata: Optional metadata dictionary.

        Returns:
            The created DAGNode object.

        Raises:
            ValueError: If a node with the given ID already exists.
        """
        if node_id in self.nodes:
            raise ValueError(f"Node '{node_id}' already exists in the DAG")
        node = DAGNode(
            id=node_id,
            name=name or node_id,
            data=data or {},
            metadata=metadata or {},
        )
        self.nodes[node_id] = node
        return node

    def add_edge(self, from_id: str, to_id: str) -> None:
        """Add a directed edge indicating dependency.

        This means 'to_id' depends on 'from_id' (from_id must complete before to_id).

        Args:
            from_id: The node that must complete first.
            to_id: The node that depends on from_id.

        Raises:
            ValueError: If either node doesn't exist in the DAG.
        """
        if from_id not in self.nodes:
            raise ValueError(f"Node '{from_id}' not found in DAG")
        if to_id not in self.nodes:
            raise ValueError(f"Node '{to_id}' not found in DAG")
        self._adjacency[from_id].add(to_id)
        self._reverse_adjacency[to_id].add(from_id)
        self.nodes[to_id].dependencies.add(from_id)
        self.nodes[from_id].dependents.add(to_id)

    def has_cycle(self) -> bool:
        """Check whether the DAG contains any cycles.

        Uses Kahn's algorithm (BFS-based topological sort). If not all nodes
        can be processed, a cycle exists.

        Returns:
            True if the DAG contains at least one cycle, False otherwise.
        """
        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        for nid in self.nodes:
            for dep in self._reverse_adjacency[nid]:
                in_degree[nid] += 1

        queue = deque(nid for nid, deg in in_degree.items() if deg == 0)
        visited_count = 0

        while queue:
            node = queue.popleft()
            visited_count += 1
            for neighbor in self._adjacency[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return visited_count != len(self.nodes)

    def topological_sort(self) -> list[str]:
        """Return nodes in topological order (dependencies first).

        Uses Kahn's algorithm for deterministic ordering.

        Returns:
            List of node IDs in topological order.

        Raises:
            DAGValidationError: If the DAG contains a cycle.
        """
        if self.has_cycle():
            raise DAGValidationError("Cannot sort a DAG that contains cycles")

        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        for nid in self.nodes:
            for dep in self._reverse_adjacency[nid]:
                in_degree[nid] += 1

        queue = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        result: list[str] = []

        while queue:
            node = queue.popleft()
            result.append(node)
            neighbors = sorted(self._adjacency[node])
            for neighbor in neighbors:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return result

    def get_roots(self) -> list[str]:
        """Get all root nodes (nodes with no dependencies).

        Returns:
            List of node IDs that have no incoming edges.
        """
        return [nid for nid, node in self.nodes.items() if not node.dependencies]

    def get_leaves(self) -> list[str]:
        """Get all leaf nodes (nodes with no dependents).

        Returns:
            List of node IDs that have no outgoing edges.
        """
        return [nid for nid, node in self.nodes.items() if not node.dependents]

    def get_ready_nodes(self, completed: set[str]) -> list[str]:
        """Get nodes whose dependencies are all satisfied.

        Args:
            completed: Set of node IDs that have already completed.

        Returns:
            List of node IDs ready to execute (all dependencies completed, not yet completed).
        """
        ready = []
        for nid, node in self.nodes.items():
            if nid in completed:
                continue
            if node.dependencies.issubset(completed):
                ready.append(nid)
        return ready

    def compute_critical_path(self, durations: dict[str, float]) -> list[str]:
        """Compute the critical path (longest path) through the DAG.

        The critical path determines the minimum possible execution time
        for the entire workflow.

        Args:
            durations: Dictionary mapping node IDs to their execution durations.

        Returns:
            Ordered list of node IDs forming the critical path.

        Raises:
            DAGValidationError: If the DAG contains a cycle.
        """
        topo_order = self.topological_sort()
        dist: dict[str, float] = {nid: 0.0 for nid in self.nodes}
        predecessor: dict[str, Optional[str]] = {nid: None for nid in self.nodes}

        for nid in topo_order:
            duration = durations.get(nid, 0.0)
            for dependent in self._adjacency[nid]:
                new_dist = dist[nid] + duration
                if new_dist > dist[dependent]:
                    dist[dependent] = new_dist
                    predecessor[dependent] = nid

        # Find the node with maximum distance
        leaf_nodes = self.get_leaves()
        if not leaf_nodes:
            return []

        end_node = max(leaf_nodes, key=lambda n: dist[n] + durations.get(n, 0.0))

        # Reconstruct path
        path = []
        current: Optional[str] = end_node
        while current is not None:
            path.append(current)
            current = predecessor[current]
        path.reverse()
        return path

    def get_execution_layers(self) -> list[list[str]]:
        """Group nodes into parallel execution layers.

        Nodes in the same layer have no dependencies on each other and
        can run concurrently. Layer 0 contains root nodes, layer 1 contains
        nodes that depend only on layer 0 nodes, etc.

        Returns:
            List of layers, where each layer is a list of node IDs.
        """
        topo_order = self.topological_sort()
        layer_map: dict[str, int] = {}

        for nid in topo_order:
            node = self.nodes[nid]
            if not node.dependencies:
                layer_map[nid] = 0
            else:
                max_dep_layer = max(layer_map[dep] for dep in node.dependencies)
                layer_map[nid] = max_dep_layer + 1

        max_layer = max(layer_map.values()) if layer_map else 0
        layers: list[list[str]] = [[] for _ in range(max_layer + 1)]
        for nid, layer in layer_map.items():
            layers[layer].append(nid)

        return layers

    def validate(self) -> list[str]:
        """Validate the DAG structure and return any issues found.

        Returns:
            List of error/warning message strings. Empty if the DAG is valid.
        """
        issues: list[str] = []

        if self.has_cycle():
            issues.append("DAG contains one or more cycles")

        for nid, node in self.nodes.items():
            for dep in node.dependencies:
                if dep not in self.nodes:
                    issues.append(f"Node '{nid}' depends on non-existent node '{dep}'")

        if not self.get_roots():
            issues.append("DAG has no root nodes (all nodes have dependencies)")

        if not self.get_leaves():
            issues.append("DAG has no leaf nodes (all nodes have dependents)")

        return issues

    def __len__(self) -> int:
        """Return the number of nodes in the DAG."""
        return len(self.nodes)

    def __contains__(self, node_id: str) -> bool:
        """Check if a node exists in the DAG."""
        return node_id in self.nodes

    def __repr__(self) -> str:
        """Return a string representation of the DAG."""
        return f"DAG(nodes={len(self.nodes)}, edges={sum(len(s) for s in self._adjacency.values())})"
