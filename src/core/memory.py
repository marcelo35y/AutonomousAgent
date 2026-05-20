"""Shared memory and state store for inter-agent communication.

This module provides a thread-safe shared memory system that agents use to
store and retrieve intermediate results, workflow variables, and execution
state. It supports namespacing, versioning, and change notifications.
"""
from __future__ import annotations

import asyncio
import copy
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class MemoryEntry:
    """A single entry in the shared memory store.

    Attributes:
        key: The unique key for this entry within its namespace.
        value: The stored value (any serializable Python object).
        created_at: Unix timestamp when the entry was created.
        updated_at: Unix timestamp of the last update.
        version: Monotonically increasing version counter for this key.
        ttl: Time-to-live in seconds (0 means no expiration).
        metadata: Additional metadata about this entry.
    """

    key: str
    value: Any
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    version: int = 1
    ttl: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if this entry has exceeded its time-to-live.

        Returns:
            True if the entry has a TTL set and it has expired.
        """
        if self.ttl <= 0:
            return False
        return (time.time() - self.updated_at) > self.ttl


class SharedMemory:
    """Thread-safe shared memory store for inter-agent data exchange.

    Provides namespaced key-value storage with versioning, TTL-based
    expiration, change subscriptions, and atomic transactions.

    Attributes:
        _store: Nested dictionary of namespace -> key -> MemoryEntry.
        _lock: asyncio Lock for thread-safe operations.
        _subscribers: Dictionary of key patterns to callback lists.
        _history: Change history for audit and rollback support.
    """

    def __init__(self) -> None:
        """Initialize the shared memory store."""
        self._store: dict[str, dict[str, MemoryEntry]] = defaultdict(dict)
        self._lock = asyncio.Lock()
        self._subscribers: dict[str, list[Callable]] = defaultdict(list)
        self._history: list[dict[str, Any]] = []

    async def get(self, key: str, namespace: str = "default") -> Optional[Any]:
        """Retrieve a value from shared memory.

        Args:
            key: The key to look up.
            namespace: The namespace to search in.

        Returns:
            The stored value, or None if the key doesn't exist or is expired.
        """
        async with self._lock:
            entry = self._store.get(namespace, {}).get(key)
            if entry is None:
                return None
            if entry.is_expired:
                del self._store[namespace][key]
                return None
            return copy.deepcopy(entry.value)

    async def set(
        self,
        key: str,
        value: Any,
        namespace: str = "default",
        ttl: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        """Store a value in shared memory.

        Args:
            key: The key to store under.
            value: The value to store.
            namespace: The namespace to store in.
            ttl: Time-to-live in seconds (0 = no expiration).
            metadata: Optional metadata about this entry.

        Returns:
            The version number of the stored entry.
        """
        async with self._lock:
            existing = self._store[namespace].get(key)
            version = (existing.version + 1) if existing else 1

            entry = MemoryEntry(
                key=key,
                value=copy.deepcopy(value),
                version=version,
                ttl=ttl,
                metadata=metadata or {},
            )
            self._store[namespace][key] = entry

            self._history.append({
                "action": "set",
                "namespace": namespace,
                "key": key,
                "version": version,
                "timestamp": time.time(),
            })

            await self._notify_subscribers(namespace, key, value)
            return version

    async def delete(self, key: str, namespace: str = "default") -> bool:
        """Delete a key from shared memory.

        Args:
            key: The key to delete.
            namespace: The namespace containing the key.

        Returns:
            True if the key existed and was deleted, False otherwise.
        """
        async with self._lock:
            if key in self._store.get(namespace, {}):
                del self._store[namespace][key]
                self._history.append({
                    "action": "delete",
                    "namespace": namespace,
                    "key": key,
                    "timestamp": time.time(),
                })
                return True
            return False

    async def exists(self, key: str, namespace: str = "default") -> bool:
        """Check if a key exists in shared memory.

        Args:
            key: The key to check.
            namespace: The namespace to search in.

        Returns:
            True if the key exists and is not expired.
        """
        value = await self.get(key, namespace)
        return value is not None

    async def keys(self, namespace: str = "default") -> list[str]:
        """List all keys in a namespace.

        Args:
            namespace: The namespace to list keys from.

        Returns:
            List of key strings in the namespace.
        """
        async with self._lock:
            self._cleanup_expired(namespace)
            return list(self._store.get(namespace, {}).keys())

    async def get_namespace_snapshot(self, namespace: str = "default") -> dict[str, Any]:
        """Get a snapshot of all data in a namespace.

        Args:
            namespace: The namespace to snapshot.

        Returns:
            Dictionary mapping keys to their current values.
        """
        async with self._lock:
            self._cleanup_expired(namespace)
            return {
                k: copy.deepcopy(v.value)
                for k, v in self._store.get(namespace, {}).items()
            }

    async def subscribe(self, pattern: str, callback: Callable) -> None:
        """Subscribe to changes matching a key pattern.

        Args:
            pattern: Key pattern to match (supports '*' wildcard).
            callback: Async function to call when a matching key changes.
        """
        self._subscribers[pattern].append(callback)

    async def clear_namespace(self, namespace: str) -> int:
        """Clear all entries in a namespace.

        Args:
            namespace: The namespace to clear.

        Returns:
            Number of entries that were cleared.
        """
        async with self._lock:
            count = len(self._store.get(namespace, {}))
            self._store[namespace] = {}
            return count

    def get_version(self, key: str, namespace: str = "default") -> int:
        """Get the current version number of a key.

        Args:
            key: The key to check.
            namespace: The namespace containing the key.

        Returns:
            The version number, or 0 if the key doesn't exist.
        """
        entry = self._store.get(namespace, {}).get(key)
        return entry.version if entry else 0

    def get_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent change history.

        Args:
            limit: Maximum number of history entries to return.

        Returns:
            List of recent change records, most recent first.
        """
        return list(reversed(self._history[-limit:]))

    def _cleanup_expired(self, namespace: str) -> None:
        """Remove expired entries from a namespace.

        Args:
            namespace: The namespace to clean up.
        """
        if namespace not in self._store:
            return
        expired_keys = [
            k for k, v in self._store[namespace].items() if v.is_expired
        ]
        for k in expired_keys:
            del self._store[namespace][k]

    async def _notify_subscribers(self, namespace: str, key: str, value: Any) -> None:
        """Notify subscribers of a key change.

        Args:
            namespace: The namespace of the changed key.
            key: The changed key.
            value: The new value.
        """
        full_key = f"{namespace}:{key}"
        for pattern, callbacks in self._subscribers.items():
            if self._matches_pattern(full_key, pattern):
                for cb in callbacks:
                    try:
                        if asyncio.iscoroutinefunction(cb):
                            await cb(namespace, key, value)
                        else:
                            cb(namespace, key, value)
                    except Exception:
                        pass

    @staticmethod
    def _matches_pattern(key: str, pattern: str) -> bool:
        """Check if a key matches a pattern with wildcard support.

        Args:
            key: The key to test.
            pattern: The pattern with optional '*' wildcards.

        Returns:
            True if the key matches the pattern.
        """
        if "*" not in pattern:
            return key == pattern
        parts = pattern.split("*")
        if not key.startswith(parts[0]):
            return False
        remaining = key[len(parts[0]):]
        for part in parts[1:]:
            idx = remaining.find(part)
            if idx == -1:
                return False
            remaining = remaining[idx + len(part):]
        return True
