from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedLRUList,
        UnifiedTreeNode,
    )


class CheckpointWindowRefs:
    """Count resident state windows that intersect each radix edge."""

    def __init__(self, window: int, page_size: int):
        self.window = window
        self.page_size = page_size
        self.refs: dict[UnifiedTreeNode, int] = {}
        # For windows starting inside an edge, keep their covered suffix
        # lengths. This identifies free pages and preserves coverage on split.
        self.partial: dict[UnifiedTreeNode, Counter[int]] = {}

    def update(self, node: UnifiedTreeNode, delta: int) -> None:
        remaining = self.window
        while node.parent is not None and remaining > 0:
            count = self.refs.get(node, 0) + delta
            assert count >= 0
            if count:
                self.refs[node] = count
            else:
                del self.refs[node]
            length = len(node.key)
            if remaining < length:
                if node not in self.partial:
                    self.partial[node] = Counter()
                stops = self.partial[node]
                stops[remaining] += delta
                assert stops[remaining] >= 0
                if not stops[remaining]:
                    del stops[remaining]
                if not stops:
                    del self.partial[node]
            remaining -= length
            node = node.parent

    def split(self, prefix: UnifiedTreeNode, suffix: UnifiedTreeNode) -> None:
        count = self.refs.get(suffix, 0)
        if not count:
            return
        length = len(suffix.key)
        stops = self.partial.get(suffix)
        if stops:
            prefix_stops = Counter()
            for offset, num in list(stops.items()):
                if offset <= length:
                    count -= num
                if offset >= length:
                    del stops[offset]
                if offset > length:
                    prefix_stops[offset - length] = num
            if prefix_stops:
                self.partial[prefix] = prefix_stops
            if not stops:
                del self.partial[suffix]
        if count:
            self.refs[prefix] = count

    def victim(
        self, oldest: UnifiedTreeNode, lru: UnifiedLRUList
    ) -> tuple[UnifiedTreeNode, int]:
        """Return a candidate and the prefix to isolate, or zero for the whole edge."""
        node = oldest
        while node in self.refs:
            stops = self.partial.get(node)
            # Each intersection is a suffix. A single full-edge reference
            # covers every page; otherwise the longest suffix covers the union.
            if stops and stops.total() == self.refs[node]:
                free_prefix = len(node.key) - max(stops)
                free_prefix -= free_prefix % self.page_size
                if free_prefix:
                    return node, free_prefix
            node = lru.get_prev_no_lock(node)
            if node is None:
                return oldest, 0
        return node, 0
