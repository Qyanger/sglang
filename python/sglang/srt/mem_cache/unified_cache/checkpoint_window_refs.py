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

    def __init__(self, window: int):
        self.window = window
        self.refs: dict[UnifiedTreeNode, int] = {}
        # Only windows ending their backward walk inside an edge need extra
        # information on split. The offset is measured from the suffix end.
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

    def victim(self, oldest: UnifiedTreeNode, lru: UnifiedLRUList) -> UnifiedTreeNode:
        node = oldest
        while node in self.refs:
            node = lru.get_prev_no_lock(node)
            if node is None:
                return oldest
        return node
