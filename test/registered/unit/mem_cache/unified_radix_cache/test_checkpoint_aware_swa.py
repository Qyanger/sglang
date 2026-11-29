import unittest
from array import array
from dataclasses import replace

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.checkpoint_window_refs import (
    CheckpointWindowRefs,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType as CT
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedLRUList,
    UnifiedTreeNode,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import UnifiedRadixCacheCoreFixtures
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, match_prefix
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=3, stage="base-b", runner_config="1-gpu-small")


class TestCheckpointWindowRefs(CustomTestCase):
    slots = (CT.FULL, CT.SWA, CT.MAMBA)

    def edge(self, parent, length):
        node = UnifiedTreeNode(self.slots)
        node.parent = parent
        node.key = RadixKey(array("q", range(length)))
        return node

    def test_shared_partial_edge_split_and_removal(self):
        root = self.edge(None, 0)
        trunk = self.edge(root, 10)
        short = self.edge(trunk, 2)
        long = self.edge(trunk, 4)
        refs = CheckpointWindowRefs(8, 1)
        refs.update(short, 1)
        refs.update(long, 1)
        # Both windows use the last four tokens of the trunk. Only the
        # shorter branch reaches two more tokens into the new prefix.
        prefix = self.edge(root, 6)
        trunk.parent = prefix
        trunk.key = trunk.key[6:]
        refs.split(prefix, trunk)
        self.assertEqual(refs.refs, {prefix: 1, trunk: 2, short: 1, long: 1})
        refs.update(short, -1)
        self.assertEqual(refs.refs, {trunk: 1, long: 1})
        refs.update(long, -1)
        self.assertFalse(refs.refs)
        self.assertFalse(refs.partial)

    def test_all_covered_falls_back_to_oldest_unlocked(self):
        root = self.edge(None, 0)
        nodes = [self.edge(root, 64) for _ in range(3)]
        lru = UnifiedLRUList(CT.SWA, self.slots)
        refs = CheckpointWindowRefs(64, 64)
        for node in nodes:
            lru.insert_mru(node)
            refs.update(node, 1)
        nodes[0].component_data[CT.SWA].lock_ref = 1
        oldest = lru.get_lru_no_lock()
        self.assertIs(oldest, nodes[1])
        self.assertEqual(refs.victim(oldest, lru), (oldest, 0))
        refs.update(nodes[2], -1)
        self.assertEqual(refs.victim(oldest, lru), (nodes[2], 0))
        self.assertIs(lru.get_lru_no_lock(), oldest)

    def test_union_of_windows_keeps_any_partially_used_page(self):
        root = self.edge(None, 0)
        trunk = self.edge(root, 256)
        lru = UnifiedLRUList(CT.SWA, self.slots)
        lru.insert_mru(trunk)
        refs = CheckpointWindowRefs(256, 64)
        # The two windows use the last 65 and 64 tokens. Two whole pages
        # are free until the longer window disappears, then three are free.
        longer = self.edge(trunk, 191)
        shorter = self.edge(trunk, 192)
        refs.update(longer, 1)
        refs.update(shorter, 1)
        self.assertEqual(refs.victim(trunk, lru), (trunk, 128))
        refs.update(trunk, 1)
        self.assertEqual(refs.victim(trunk, lru), (trunk, 0))
        refs.update(trunk, -1)
        refs.update(longer, -1)
        self.assertEqual(refs.victim(trunk, lru), (trunk, 192))


class TestCheckpointAwareSWA(UnifiedRadixCacheCoreFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=64,
        sliding_window_size=128,
        components=(CT.FULL, CT.SWA, CT.MAMBA),
        hybrid_cache_checkpoints_level=2,
        enable_mamba_extra_buffer=True,
        kv_size=2048,
    )

    def test_reclaim_pages_inside_a_partially_covered_edge(self):
        cfg = replace(self.cfg, sliding_window_size=256)
        with envs.SGLANG_ENABLE_CHECKPOINT_AWARE_SWA_EVICTION.override(True):
            cache, alloc, pool = build_fixture(cfg, tree_core_backend="python")
        tokens = list(range(448))
        rows = self._alloc(alloc, len(tokens))
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens[:256])),
                value=rows[:256],
                allow_missing_mamba=True,
            )
        )
        req = self._make_req(pool)
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)),
                value=rows,
                prev_prefix_len=256,
                mamba_value=req.kv.mamba_pool_idx.unsqueeze(0),
            )
        )
        # Initially the first four SWA pages belong to a single radix edge.
        # The checkpoint at 448 needs [192,448), including just its last page.
        trunk = next(iter(cache.tree_core.root_node.children.values()))
        self.assertEqual(len(trunk.key), 256)
        mapping = alloc.full_to_swa_index_mapping
        original = mapping[rows].clone()
        self.assertTrue(bool((original > 0).all()))
        slot = cache.window_sub_pool_of_slot(CT.SWA)
        before = alloc.swa_available_size()
        released = 0
        for demand in (1, 128):
            result = cache.evict(EvictParams(window_num_tokens={slot: demand}))
            freed = 64 if demand == 1 else 128
            released += freed
            self.assertEqual(result.window_num_tokens_evicted[slot], freed)
            self.assertEqual(result.num_tokens_evicted, 0)
            self.assertEqual(alloc.swa_available_size(), before + released)
            self.assertTrue(bool((mapping[rows[:released]] == 0).all()))
            torch.testing.assert_close(mapping[rows[released:]], original[released:])
            hit = match_prefix(cache, tokens)
            self.assertEqual(hit.full_kv_hit_length, 448)
            self.assertEqual(hit.device_prefix_len, 448)
            cache.sanity_check()

    def test_historical_fork_survives_two_pages_of_pressure(self):
        with envs.SGLANG_ENABLE_CHECKPOINT_AWARE_SWA_EVICTION.override(True):
            cache, alloc, pool = build_fixture(self.cfg, tree_core_backend="python")

        def request(prompt, output):
            return self._make_inflight_req(
                cache, alloc, pool, prompt, output, allocated=True
            )[0]

        def checkpoint(req, end):
            req.kv.mamba_last_track_seqlen = end
            cache.checkpoint(req, up_to=end)
            return req.last_node

        def finish(req, end=None):
            if end is not None:
                req.kv.mamba_last_track_seqlen = end
            req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
            release_kv_cache(req, cache, checkpoint=True)

        shared = list(range(192))
        answer = list(range(1000, 1256))
        first = request(shared, answer)
        checkpoint(first, 64)
        checkpoint(first, 128)
        fork = checkpoint(first, 192)
        finish(first, 448)
        sibling = request(shared + list(range(2000, 2256)), [9000])
        checkpoint(sibling, 192)
        checkpoint(sibling, 448)
        finish(sibling)
        self.assertEqual(
            match_prefix(cache, shared + answer + [8100]).device_prefix_len, 448
        )

        background = request(list(range(3000, 3448)), [9500])
        for end in (64, 192, 320, 448):
            checkpoint(background, end)
        finish(background)
        slot = cache.window_sub_pool_of_slot(CT.SWA)
        freed = cache.evict(EvictParams(window_num_tokens={slot: 128}))
        self.assertEqual(freed.window_num_tokens_evicted[slot], 128)
        self.assertEqual(freed.num_tokens_evicted, 0)
        self.assertIsNotNone(cache.tree_core.get_component_device_value(fork, CT.MAMBA))
        hit = match_prefix(cache, shared + [9999])
        self.assertEqual(hit.full_kv_hit_length, 192)
        self.assertEqual(hit.device_prefix_len, 192)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
