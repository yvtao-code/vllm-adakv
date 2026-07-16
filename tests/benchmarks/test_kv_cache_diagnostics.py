# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_module():
    repository_root = Path(__file__).resolve().parents[2]
    module_path = repository_root / "vllm/v1/core/kv_cache_diagnostics.py"
    spec = importlib.util.spec_from_file_location(
        "kv_cache_diagnostics_under_test", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


diagnostics_module = _load_module()
KVCacheDiagnostics = diagnostics_module.KVCacheDiagnostics
EVENT_FIELDS = diagnostics_module.EVENT_FIELDS


def _load_block_pool_module():
    class Block:
        def __init__(self, block_id):
            self.block_id = block_id
            self.ref_cnt = 0
            self.block_hash = None
            self.type_info = "default"
            self.last_accessed = float(block_id)
            self.is_null = False

        def reset_hash(self):
            self.block_hash = None

    class Queue:
        def __init__(self, blocks, *_args, **_kwargs):
            self.blocks = list(blocks)
            self.num_free_blocks = len(self.blocks)

        def popleft(self):
            self.num_free_blocks -= 1
            return self.blocks.pop(0)

        def popleft_n(self, count, **_kwargs):
            selected = self.blocks[:count]
            self.blocks = self.blocks[count:]
            self.num_free_blocks -= count
            return selected

        def remove(self, block):
            self.blocks.remove(block)
            self.num_free_blocks -= 1

        def append_n(self, blocks):
            self.blocks.extend(blocks)
            self.num_free_blocks += len(blocks)

    class Event:
        def __init__(self, **kwargs):
            self.values = kwargs

    class Logger:
        def info(self, *_args, **_kwargs):
            pass

        def warning(self, *_args, **_kwargs):
            pass

    package_names = (
        "vllm",
        "vllm.distributed",
        "vllm.v1",
        "vllm.v1.core",
    )
    stubs = {name: types.ModuleType(name) for name in package_names}
    for module in stubs.values():
        module.__path__ = []
    kv_events = types.ModuleType("vllm.distributed.kv_events")
    kv_events.MEDIUM_GPU = "gpu"
    kv_events.AllBlocksCleared = Event
    kv_events.BlockRemoved = Event
    kv_events.BlockStored = Event
    kv_events.KVCacheEvent = Event
    logger = types.ModuleType("vllm.logger")
    logger.init_logger = lambda _name: Logger()
    cache_utils = types.ModuleType("vllm.v1.core.kv_cache_utils")
    cache_utils.BlockHash = bytes
    cache_utils.BlockHashWithGroupId = bytes
    cache_utils.ExternalBlockHash = bytes
    cache_utils.FreeKVCacheBlockQueue = Queue
    cache_utils.WAFreeQueue = Queue
    cache_utils.KVCacheBlock = Block
    cache_utils.get_block_hash = lambda value: value[:-4]
    cache_utils.make_block_hash_with_group_id = lambda value, group: (
        value + group.to_bytes(4, "big")
    )
    cache_utils.maybe_convert_block_hash = lambda value: value
    adaptive_profile = types.ModuleType("vllm.v1.core.adaptive_wa_profile")
    adaptive_profile.AdaptiveWAProfile = object
    request = types.ModuleType("vllm.v1.request")
    request.Request = object
    stubs.update(
        {
            "vllm.distributed.kv_events": kv_events,
            "vllm.logger": logger,
            "vllm.v1.core.kv_cache_utils": cache_utils,
            "vllm.v1.core.kv_cache_diagnostics": diagnostics_module,
            "vllm.v1.core.adaptive_wa_profile": adaptive_profile,
            "vllm.v1.request": request,
        }
    )
    repository_root = Path(__file__).resolve().parents[2]
    module_path = repository_root / "vllm/v1/core/block_pool.py"
    module_name = "block_pool_diagnostics_integration_test"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module


block_pool_module = _load_block_pool_module()


def _actual_victims(*, enabled: bool, path: Path, wa: bool) -> list[int]:
    environment = {
        "VLLM_KV_DIAGNOSTICS_ENABLED": "1" if enabled else "0",
        "VLLM_KV_DIAGNOSTICS_PATH": str(path),
        "VLLM_KV_DIAGNOSTICS_EXPERIMENT_ID": "integration-test",
        "VLLM_KV_DIAGNOSTICS_POLICY": "WA" if wa else "LRU",
    }
    with patch.dict(os.environ, environment, clear=True):
        pool = block_pool_module.BlockPool(
            num_gpu_blocks=5,
            enable_caching=True,
            wa_offline_param_path="TEST" if wa else None,
        )
        for block_id in (1, 2, 3):
            block = pool.blocks[block_id]
            block_hash = bytes([block_id]) + (0).to_bytes(4, "big")
            block.block_hash = block_hash
            block.type_info = "chat"
            pool.cached_block_hash_to_block.insert(block_hash, block)
        return [block.block_id for block in pool.get_new_blocks(2, type_info="chat")]


class KVCacheDiagnosticsTests(unittest.TestCase):
    def test_disabled_does_not_create_file_or_change_victim_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disabled.jsonl"
            self.assertEqual(
                _actual_victims(enabled=False, path=path, wa=False), [1, 2]
            )
            self.assertEqual(_actual_victims(enabled=False, path=path, wa=True), [1, 2])
            self.assertFalse(path.exists())

    def test_enabled_does_not_change_selected_victim_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enabled.jsonl"
            lru_victims = _actual_victims(enabled=True, path=path, wa=False)
            wa_path = Path(directory) / "enabled-wa.jsonl"
            wa_victims = _actual_victims(enabled=True, path=wa_path, wa=True)
            self.assertEqual(lru_victims, [1, 2])
            self.assertEqual(wa_victims, [1, 2])
            lru_events = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            wa_events = [
                json.loads(line)
                for line in wa_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([event["block_id"] for event in lru_events], [1, 2])
            self.assertEqual([event["block_id"] for event in wa_events], [1, 2])

    def test_jsonl_schema_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            recorder = KVCacheDiagnostics(
                enabled=True,
                path=path,
                policy="LRU",
                experiment_id="schema-test",
            )
            recorder.record_eviction(
                block_id=3,
                block_hash=b"hash",
                workload="chat_1",
                last_accessed=1.25,
                timestamp=5.0,
            )
            event = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(tuple(event), EVENT_FIELDS)
            self.assertEqual(event["event_type"], "eviction")
            self.assertEqual(event["block_hash"], b"hash".hex())

    def test_enabled_without_eviction_is_valid_empty_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            KVCacheDiagnostics(
                enabled=True,
                path=path,
                policy="LRU",
                experiment_id="empty-test",
            )
            self.assertTrue(path.exists())
            self.assertEqual(path.read_text(encoding="utf-8"), "")

    def test_reuse_delay_uses_complete_observed_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reuse.jsonl"
            recorder = KVCacheDiagnostics(
                enabled=True,
                path=path,
                policy="WA-Fresh",
                experiment_id="reuse-test",
            )
            recorder.record_eviction(
                block_id=7,
                block_hash=b"same-hash",
                workload="code_2",
                last_accessed=90.0,
                timestamp=100.0,
            )
            recorder.record_hash_lookup(b"same-hash", timestamp=137.25)
            events = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(events), 2)
            reuse = events[1]
            self.assertEqual(reuse["event_type"], "reuse_after_eviction")
            self.assertEqual(reuse["eviction_timestamp"], 100.0)
            self.assertEqual(reuse["reuse_timestamp"], 137.25)
            self.assertEqual(reuse["reuse_delay_seconds"], 37.25)


if __name__ == "__main__":
    unittest.main()
