"""Current-head native NPU cache copies compared with eager CPU reference."""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import torch
import torch_npu
from vllm_omni.core.prefix_cache.manager import OmniPrefixCacheManager
from vllm_omni.core.prefix_cache.interface import PrefixCacheConfig
from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniV2RunnerMixin

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ['REVIEW_SOURCE']).resolve()
assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), 'Use npu run'
assert Path(inspect.getfile(OmniPrefixCacheManager)).resolve().is_relative_to(SOURCE)
assert not subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain'])
torch.npu.set_device(0)
spec = importlib.util.spec_from_file_location('cache_helpers', SOURCE / 'tests/core/test_prefix_cache.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
helpers.DTYPE = torch.bfloat16
config = PrefixCacheConfig(num_blocks=16, block_size=4)
native = NPUOmniV2RunnerMixin._new_prefix_cache_manager(object(), config)
reference = OmniPrefixCacheManager(config, eager=True)
native_view, reference_view = helpers.FakeView(), helpers.FakeView()
checks = {}
live_hidden = None
original_save = native.save_outputs

def npu_save(hidden, *args, **kwargs):
    global live_hidden
    live_hidden = hidden.to('npu')
    return original_save(live_hidden, *args, **kwargs)

native.save_outputs = npu_save

def equal_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and torch.equal(actual, expected)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal_tree(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(equal_tree(a, b) for a, b in zip(actual, expected))
    return actual == expected

def compare(name, actual, expected):
    checks[name + '_hidden_matches_eager'] = equal_tree(actual.hidden_states, expected.hidden_states)
    checks[name + '_multimodal_matches_eager'] = equal_tree(actual.mm_outputs, expected.mm_outputs)
    assert all(checks.values()), checks

record = {
    'head': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
    'dtype': 'bfloat16',
    'device': torch.npu.get_device_name(0),
    'copy_stream': type(native._controller._copy_stream).__module__ + '.' + type(native._controller._copy_stream).__name__,
    'checks': checks,
    'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
}
try:
    assert not native._controller._eager
    values = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8) / 8
    live = values.to('npu')
    constant = torch.full((1, 1, 8), 3., device='npu', dtype=torch.bfloat16)
    sid = helpers.run_step(native, native_view, {'a': ([0, 1], 0, 8)}, mm={'feature': live, 'embed.tts_bos': [constant]})
    eager_sid = helpers.run_step(reference, reference_view, {'a': ([0, 1], 0, 8)}, mm={'feature': values, 'embed.tts_bos': [torch.full((1, 1, 8), 3., dtype=torch.bfloat16)]})
    # A subsequent device write reuses live forward buffers before host reads.
    live.fill_(99)
    constant.fill_(99)
    live_hidden.fill_(99)
    compare('miss_after_buffer_overwrite', native.materialize(sid, ['a']), reference.materialize(eager_sid, ['a']))

    # Keep the same feature allocation, reuse its first two rows for the tail.
    tail = live[:2]
    tail.fill_(7)
    kwargs = dict(new_hits={'b': 8}, finished=['a'])
    sid = helpers.run_step(native, native_view, {'b': ([0, 1, 2], 8, 2)}, mm={'feature': tail}, **kwargs)
    eager_sid = helpers.run_step(reference, reference_view, {'b': ([0, 1, 2], 8, 2)}, mm={'feature': torch.full((2, 8), 7., dtype=torch.bfloat16)}, **kwargs)
    tail.fill_(99)
    live_hidden.fill_(99)
    compare('shared_prefix_hit_after_buffer_reuse', native.materialize(sid, ['b']), reference.materialize(eager_sid, ['b']))

    previous = 'b'
    for repeat in range(12):
        request = f'reuse-{repeat}'
        live.fill_(float(repeat))
        sid = helpers.run_step(native, native_view, {request: ([0, 1], 0, 8)}, finished=[previous], mm={'feature': live})
        eager_sid = helpers.run_step(reference, reference_view, {request: ([0, 1], 0, 8)}, finished=[previous], mm={'feature': torch.full((8, 8), float(repeat), dtype=torch.bfloat16)})
        live.fill_(99)
        live_hidden.fill_(99)
        if repeat % 3:
            compare(f'staging_reuse_{repeat}', native.materialize(sid, [request]), reference.materialize(eager_sid, [request]))
        else:
            native.discard_step(sid)
            reference.discard_step(eager_sid)
        previous = request
    checks['twelve_staging_reuses_including_four_discards'] = True
finally:
    native.shutdown()
    reference.shutdown()
checks['clean_shutdown'] = True
record['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
record['source_hashes'] = {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE / 'vllm_omni/core/prefix_cache/manager.py', SOURCE / 'vllm_omni/core/prefix_cache/controller.py']}
(ROOT / 'cache-result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2), flush=True)
