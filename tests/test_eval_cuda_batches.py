"""CPU-only tests of the CUDA evaluation dispatch boundary."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval_psnr import render_frame_cuda


def test_cuda_ray_batches(monkeypatch):
    frame = dict(intrinsics=dict(width=7, height=5, fx=3, fy=4, cx=3, cy=2),
                 camera_origin=[1, 2, 3], look_at=[1, 2, 4])
    calls = []

    def render(scene, origins, directions, **kwargs):
        assert kwargs["require_cuda"] and not kwargs["use_bvh"]
        assert origins.dtype == directions.dtype == np.float32
        np.testing.assert_array_equal(origins, np.tile([1, 2, 3], (len(directions), 1)))
        calls.append(len(directions))
        return SimpleNamespace(backend="cuda", production_ready=True, color=directions.tolist())

    module = SimpleNamespace(cuda_render_rays=render)
    monkeypatch.setitem(sys.modules, "aura.cuda_renderer", module)
    reference = render_frame_cuda(None, frame)
    assert calls == [35]
    calls.clear()
    assert render_frame_cuda(None, frame, ray_batch=11) == reference
    assert calls == [11, 11, 11, 2]
    with pytest.raises(ValueError, match="positive"):
        render_frame_cuda(None, frame, ray_batch=0)

    def fallback(*args, **kwargs):
        result = render(*args, **kwargs)
        if len(calls) == 2:
            result.backend = "cpu"
        return result

    calls.clear()
    module.cuda_render_rays = fallback
    with pytest.raises(RuntimeError, match="did not run"):
        render_frame_cuda(None, frame, ray_batch=11)
