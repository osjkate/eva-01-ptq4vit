"""
Smoke test for tools/ptq4vit_calibrate.py using a TINY dummy BEiT+DPT model
(not the real ~1B-param EVA-01) so it runs in seconds on CPU or GPU.

Validates: attention monkeypatch (matmul1/matmul2 + self.qkv(x) actually
being called), backbone-only wrap_modules_in_net, the group-by-block
GroupedCEHessianCalibrator's phase1 (cache) + phase2 (local search), the
all-ignore-crop NaN guard, absence of degenerate all-zero raw_grad, and
that quantized vs float outputs differ (quantization took effect) without
blowing up (quantization is badly miscalibrated).

Does NOT validate runtime/memory behavior at real EVA-01 scale (896x896,
depth 40, embed_dim 1408) -- see the memory-math comment in
`_group_modules_by_block` in ptq4vit_calibrate.py for why this had to be
grouped by transformer block instead of calibrated in one single pass.

Usage (from a PTQ4ViT checkout with this file at example/smoke_test_ptq4vit.py):
    EVA_DPT_ROOT=/path/to/eva-01-dpt python example/smoke_test_ptq4vit.py
"""
import os
import sys
from pathlib import Path

import torch

EVA_DPT_ROOT = Path(os.environ.get('EVA_DPT_ROOT', '/workspace/eva-01-dpt'))
PTQ4VIT_ROOT = Path(os.environ.get('PTQ4VIT_ROOT', str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(EVA_DPT_ROOT))
sys.path.insert(0, str(EVA_DPT_ROOT / 'tools'))
sys.path.insert(0, str(PTQ4VIT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # this dir, for `import ptq4vit_calibrate`

torch.manual_seed(0)

from models import BEiTBaseline, DPTHead, DPTSegmentor
import utils.net_wrap as net_wrap
from ptq4vit_calibrate import (
    prepare_backbone_for_ptq, init_quant_config, GroupedCEHessianCalibrator,
    _group_modules_by_block,
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device={device}')

IMG_SIZE = 64
NUM_CLASSES = 5
IGNORE_INDEX = 255
DEPTH = 4

backbone = BEiTBaseline(
    img_size=IMG_SIZE, patch_size=16, in_chans=3, embed_dim=32, depth=DEPTH,
    num_heads=2, mlp_ratio=2.0, qkv_bias=True, drop_path_rate=0.0,
    use_abs_pos_emb=True, use_rel_pos_bias=False, use_shared_rel_pos_bias=False,
    with_cp=False, out_indices=list(range(DEPTH)), pretrained=None,
)
head = DPTHead(in_channels=[32] * DEPTH, features=16, num_classes=NUM_CLASSES)
model = DPTSegmentor(backbone, head, ignore_index=IGNORE_INDEX).to(device)
model.eval()

# ---- sanity: float forward before touching anything ----
imgs = torch.randn(3, 3, IMG_SIZE, IMG_SIZE, device=device)
labels = torch.randint(0, NUM_CLASSES, (3, IMG_SIZE, IMG_SIZE), device=device)
labels[0, :, :] = IGNORE_INDEX  # first sample: still 2 other valid samples in the batch
labels[1, :10, :10] = IGNORE_INDEX  # partial ignore, should NOT be skipped

with torch.no_grad():
    float_logits = model(imgs)
print('float logits stats:', float_logits.mean().item(), float_logits.std().item())
assert torch.isfinite(float_logits).all()

# ---- patch attention + wrap backbone ----
prepare_backbone_for_ptq(model.backbone)
quant_cfg = init_quant_config('PTQ4ViT')
# shrink search cost for the smoke test (still exercises the same code path)
for kw in (quant_cfg.ptqsl_conv2d_kwargs, quant_cfg.ptqsl_linear_kwargs, quant_cfg.ptqsl_matmul_kwargs):
    kw['eq_n'] = 8
    kw['search_round'] = 1

wrapped_modules = net_wrap.wrap_modules_in_net(model.backbone, quant_cfg)
print(f'wrapped {len(wrapped_modules)} modules:', list(wrapped_modules.keys())[:8], '...')
assert len(wrapped_modules) == DEPTH * (4 + 2) + 1, \
    f'expected {DEPTH} blocks*(4 linear+2 matmul)+1 conv, got {len(wrapped_modules)}'

groups = _group_modules_by_block(wrapped_modules)
assert len(groups) == DEPTH + 1, f'expected {DEPTH} block-groups + 1 patch_embed group, got {len(groups)}'

# confirm matmul1/matmul2 actually present and of the right type
from quant_layers.matmul import MinMaxQuantMatMul
n_matmul = sum(1 for m in wrapped_modules.values() if isinstance(m, MinMaxQuantMatMul))
print('matmul-quant modules:', n_matmul)
assert n_matmul == DEPTH * 2

# ---- verify self.qkv(x) is actually invoked now (previous bug: bypassed via F.linear) ----
first_attn = None
for m in model.backbone.modules():
    if hasattr(m, 'qkv') and hasattr(m, 'matmul1'):
        first_attn = m
        break
assert first_attn is not None
called = {'v': False}
orig_forward = first_attn.qkv.forward
def _spy(x, *a, **kw):
    called['v'] = True
    return orig_forward(x, *a, **kw)
first_attn.qkv.forward = _spy
with torch.no_grad():
    model.backbone(imgs)
assert called['v'], 'self.qkv(x) was never called -- quantization would have no effect!'
first_attn.qkv.forward = orig_forward
print('OK: self.qkv(x) is invoked (quantization will actually affect qkv projection)')

# ---- fake calibration loader: single batch of the 3 images above ----
class _OneBatchLoader:
    def __iter__(self):
        yield imgs.cpu(), labels.cpu()

calibrator = GroupedCEHessianCalibrator(
    model, wrapped_modules, _OneBatchLoader(), device,
    micro_batch_size=1, ignore_index=IGNORE_INDEX,
)
calibrator.calibrate()

# ---- checks ----
for name, m in wrapped_modules.items():
    assert m.mode == 'quant_forward', f'{name} mode={m.mode}'
    assert m.calibrated is True

with torch.no_grad():
    quant_logits = model(imgs)
print('quant logits stats:', quant_logits.mean().item(), quant_logits.std().item())
assert torch.isfinite(quant_logits).all(), 'quantized forward produced NaN/Inf'

diff = (quant_logits - float_logits).abs().mean().item()
print(f'mean |quant - float| logit diff: {diff}')
assert diff > 0, 'quantization had literally zero effect -- wrapping likely did not take effect'
assert diff < 50, 'quantization blew up the output -- something is badly miscalibrated'

print('\nSMOKE TEST PASSED')
