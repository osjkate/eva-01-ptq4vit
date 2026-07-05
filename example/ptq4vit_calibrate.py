"""
PTQ4ViT (https://arxiv.org/abs/2111.12293, https://github.com/hahnyuan/PTQ4ViT)
post-training quantization for the EVA-01 backbone of this DPT segmentor.

Only the backbone (patch_embed conv, qkv/proj/fc1/fc2 linears, Q@K and
attn@V matmuls inside every block) is quantized. The DPT head stays fp32
and is only used, during calibration, to turn backbone features into
per-pixel logits so a real cross-entropy loss (against ADE20k ground-truth
labels) can be backpropagated into the backbone for Hessian-guided interval
search.

-----------------------------------------------------------------------
Why a custom attention forward is needed
-----------------------------------------------------------------------
PTQ4ViT's `net_wrap.wrap_modules_in_net` assumes a timm-style Attention
that calls `self.qkv(x)` directly and does `q @ k.transpose(...)` /
`attn @ v` with the plain `@` operator (which it then monkeypatches with
`matmul1`/`matmul2` submodules -- see PTQ4ViT/utils/models.py).

This repo's BEiT-style `Attention` (models/backbone.py) does neither:
  - `self.qkv` has `bias=False`; the q/v bias is concatenated separately
    and applied via `F.linear(x, self.qkv.weight, qkv_bias)`, bypassing
    `self.qkv.__call__` entirely. Wrapping `self.qkv` with a quantized
    module would therefore silently have *no effect*, since its forward()
    is never invoked.
  - Q@K and attn@V use the raw `@` operator, so there is nothing for
    `wrap_modules_in_net` to find and replace with a quantized matmul.

`prepare_backbone_for_ptq` below patches every `Attention` instance at
runtime (backbone.py itself is untouched) to add `matmul1`/`matmul2`
submodules and call `self.qkv(x)` properly, mirroring exactly what
PTQ4ViT/utils/models.py:attention_forward does for timm ViTs. With all
modules left in "raw" mode this is bit-identical to the original forward.

-----------------------------------------------------------------------
Why calibration hooks one transformer block at a time, not every module
at once, and not one module at a time
-----------------------------------------------------------------------
Upstream's batching_quant_calib loops over every wrapped module and, for
each one, re-runs a full forward+backward pass over the whole calibration
set just to capture that module's raw_input/raw_out/raw_grad via hooks.
Since (with sequential=False) every module stays in "raw" mode during
this entire process, every one of those N re-runs computes the exact same
fp32 forward -- the redundant recompute buys nothing and dominates
runtime for a deep model (measured ~1h40m for a similarly-sized model on
a single-GPU box).

The obvious fix is to hook *every* wrapped module at once and do a single
forward+backward pass over the calibration set, then run each module's
local scale search purely from the cached tensors. That is mathematically
identical to what batching_quant_calib collects per module (nothing is
ever actually quantized during collection either way) but pays for the
network pass exactly once instead of once per module.

That fix does not fit in memory here, though. This backbone runs at
896x896 with patch16, i.e. 3137 tokens per image, so a single (B,H,N,N)
attention matrix is `heads * 3137^2 * 4 bytes` = ~600MB *per image, per
block* for Q@K's raw_out alone, and calibration needs that tensor plus
its raw_grad plus attn@V's raw_input at the same shape (~3 such tensors
per block). Caching that for all 40 blocks at once needs roughly
80GB at num_calib=1 and scales linearly with num_calib (see the
docstring-adjacent comment in `_group_modules_by_block` for the actual
numbers) -- this box has 31GB of RAM total. Caching per module (upstream
behavior) is memory-safe but means 241 redundant network passes.

`GroupedCEHessianCalibrator` splits the difference: it groups the wrapped
modules by transformer block (qkv+proj+fc1+fc2+matmul1+matmul2 = 6
modules per block, plus one group for patch_embed.proj) and does one
forward+backward pass over the calibration set *per group*, discarding
that group's cached tensors before moving to the next. This bounds peak
CPU RAM to roughly one block's worth of activations (~2-16GB depending on
num_calib -- see numbers below) while cutting network passes from 241
down to 41.

-----------------------------------------------------------------------
Why cross-entropy against real labels (not PTQ4ViT's default KL self-distillation)
-----------------------------------------------------------------------
PTQ4ViT's own HessianQuantCalibrator computes a *self-distillation* loss:
KL divergence between the (still fully fp32) model's current output and
its own cached fp32 prediction from before calibration started. Because
of the "always raw during collection" property above, that KL loss's
`input` is bit-identical to the cached `target` for every single
calibration image, for every layer. That's still fine there because
d(KL)/d(input) = -target, which is a linear (not squared-error) term,
so the gradient at input==target isn't degenerate for their formulation.

For our custom calibrator we deliberately use hard-label cross-entropy
against real ADE20k labels: gradient = softmax(logits) - one_hot(label),
which is essentially never exactly zero for real data (would require the
model to already predict probability 1.0 for the correct class
everywhere). This sidesteps the *other* failure mode that a naive
self-reconstruction MSE loss would hit here (gradient = 2*(pred-target)
truly is exactly 0 when pred==target bit-identical, which happens for
every layer since nothing is quantized during collection -- this is the
degenerate all-modules-pick-eq_alpha bug seen in an earlier, unrelated
attempt at Hessian PTQ on an EVA backbone with no head/labels available).

One real risk specific to segmentation: an ADE20k crop can be entirely
`ignore_index` (background). `F.cross_entropy(..., ignore_index=255)`
divides by the valid-pixel count internally, so an all-ignored crop
produces NaN and would poison every module's raw_grad. We guard against
that explicitly (see `_ce_loss`).
"""
import argparse
import os
import sys
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# This is the eva-01-ptq4vit fork's copy (PTQ4ViT/example/ptq4vit_calibrate.py).
# eva-01-dpt (BEiTBaseline/DPTHead/DPTSegmentor, train.py, eval_miou.py) is a
# separate repo, not vendored here -- point EVA_DPT_ROOT at your checkout of
# it, e.g.: EVA_DPT_ROOT=/path/to/eva-01-dpt python example/ptq4vit_calibrate.py
EVA_DPT_ROOT = Path(os.environ.get('EVA_DPT_ROOT', '/workspace/eva-01-dpt'))
PTQ4VIT_ROOT = Path(os.environ.get('PTQ4VIT_ROOT', str(Path(__file__).resolve().parent.parent)))

sys.path.insert(0, str(EVA_DPT_ROOT))
sys.path.insert(0, str(EVA_DPT_ROOT / 'tools'))
sys.path.insert(0, str(PTQ4VIT_ROOT))

from models import BEiTBaseline, DPTHead, DPTSegmentor          # noqa: E402
from models.backbone import Attention as BEiTAttention           # noqa: E402

import utils.net_wrap as net_wrap                                 # noqa: E402
from utils.models import MatMul                                   # noqa: E402
from utils.quant_calib import (                                   # noqa: E402
    linear_forward_hook, conv2d_forward_hook, matmul_forward_hook, grad_hook,
)
from quant_layers.linear import MinMaxQuantLinear                 # noqa: E402
from quant_layers.conv import MinMaxQuantConv2d                   # noqa: E402
from quant_layers.matmul import MinMaxQuantMatMul                 # noqa: E402

from eval_miou import ADE20kVal, ConfusionMatrix, infer_sliding    # noqa: E402
from train import ADE20kTrain                                     # noqa: E402


# ---------------------------------------------------------------------------
# Attention monkeypatch: adds matmul1/matmul2, routes qkv through self.qkv(x)
# ---------------------------------------------------------------------------
def _quant_beit_attention_forward(self, x, rel_pos_bias=None):
    B, N, C = x.shape
    qkv = self.qkv(x)  # was: F.linear(x, self.qkv.weight, qkv_bias) -- bypassed self.qkv entirely
    if self.q_bias is not None:
        qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = qkv + qkv_bias
    qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    q = q * self.scale
    attn = self.matmul1(q, k.transpose(-2, -1))

    if self.relative_position_bias_table is not None:
        relative_position_bias = \
            self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1] + 1,
                self.window_size[0] * self.window_size[1] + 1, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
    if rel_pos_bias is not None:
        attn = attn + rel_pos_bias

    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)

    x = self.matmul2(attn, v).transpose(1, 2).reshape(B, N, -1)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def prepare_backbone_for_ptq(backbone):
    """Patch every Attention block in-place: add matmul1/matmul2 submodules
    and rewrite forward so PTQ4ViT's net_wrap can find + quantize qkv/proj/
    fc1/fc2/matmul1/matmul2. Does not touch backbone.py; unquantized (raw
    mode) behavior is bit-identical to the original forward."""
    n = 0
    for module in backbone.modules():
        if isinstance(module, BEiTAttention):
            module.matmul1 = MatMul()
            module.matmul2 = MatMul()
            module.forward = MethodType(_quant_beit_attention_forward, module)
            n += 1
    print(f'[ptq4vit] patched {n} attention blocks (matmul1/matmul2 + qkv routing)')
    return backbone


def init_quant_config(name):
    from importlib import import_module, reload
    cfg = import_module(f'configs.{name}')
    reload(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Calibrator: group-by-block cache (Phase 1 per group) + local search (Phase 2 per group)
# ---------------------------------------------------------------------------
def _group_modules_by_block(wrapped_modules):
    """Group wrapped backbone modules by their containing transformer block
    (blocks.<i>.*) or, for anything outside a block (just patch_embed.proj
    here), by its own name. Preserves the block-index order that
    named_modules() produced wrapped_modules in.

    Memory math for why this grouping exists (896x896 input -> 3137 tokens,
    16 heads, embed_dim 1408, mlp hidden 6144, depth 40), per calibration
    image:
      - one block's 4 linears (qkv/proj/fc1/fc2) raw_input+raw_out ~= 0.28GB
      - one block's 2 matmuls (Q@K, attn@V) need 3 tensors shaped like the
        full (heads, 3137, 3137) attention matrix (matmul1.raw_out,
        matmul1.raw_grad, matmul2.raw_input[0]) ~= 1.76GB
      -> ~2GB/block/image. All 40 blocks at once: ~80GB/image -- this box
      has 31GB of RAM total, so caching every block simultaneously (the
      naive "hook everything, one global pass" design) is not an option
      here. Caching one block at a time bounds peak RSS to ~2GB * num_calib
      instead of ~80GB * num_calib.
    """
    groups = {}
    for name, module in wrapped_modules.items():
        key = '.'.join(name.split('.')[:2]) if name.startswith('blocks.') else name
        groups.setdefault(key, {})[name] = module
    return groups


class GroupedCEHessianCalibrator:
    """PTQ4ViT-style Hessian-guided calibration, one transformer block at a
    time, using real segmentation cross-entropy (not PTQ4ViT's default
    self-distillation KL) as the loss whose gradient drives the per-layer
    sensitivity metric. See the module docstring for the block-grouping
    rationale (CPU RAM).

    Each group is calibrated in two passes instead of one, to fix a second,
    independent GPU-memory problem: running the *entire* 40-block backbone
    with_cp=False needs every block's attention matrices retained for
    backward at once (~1.2GB/block x 40 = OOM on a 32GB GPU), regardless of
    how the CPU-side hook caches are grouped. Enabling gradient checkpointing
    (with_cp=True) fixes that, but checkpointing recomputes each block's
    forward during backward -- which would make a *forward* hook fire twice
    per calibration image (once for the throwaway forward, once for the
    backward-time recompute), silently duplicating raw_input/raw_out while
    raw_grad (captured by a *backward* hook, which only fires once, since
    the actual backward graph is unaffected by how forward was recomputed)
    stays at the correct count -- a shape mismatch in calibration_step2.
    So:
      Pass A (no_grad, forward hooks only): plain forward through the
        backbone to cache raw_input/raw_out. No backward happens here, so
        there is nothing to retain regardless of with_cp -- cheap by
        construction.
      Pass B (grad enabled, backward hook only, with_cp=True): forward
        through backbone+head, real CE loss, backward -- caches raw_grad
        under bounded memory.
    """

    def __init__(self, model, wrapped_modules, calib_loader, device,
                 micro_batch_size=1, ignore_index=255, min_valid_ratio=1e-3,
                 oom_retries=3):
        self.model = model
        self.wrapped_modules = wrapped_modules
        self.device = device
        self.micro_batch_size = micro_batch_size
        self.ignore_index = ignore_index
        self.oom_retries = oom_retries
        self.images, self.labels, n_skipped = self._prepare_calib_set(calib_loader, min_valid_ratio)
        print(f'[ptq4vit] calibration set: {self.images.size(0)} valid crops '
              f'({n_skipped} skipped, all-ignore_index)')
        assert self.images.size(0) > 0, 'no calibration crop had valid (non-ignore_index) pixels'

    def _prepare_calib_set(self, calib_loader, min_valid_ratio):
        """Filter out degenerate all-ignore_index crops ONCE up front, so
        Pass A and Pass B (which run independently, at different points in
        the group loop) always see the exact same fixed set of images --
        otherwise their cached tensor counts could diverge."""
        keep_images, keep_labels = [], []
        n_skipped = 0
        for images, labels in calib_loader:
            for i in range(images.size(0)):
                valid_ratio = (labels[i] != self.ignore_index).float().mean().item()
                if valid_ratio < min_valid_ratio:
                    n_skipped += 1
                    continue
                keep_images.append(images[i])
                keep_labels.append(labels[i])
        return torch.stack(keep_images), torch.stack(keep_labels), n_skipped

    def _run_group(self, group_modules):
        """Two passes over the (pre-filtered) calibration set with hooks
        attached only to `group_modules`."""
        fwd_hooks, bwd_hooks = [], []
        for module in group_modules.values():
            if isinstance(module, MinMaxQuantLinear):
                fwd_hooks.append(module.register_forward_hook(linear_forward_hook))
            if isinstance(module, MinMaxQuantConv2d):
                fwd_hooks.append(module.register_forward_hook(conv2d_forward_hook))
            if isinstance(module, MinMaxQuantMatMul):
                fwd_hooks.append(module.register_forward_hook(matmul_forward_hook))
            if hasattr(module, 'metric'):
                bwd_hooks.append(module.register_full_backward_hook(grad_hook))

        n = self.images.size(0)
        backbone = self.model.backbone

        # ---- Pass A: raw_input/raw_out. No backward -> nothing to retain,
        # and no gradient needed, so checkpointing would only add pointless
        # "none of the inputs require grad" warnings -- keep it off here.
        backbone.with_cp = False
        with torch.no_grad():
            for st in range(0, n, self.micro_batch_size):
                ed = st + self.micro_batch_size
                imgs_ = self.images[st:ed].to(self.device, non_blocking=True)
                backbone(imgs_)
        torch.cuda.empty_cache()
        for h in fwd_hooks:
            h.remove()

        # ---- Pass B: raw_grad. with_cp=True bounds backward memory. ----
        backbone.with_cp = True
        for st in range(0, n, self.micro_batch_size):
            ed = st + self.micro_batch_size
            imgs_ = self.images[st:ed].to(self.device, non_blocking=True)
            labels_ = self.labels[st:ed].to(self.device, non_blocking=True)
            self.model.zero_grad(set_to_none=True)
            features = backbone(imgs_)
            logits = self.model.head(features)
            loss = F.cross_entropy(logits, labels_, ignore_index=self.ignore_index)
            loss.backward()
        torch.cuda.empty_cache()
        for h in bwd_hooks:
            h.remove()

    def _finalize_group(self, group_name, group_modules):
        """Concat this group's caches, run each module's local calibration_step2
        (no more network passes), then free the caches. Retries on CUDA OOM
        by clearing the cache and lowering PTQ4VIT_MEM_RATIO (read dynamically
        by the patched quant_layers/{linear,conv,matmul}.py's parallel_eq_n
        sizing) -- upstream PTQ4ViT hardcodes a fixed memory budget for this
        search step, which can itself OOM independently of the forward/
        backward passes above."""
        for name, module in group_modules.items():
            if isinstance(module, (MinMaxQuantLinear, MinMaxQuantConv2d)):
                module.raw_input = torch.cat(module.raw_input, dim=0)
                module.raw_out = torch.cat(module.raw_out, dim=0)
            if isinstance(module, MinMaxQuantMatMul):
                module.raw_input = [torch.cat(t, dim=0) for t in module.raw_input]
                module.raw_out = torch.cat(module.raw_out, dim=0)
            if hasattr(module, 'metric'):
                assert module.raw_grad, f'{name}: no gradient reached this module (broken autograd path?)'
                module.raw_grad = torch.cat(module.raw_grad, dim=0)
                if module.raw_grad.abs().max().item() == 0.0:
                    print(f'[ptq4vit][warn] {name}: raw_grad is exactly all-zero -- '
                          f'hessian metric will degenerate to picking eq_alpha for every channel')

            attempt = 0
            while True:
                try:
                    with torch.no_grad():
                        module.calibration_step2()
                    break
                except torch.cuda.OutOfMemoryError:
                    attempt += 1
                    torch.cuda.empty_cache()
                    if attempt > self.oom_retries:
                        raise
                    cur_ratio = float(os.environ.get('PTQ4VIT_MEM_RATIO', '0.35'))
                    os.environ['PTQ4VIT_MEM_RATIO'] = str(cur_ratio * 0.5)
                    print(f'[ptq4vit][warn] {name}: CUDA OOM in calibration_step2 '
                          f'(attempt {attempt}/{self.oom_retries}), retrying with '
                          f'PTQ4VIT_MEM_RATIO={cur_ratio * 0.5:.3f}')
            torch.cuda.empty_cache()
            module.mode = 'quant_forward'

    def calibrate(self):
        groups = _group_modules_by_block(self.wrapped_modules)
        print(f'[ptq4vit] {len(self.wrapped_modules)} modules grouped into {len(groups)} '
              f'block-groups (1 network pass per group instead of 1 per module)')

        prev_with_cp = self.model.backbone.with_cp
        try:
            for group_name, group_modules in tqdm(groups.items(), desc='PTQ4ViT-CE (per-block calib)'):
                self._run_group(group_modules)  # toggles backbone.with_cp itself per pass
                self._finalize_group(group_name, group_modules)
        finally:
            self.model.backbone.with_cp = prev_with_cp

        print('[ptq4vit] calibration finished')


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------
def build_model(cfg, backbone_pretrained, seg_ckpt, device):
    bb = cfg['backbone']
    backbone = BEiTBaseline(
        img_size=bb.get('img_size', 896), patch_size=bb.get('patch_size', 16),
        in_chans=bb.get('in_chans', 3), embed_dim=bb.get('embed_dim', 1408),
        depth=bb.get('depth', 40), num_heads=bb.get('num_heads', 16),
        mlp_ratio=bb.get('mlp_ratio', 4.3636), qkv_bias=bb.get('qkv_bias', True),
        drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
        init_values=bb.get('init_values', None),
        use_abs_pos_emb=bb.get('use_abs_pos_emb', True),
        use_rel_pos_bias=bb.get('use_rel_pos_bias', False),
        use_shared_rel_pos_bias=bb.get('use_shared_rel_pos_bias', False),
        with_cp=False,  # gradient checkpointing would double-fire hooks (throwaway fwd + backward recompute)
        out_indices=bb.get('out_indices', [9, 19, 29, 39]),
        pretrained=backbone_pretrained,
    )
    hd = cfg['head']
    head = DPTHead(in_channels=hd['in_channels'], features=hd.get('channels', 256),
                    num_classes=hd.get('num_classes', 150))
    model = DPTSegmentor(backbone, head, ignore_index=cfg.get('ignore_index', 255)).to(device)

    if seg_ckpt is not None:
        ckpt = torch.load(seg_ckpt, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt['trainable'], strict=False)
        print(f'[ptq4vit] loaded trained head/fpn from {seg_ckpt} '
              f'(missing={len(missing)}, unexpected={len(unexpected)})')
    model.eval()
    return model


def build_calib_loader(data_root, crop_size, num_calib, workers):
    dataset = ADE20kTrain(data_root, crop_size=crop_size)
    step = max(1, len(dataset) // num_calib)
    indices = list(range(0, len(dataset), step))[:num_calib]
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=num_calib, shuffle=False, num_workers=workers)


@torch.no_grad()
def evaluate_miou(model, data_root, crop_size, stride, num_workers, device, max_images=None):
    model.eval()
    dataset = ADE20kVal(data_root, crop_size=crop_size)
    if max_images is not None:
        dataset = Subset(dataset, list(range(min(max_images, len(dataset)))))
    loader = DataLoader(dataset, batch_size=1, num_workers=num_workers,
                         pin_memory=(device.type == 'cuda'), shuffle=False)
    cm = ConfusionMatrix(150)
    for img_t, gt, orig_hw, _ in tqdm(loader, desc='eval mIoU', ncols=80):
        img_t = img_t.squeeze(0)
        gt = gt.squeeze(0).numpy()
        orig_hw = (orig_hw[0].item(), orig_hw[1].item())
        pred = infer_sliding(model, img_t, orig_hw, crop_size, stride, device)
        cm.update(pred, gt)
    miou, _ = cm.miou()
    return miou


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(EVA_DPT_ROOT / 'config/eva01_dpt_ade20k.yaml'))
    parser.add_argument('--backbone-pretrained', default='/workspace/assets/checkpoints/eva01_backbone_only.pth')
    parser.add_argument('--seg-ckpt', default='/workspace/assets/logs/eva01_dpt_ade20k/20260701_124215/best.pth')
    parser.add_argument('--data', default='/workspace/assets/datasets/ADEChallengeData2016')
    parser.add_argument('--quant-config', default='PTQ4ViT', choices=['PTQ4ViT', 'BasePTQ'])
    parser.add_argument('--crop-size', type=int, default=896)
    parser.add_argument('--num-calib', type=int, default=4,
                        help='calibration crops. Peak RAM is roughly num_calib * 2GB '
                             '(one block''s worth of 896x896 activations at a time) -- '
                             'this box has 31GB total RAM, so keep this conservative.')
    parser.add_argument('--micro-batch-size', type=int, default=1)
    parser.add_argument('--calib-workers', type=int, default=4)
    parser.add_argument('--eq-n', type=int, default=20,
                        help='quantization interval search grid size. PTQ4ViT README ablation: '
                             '>=20 keeps accuracy loss under 0.3%% vs the paper default of 100, '
                             'for a large speedup.')
    parser.add_argument('--search-round', type=int, default=1,
                        help='PTQ4ViT README ablation: >1 round changes accuracy by <0.05%%.')
    parser.add_argument('--mem-ratio', type=float, default=0.35,
                        help='fraction of currently-free GPU memory the patched '
                             'quant_layers/{linear,conv,matmul}.py may use per-layer during the '
                             'interval search (replaces PTQ4ViT''s hardcoded 3GB/15GB assumption). '
                             'Auto-halved on OOM, up to --oom-retries times, per layer.')
    parser.add_argument('--oom-retries', type=int, default=3)
    parser.add_argument('--eval', action='store_true', default=False)
    parser.add_argument('--eval-images', type=int, default=None,
                        help='subset size; default (None) = full 2000-image val set, matching how '
                             'the checkpoint''s recorded 56.82%% mIoU baseline was measured.')
    parser.add_argument('--eval-stride', type=int, default=512)
    parser.add_argument('--eval-workers', type=int, default=4)
    parser.add_argument('--save', default='/workspace/assets/checkpoints/ptq4vit/eva01_dpt_w8a8.pth',
                        help='path to save the whole calibrated model (torch.save(model, ...)). '
                             'Defaults under /workspace/assets (large disk) -- the eva-01-dpt repo '
                             'checkout itself sits on a filesystem with very little free space.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    est_gb = args.num_calib * 2.0
    print(f'[ptq4vit] estimated peak RAM for calibration caches: ~{est_gb:.1f}GB '
          f'(num_calib={args.num_calib} x ~2GB/block); this box has 31GB total RAM')

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device(args.device)

    print('[ptq4vit] building model...')
    model = build_model(cfg, args.backbone_pretrained, args.seg_ckpt, device)

    print('[ptq4vit] patching backbone attention for PTQ4ViT matmul wrapping...')
    prepare_backbone_for_ptq(model.backbone)

    os.environ['PTQ4VIT_MEM_RATIO'] = str(args.mem_ratio)
    print(f'[ptq4vit] wrapping backbone with quant config "{args.quant_config}" (head left fp32)... '
          f'eq_n={args.eq_n} search_round={args.search_round} mem_ratio={args.mem_ratio}')
    quant_cfg = init_quant_config(args.quant_config)
    for kw in (quant_cfg.ptqsl_conv2d_kwargs, quant_cfg.ptqsl_linear_kwargs, quant_cfg.ptqsl_matmul_kwargs):
        kw['eq_n'] = args.eq_n
        kw['search_round'] = args.search_round
    wrapped_modules = net_wrap.wrap_modules_in_net(model.backbone, quant_cfg)
    print(f'[ptq4vit] {len(wrapped_modules)} backbone modules wrapped for quantization')

    print(f'[ptq4vit] building calibration loader ({args.num_calib} ADE20k train crops @ {args.crop_size})...')
    calib_loader = build_calib_loader(args.data, args.crop_size, args.num_calib, args.calib_workers)

    calibrator = GroupedCEHessianCalibrator(
        model, wrapped_modules, calib_loader, device,
        micro_batch_size=args.micro_batch_size,
        ignore_index=cfg.get('ignore_index', 255),
        oom_retries=args.oom_retries,
    )
    calibrator.calibrate()

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, args.save)
        print(f'[ptq4vit] saved calibrated model to {args.save}')

    if args.eval:
        eval_cfg = cfg.get('eval', {})
        miou = evaluate_miou(model, args.data, args.crop_size,
                              args.eval_stride or eval_cfg.get('stride', 512),
                              args.eval_workers, device, max_images=args.eval_images)
        print(f'[ptq4vit] quantized model mIoU: {miou * 100:.2f}%')


if __name__ == '__main__':
    main()
