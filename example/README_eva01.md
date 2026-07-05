# EVA-01 backbone PTQ4ViT calibration

`ptq4vit_calibrate.py` applies PTQ4ViT (W8A8 by default) to the EVA-01
backbone of an `eva-01-dpt` DPTSegmentor, using real ADE20k cross-entropy
(instead of PTQ4ViT's default self-distillation KL) to drive the
Hessian-guided scale search. Only the backbone is quantized; the DPT head
stays fp32. See the docstring at the top of the script for the full
rationale (why a custom attention forward is needed, why calibration is
grouped by transformer block, why it runs in two passes per group, why the
hardcoded memory budgets in `quant_layers/{linear,conv,matmul}.py` were
patched to be dynamic).

## Setup

This script depends on a separate checkout of `eva-01-dpt` (not vendored
here) for `BEiTBaseline` / `DPTHead` / `DPTSegmentor` and the ADE20k
dataset/eval code (`train.py`'s `ADE20kTrain`, `eval_miou.py`). Point
`EVA_DPT_ROOT` at it:

```bash
export EVA_DPT_ROOT=/path/to/eva-01-dpt
```

`PTQ4VIT_ROOT` defaults to this repo's own root, so no need to set it
unless you've moved this script elsewhere.

## Quick check

Before running against the real (large, slow-to-calibrate) EVA-01 model,
validate the pipeline against a tiny dummy model:

```bash
python example/smoke_test_ptq4vit.py
```

## Real run

```bash
python example/ptq4vit_calibrate.py \
  --backbone-pretrained /path/to/eva01_backbone_only.pth \
  --seg-ckpt /path/to/best.pth \
  --data /path/to/ADEChallengeData2016 \
  --quant-config PTQ4ViT \
  --num-calib 4 --micro-batch-size 1 \
  --eq-n 20 --search-round 1 --mem-ratio 0.35 \
  --eval \
  --save /path/to/output/eva01_dpt_w8a8.pth
```

Memory notes (measured on a 40-block, 896x896-input / 3137-token EVA-01,
31GB system RAM / 32GB VRAM box):

- Peak system RAM is roughly `--num-calib * 2GB` (one transformer block's
  worth of cached activations at a time -- see `_group_modules_by_block`'s
  docstring for why calibration is grouped by block instead of caching
  every block's activations simultaneously, which would need ~80GB/image).
- `--mem-ratio` controls how much of the *currently free* GPU memory
  (measured live via `torch.cuda.mem_get_info()`, not a hardcoded assumed
  budget) each layer's scale search may use; it's auto-halved up to
  `--oom-retries` times if a layer still OOMs.
- On a smaller-VRAM GPU (e.g. a 24GB 3090 vs. the 32GB card this was
  tuned on), start with a lower `--num-calib` (e.g. 2-4) and/or a lower
  `--mem-ratio` (e.g. 0.2-0.25) and adjust upward once you've confirmed
  peak usage from a run with `nvidia-smi`/`free -h`.
- `--eq-n 20 --search-round 1` follow the upstream README's own ablation
  (eq_n >= 20 costs <0.3% accuracy vs. the paper's eq_n=100 default;
  search_round > 1 changes accuracy by <0.05%) to cut calibration time
  substantially; raise them if you have time to spare.
