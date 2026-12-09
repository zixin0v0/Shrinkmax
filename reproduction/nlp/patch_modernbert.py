"""ModernBERT-base eager attention wrapper for Shrinkmax and Group-N normalizers."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "reproduction" / "algorithmic"))

from common import build_normalizer  # noqa: E402
from shrinkmax import Shrinkmax, tsallis_normalize  # noqa: E402

GROUP_N_METHODS = [
    "softmax",
    "entmax15",
    "diffmax",
    "asentmax",
    "tsallis1d_temp",
    "shrinkmax_learnable",
]


class HomotopyTsallisModule(nn.Module):
    """Linearly anneals alpha from 1.0 (Softmax) to target_alpha over first 50% of uptraining."""

    def __init__(self, target_alpha: float) -> None:
        super().__init__()
        self.target_alpha = float(target_alpha)
        self.alpha = float(target_alpha)

    def set_progress(self, progress: float) -> None:
        lam = min(max(float(progress) / 0.5, 0.0), 1.0)
        self.alpha = 1.0 + lam * (self.target_alpha - 1.0)

    def forward(self, scores: Tensor, mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        return tsallis_normalize(scores, alpha=self.alpha, dim=-1, mask=mask, is_causal=is_causal)


def _make_norm_op(name: str, num_heads: int, h: float = 0.5) -> tuple[nn.Module, int]:
    if name == "shrinkmax_learnable":
        # Smooth near-softmax initialization (beta=0.05, alpha=1.0) per Handoff §2.3B
        return Shrinkmax(beta=0.05, alpha=1.0, h=h, learnable=True, num_heads=num_heads, compensated=True), 2
    if name == "shrinkmax_identity":
        # Exact Softmax parity sanity check (beta=0.0, alpha=1.0)
        return Shrinkmax(beta=0.0, alpha=1.0, h=h, learnable=False), 0
    if name == "entmax15":
        return HomotopyTsallisModule(1.5), 0
    if name == "diffmax":
        return HomotopyTsallisModule(0.5), 0
    return build_normalizer(name, num_heads=num_heads, h=h)


def _patched_attn_forward(
    attn_mod: nn.Module,
    hidden_states: Tensor,
    output_attentions: Optional[bool] = False,
    **kwargs,
):
    qkv = attn_mod.Wqkv(hidden_states)
    bs = hidden_states.shape[0]
    qkv = qkv.view(bs, -1, 3, attn_mod.num_heads, attn_mod.head_dim)

    position_ids = kwargs.get("position_ids", None)
    attention_mask = kwargs.get("attention_mask", None)
    sliding_window_mask = kwargs.get("sliding_window_mask", None)

    cos, sin = attn_mod.rotary_emb(qkv, position_ids=position_ids)
    query, key, value = qkv.transpose(3, 1).unbind(dim=2)
    query, key = apply_rotary_pos_emb(query, key, cos, sin)

    scale = attn_mod.head_dim ** -0.5
    attn_scores = torch.matmul(query, key.transpose(2, 3)) * scale

    mask_add = sliding_window_mask if attn_mod.local_attention != (-1, -1) else attention_mask

    with torch.autocast(device_type=attn_scores.device.type, enabled=False):
        scores_fp32 = attn_scores.float()
        row_has_valid: Tensor | None = None
        if mask_add is not None:
            # HF ModernBERT encodes masked positions as finite torch.finfo(dtype).min (~ -3.4e38), NOT -inf.
            # Pass a true boolean mask into custom_norm instead of adding huge finite numbers into scores!
            valid_mask = mask_add > -1e4
            L = scores_fp32.shape[-1]
            row_has_valid = valid_mask.any(dim=-1, keepdim=True)
            col0 = (torch.arange(L, device=scores_fp32.device) == 0).view(1, 1, 1, L)
            safe_mask = valid_mask | (~row_has_valid & col0)
            if attn_mod._norm_name == "softmax":
                attn_probs = torch.softmax(scores_fp32.masked_fill(~safe_mask, float("-inf")), dim=-1)
            else:
                attn_probs = attn_mod.custom_norm(scores_fp32, mask=safe_mask)
            attn_probs = attn_probs * row_has_valid.to(dtype=attn_probs.dtype)
        else:
            if attn_mod._norm_name == "softmax":
                attn_probs = torch.softmax(scores_fp32, dim=-1)
            else:
                attn_probs = attn_mod.custom_norm(scores_fp32)
        attn_probs = attn_probs.to(dtype=query.dtype)

    attn_probs_drop = F.dropout(attn_probs, p=attn_mod.attention_dropout, training=attn_mod.training)
    attn_output = torch.matmul(attn_probs_drop, value)
    attn_output = attn_output.transpose(1, 2).contiguous().view(bs, -1, attn_mod.all_head_size)
    hidden_out = attn_mod.out_drop(attn_mod.Wo(attn_output))

    if output_attentions:
        return (hidden_out, attn_probs)
    return (hidden_out,)


def patch_modernbert(model: nn.Module, normalizer: str, h: float = 0.5) -> int:
    """Patch all ModernBertAttention layers in-place; return param_count_per_head."""
    param_cnt = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "ModernBertAttention":
            norm_op, pcnt = _make_norm_op(normalizer, num_heads=mod.num_heads, h=h)
            param_cnt = pcnt
            mod.custom_norm = norm_op
            mod._norm_name = normalizer
            # Bind method cleanly per module instance
            mod.forward = _patched_attn_forward.__get__(mod, mod.__class__)
    return param_cnt


def set_homotopy_progress(model: nn.Module, progress: float) -> None:
    for mod in model.modules():
        if isinstance(mod, HomotopyTsallisModule):
            mod.set_progress(progress)


def load_patched_modernbert(
    model_name: str = "answerdotai/ModernBERT-base",
    normalizer: str = "softmax",
    h: float = 0.5,
):
    model = AutoModelForMaskedLM.from_pretrained(model_name, attn_implementation="eager")
    pcnt = patch_modernbert(model, normalizer=normalizer, h=h)
    return model, pcnt


def save_uptrained_modernbert(
    model: nn.Module,
    tokenizer,
    out_dir: Path,
    meta: dict[str, object],
) -> Path:
    """Save ModernBERT weights (BF16) plus exact FP32 custom_norm state and metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Cast HF backbone copy to bf16 to save disk (~300 MB/ckpt) while keeping exact FP32 normalizer state
    orig_dtypes = {k: p.dtype for k, p in model.state_dict().items()}
    norm_states: dict[str, dict[str, Tensor]] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.attn
        norm_states[str(layer_idx)] = {
            k: v.detach().float().cpu() for k, v in attn.custom_norm.state_dict().items()
        }
    model.to(dtype=torch.bfloat16)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    # Restore float32 if needed (usually called at end of training)
    if any(dt == torch.float32 for dt in orig_dtypes.values()):
        model.float()
    torch.save(norm_states, out_dir / "norm_state.pt")
    (out_dir / "norm_meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def load_uptrained_modernbert(
    ckpt_dir: Path | str,
    task: str = "mlm",
    num_labels: int | None = None,
    problem_type: str | None = None,
):
    """Reload uptrained ModernBERT checkpoint with exact patched normalizer state."""
    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "norm_meta.json").read_text())
    normalizer = str(meta["normalizer"])
    h = float(meta.get("h", 0.5))

    if task == "mlm":
        model = AutoModelForMaskedLM.from_pretrained(ckpt_dir, attn_implementation="eager")
    elif task == "encoder":
        model = AutoModel.from_pretrained(ckpt_dir, attn_implementation="eager")
    elif task == "seq_cls":
        kwargs: dict[str, object] = {"attn_implementation": "eager"}
        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        if problem_type is not None:
            kwargs["problem_type"] = problem_type
        model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir, **kwargs)
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    pcnt = patch_modernbert(model, normalizer=normalizer, h=h)
    set_homotopy_progress(model, 1.0)
    norm_state_path = ckpt_dir / "norm_state.pt"
    if norm_state_path.exists():
        norm_states = torch.load(norm_state_path, map_location="cpu", weights_only=True)
        # ModernBertEncoder lives at .model.layers for ForMaskedLM/ForSequenceClassification or .layers for AutoModel
        base = model.model if hasattr(model, "model") else model
        for layer_idx, layer in enumerate(base.layers):
            st = norm_states.get(str(layer_idx), {})
            if st:
                layer.attn.custom_norm.load_state_dict(st, strict=True)
    return model, pcnt, meta


@torch.no_grad()
def verify_eager_parity(model_name: str = "answerdotai/ModernBERT-base", device: str = "cuda") -> dict[str, float]:
    """Verify patched softmax & shrinkmax(0,1) match unpatched ModernBERT-base logits < 1e-5."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    batch = tok(
        ["Shrinkmax decouples plateau contraction from tail response.", "ModernBERT uses alternating global and sliding-window attention."],
        padding=True,
        return_tensors="pt",
    ).to(dev)

    ref = AutoModelForMaskedLM.from_pretrained(model_name, attn_implementation="eager").to(dev).eval()
    ref_logits = ref(**batch).logits

    m_soft, _ = load_patched_modernbert(model_name, normalizer="softmax")
    m_soft = m_soft.to(dev).eval()
    soft_logits = m_soft(**batch).logits
    soft_diff = float((soft_logits - ref_logits).abs().max().item())

    m_sh, _ = load_patched_modernbert(model_name, normalizer="shrinkmax_identity")
    m_sh = m_sh.to(dev).eval()
    sh_logits = m_sh(**batch).logits
    sh_diff = float((sh_logits - ref_logits).abs().max().item())
    return {"softmax_max_diff": soft_diff, "shrinkmax_0_1_max_diff": sh_diff}
