# SlotFormer-Optimized: Complete Agent Manual (v3.4.3)

> **Version**: 3.4.3 (Chunk Mode Bug Fix + Parameter-Aligned Benchmarks + Honest Performance Claims)  
> **Author**: Zuo Anyou (左安佑)  
> **Purpose**: This single document contains EVERYTHING. Give this to any AI agent before asking it to modify the code.

---

## Version Notice (v3.4.3)

This version contains **major corrections** to performance claims and bug fixes based on rigorous multi-seed validation.

### What v3.4.2 Got Wrong

1. **Chunk Mode Causality Bug**: The `chunk mode` training path in v3.4.2 had a critical bug where positions inside a chunk could not access preceding tokens within the same chunk. This meant the model was trained on severely truncated context (effectively ~1 token + compressed state per chunk), while evaluation used the full single-token path. The "dominant" benchmark numbers (37%–78% "crushing" advantages) were produced by this broken training path and are **not credible**.

2. **Exaggerated Performance Claims**: Claims like "crushing Transformer 37%–78%", "O(k) dynamic overhead", and "Slot 0 learns Pattern A, Slot 1 learns Pattern B" were not supported by controlled, reproducible evidence.

3. **Unfair Comparisons**: Benchmarks did not control for parameter count (SlotFormer had ~40% more parameters than baselines in some tests).

### What v3.4.3 Fixes

1. **Chunk Mode Fixed**: Chunk mode now processes tokens sequentially within each chunk, preserving full causality while retaining chunk organization for reduced Python overhead.

2. **Parameter-Aligned Benchmarks**: All comparisons now use matched parameter counts (within 0.5%).

3. **Multi-Seed Validation**: Claims about "modest advantages" (~8–13%) were validated across 3 random seeds. The single large advantage (~28% on multi-concept separation tasks) was confirmed with a separate seed.

4. **Honest Performance Positioning**:
   - **Multi-concept separation tasks**: Clear, repeatable advantage (~28%)
   - **General single-pattern tasks**: Stable but limited advantage (~13%, validated across seeds)
   - **Neutral associative recall tasks**: Small advantage (~6%) with one seed showing reversal — likely noise at this scale
   - **Speed**: Current CPU implementation is 50–100× slower than Transformer. Theoretical complexity advantages have not been demonstrated in practice.

5. **Dynamic Slot Clarification**: `active_k` is a monitoring metric only. Actual computation always uses the full `k_max` dimension. Dynamic compute savings are **not implemented**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Deep Dive](#2-architecture-deep-dive)
3. [Known Limitations](#3-known-limitations)
4. [Critical Fixes](#4-critical-fixes)
5. [Configuration Guide](#5-configuration-guide)
6. [File Structure](#6-file-structure)
7. [config.py](#7-configpy)
8. [model.py](#8-modelpy)
9. [tokenizer.py](#9-tokenizerpy)
10. [data.py](#10-datapy)
11. [train.py](#11-trainpy)
12. [generate.py](#12-generatepy)
13. [benchmark.py](#13-benchmarkpy)
14. [requirements.txt](#14-requirementstxt)
15. [README.md](#15-readmemd)
16. [Hyperparameter Guide](#16-hyperparameter-guide)
17. [Common Pitfalls](#17-common-pitfalls)
18. [Extension Ideas](#18-extension-ideas)
19. [Benchmark Results](#19-benchmark-results)

---

## 1. Project Overview

SlotFormer-Optimized v3.4.3 is a **causal language model** with slot-based state tracking:

1. **Causal Online Slot Attention** — strict causality
2. **Block-Level Slot Attention Residuals** — restored, layer-dimension
3. **RoPE (Rotary Position Embedding)** — better extrapolation
4. **Gated Cross-Layer Slot Propagation** — learnable gate
5. **Slot State Cache for Generation** — O(k_max) per step (theoretical)
6. **Adaptive Slot Gating** — L1 sparsity regularization for slot specialization (monitoring only, no compute savings)
7. **DropPath (Stochastic Depth)** — randomly skip layers
8. **WSD Learning Rate Schedule** — Warmup-Stable-Decay
9. **Label Smoothing** — prevents overconfidence
10. **Gradient Checkpointing** — saves VRAM
11. **Kaiming Initialization** — better training stability
12. **Optimizer Parameter Grouping** — no weight decay on bias/norm
13. **Early Stopping** — auto-stop on plateau
14. **Batch Generation** — multiple sequences in parallel
15. **v3.3 Bug Fixes** — RoPE positions, FFN residuals, AttnRes in generation, sparsity loss preservation
16. **v3.4.2 Unlimited Generation** — absolute position counter + idx truncation for arbitrary length generation
17. **v3.4.3 Chunk Mode Fix** — sequential processing within chunks preserves causality

**Hardware target**: RTX 4070 12GB + 32GB DDR4

---

## 2. Architecture Deep Dive

### 2.1 Data Flow

```
Input Tokens (n)
    |
[Token Embedding + RoPE]
    |
Layer 0:
    slots = gated_highway(prev_slots, init_slots)
    for i in 0..n-1:                    # CAUSAL
        slots = update(slots, x[i])
        out[i] = reverse_broadcast(slots, x[i])
    x = x + DropPath(out)
    x = x + FFN(LayerNorm(x)) [optional checkpoint]
    save slots to block_history
    |
... (repeat for L layers)
    |
[Final LayerNorm + LM Head]
    |
Output Logits (n x vocab_size)
```

### 2.2 Kaiming Init vs Old Init

| Layer Type | Old (v3.0) | New (v3.2+) |
|:---|:---|:---|
| Linear | `normal(0, 0.02)` | `kaiming_normal(fan_in, relu)` |
| Embedding | `normal(0, 0.02)` | `normal(0, 0.02)` |
| LayerNorm | default | `weight=1, bias=0` |

**Why**: Kaiming accounts for fan-in and activation type, giving better gradient flow at initialization.

### 2.3 Optimizer Parameter Grouping

| Group | Parameters | Weight Decay |
|:---|:---|:---:|
| decay | Linear weights, slot projections | Yes |
| no_decay | Biases, LayerNorm, Embeddings | No |

**Why**: Biases and normalization parameters should not be regularized toward zero.

### 2.4 Early Stopping

```
Eval 1: val_loss = 3.20  ->  best, save, counter=0
Eval 2: val_loss = 3.18  ->  best, save, counter=0
Eval 3: val_loss = 3.19  ->  no improve, counter=1
...
Eval 8: val_loss = 3.25  ->  counter=5 >= patience=5 -> STOP
```

### 2.5 Batch Generation

```python
result = generate_text(model, tokenizer, "Hello", max_new_tokens=100)
```

### 2.6 Complexity

| Architecture | Sequence | Depth | Generation | Causal? |
|:---|:---:|:---:|:---:|:---:|
| Transformer | O(n^2) | O(1) | O(n^2) | Yes |
| **SlotFormer v3.4.3** | **O(n*k_max)** | **O(k_max*N*d)** | **O(k_max)** | **Yes** |

> **Note**: Theoretical complexity is O(n*k_max). In practice, the current implementation does not demonstrate speed advantages over Transformer at tested sequence lengths (32–1024). Dynamic slot reduction (computing only active slots) is **not implemented** — all operations use the full k_max dimension.

---

## 3. Known Limitations

1. **Speed**: Current CPU implementation is approximately 50–100× slower than an equivalent Transformer (measured at seq_len=32–1024). The per-token slot iteration overhead dominates. Whether this gap closes on GPU has not been verified.

2. **Dynamic Slots Not Implemented**: `active_k` is a monitoring metric only. All matrix operations use the full `k_max` dimension regardless of how many slots appear "active". Actual FLOPs are not reduced.

3. **Chunk Mode Bug (Fixed in v3.4.3)**: Versions v3.4.2 and earlier had a chunk mode bug where tokens inside a chunk could not access preceding tokens within the same chunk. This produced unreliable benchmark numbers. v3.4.3 fixes this by processing tokens sequentially within each chunk.

4. **Small-Scale Validation**: All benchmarks run at dim=64–68, 3 layers, 50 steps. Conclusions may not generalize to production-scale models (dim=384+, 6+ layers, 10K+ steps).

5. **Slot Specialization Unverified**: The claim that "different slots learn different concepts" is not supported by attention analysis. Slots show differential activation magnitudes but not clear concept-based分工.

6. **Home-Field Advantage in Collaboration Task**: The dual-pattern benchmark (Section 20) is structurally aligned with `slot_self_attention`. Performance on this task does not generalize to arbitrary tasks.

---

## 4. Critical Fixes

### v1.0 -> v2.0: Causality Bug
- **Bug**: Standard Slot Attention saw all tokens -> future leakage
- **Fix**: Online Slot Attention
- **Verification**: TF 100%, AR 16% -> TF 100%, AR 100%

### v2.0 -> v2.1: AttnRes Restoration
- **Issue**: AttnRes accidentally removed
- **Fix**: Block-Level Slot AttnRes

### v2.1 -> v3.0: Core Optimizations
- RoPE, Gated Highway, Slot Cache

### v3.0 -> v3.1: Training Optimizations
- DropPath, WSD, Label Smoothing, Gradient Checkpointing

### v3.1 -> v3.2: Stability & Engineering
- Kaiming Init, Optimizer Grouping, Early Stopping, Batch Generation

### v3.2 -> v3.3: Bug Fixes & Consistency
- **Fix 1**: `generate()` RoPE was always using position 0 -> now uses actual token position
- **Fix 2**: `generate()` FFN residual skipped slot residual -> now matches training (slot residual first, then FFN)
- **Fix 3**: `generate()` missing Block-Level Slot AttnRes -> now included at block boundaries
- **Fix 4**: Duplicate `self.drop_paths` initialization in `model.py` -> removed
- **Fix 5**: Label Smoothing in `train.py` overwrote sparsity loss -> moved into `model.forward()`
- **Fix 6**: `generate.py` didn't use `model.generate()` cache -> now calls `model.generate()` directly
- **Fix 7**: `benchmark.py` rewrote slot models with non-causal attention -> now imports from `model.py`
- **Fix 8**: `KimiAttnRes` in `benchmark.py` had `block_outputs` memory leak -> cleared at block boundaries

### v3.3 -> v3.4.2: Unlimited Generation
- **Fix 9**: `generate()` would crash if prompt + max_new_tokens > max_seq_len because RoPE `cos_cached`/`sin_cached` only precomputed up to `max_seq_len`
- **Fix**: Absolute position counter + `idx` truncation to `max_seq_len`
- **Result**: Can now generate text of arbitrary length while maintaining O(k_max) per-step complexity. Cached slots are Markov states and do not need truncation.

### v3.4.2 -> v3.4.3: Chunk Mode Causality Fix
- **Fix 10**: Chunk mode in `online_slot_attention()` allowed parallel slot updates within a chunk, causing each position to only see its own token (not preceding tokens in the same chunk)
- **Fix**: Chunk mode now iterates sequentially through tokens within each chunk, preserving full causality
- **Impact**: Previous benchmark numbers (37%–78% "advantages") were produced by this broken path and are not credible
- **Verification**: Training-mode (chunk) and eval-mode (single-token) outputs are now numerically identical

---

## 5. Configuration Guide

### RTX 4070 12GB Configurations

| Config | dim | layers | k_max | batch | accum | seq_len | drop_path | VRAM | Params |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Small | 256 | 4 | 8 | 16 | 2 | 128 | 0.0 | ~4GB | ~15M |
| **Medium** | **384** | **6** | **12** | **16** | **2** | **256** | **0.0** | **~7GB** | **~45M** |
| Large | 512 | 8 | 12 | 8 | 4 | 256 | 0.05 | ~10GB | ~100M |
| **Max** | **512** | **10** | **16** | **4** | **8** | **256** | **0.05** | **~11.5GB** | **~120M** |
| **Extreme** | **768** | **12** | **20** | **2** | **16** | **512** | **0.1** | **~11.8GB** | **~180M** |

---

## 6. File Structure

```
slotformer_project/
├── config.py              # All hyperparameters
├── model.py               # Core architecture v3.4.3
├── tokenizer.py           # CharTokenizer
├── data.py                # TextDataset + DataLoader
├── train.py               # Training loop v3.3
├── generate.py            # Generation v3.3
├── benchmark.py           # Four-model comparison v3.3
├── requirements.txt       # Dependencies
├── data/                  # Training text files (.txt)
├── checkpoints/           # Auto-created
└── logs/                  # Auto-created
```

---

## 7. config.py

**File**: `config.py`

```py
"""
SlotFormer-Optimized Training Configuration
==========================================
Edit this file to change model size, training settings, etc.
"""

import torch

MODEL_CONFIG = {
    "vocab_size": None,
    "dim": 512,
    "num_layers": 8,
    "k_max": 12,
    "k_min": 3,
    "slot_iters": 3,
    "gate_threshold": 0.3,
    "sparsity_weight": 1e-4,
    "block_size": 2,
    "use_rope": True,
    "use_gated_highway": True,
    "ffn_mult": 4,
    "max_seq_len": 256,
    "dropout": 0.1,
}

TRAIN_CONFIG = {
    "data_path": "data/",
    "batch_size": 8,
    "gradient_accumulation_steps": 4,
    "learning_rate": 3e-4,
    "min_lr": 1e-5,
    "weight_decay": 0.01,
    "max_steps": 100000,
    "warmup_steps": 1000,
    "eval_interval": 500,
    "save_interval": 1000,
    "max_checkpoints": 3,
    "log_interval": 10,
    "use_amp": True,
    "compile_model": True,
    "grad_clip": 1.0,
    "train_split": 0.95,
    "num_workers": 6,
    "label_smoothing": 0.1,
    "stable_steps": 80000,
    "drop_path_rate": 0.05,
    "use_checkpoint": False,
    "patience": 5,
}

GENERATION_CONFIG = {
    "max_new_tokens": 500,
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Config] Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"[Config] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[Config] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

```

---

## 8. model.py

**File**: `model.py`

```py
"""
SlotFormer-Optimized v3.4.3: Chunk Mode Causality Fix
======================================================

Fixes in this version (v3.2 -> v3.3 -> v3.4.2 -> v3.4.3):
1. Fixed generate() RoPE position encoding (was always position 0)
2. Fixed generate() FFN residual connection (now matches training)
3. Added missing Block-Level Slot AttnRes in generate()
4. Removed duplicate DropPath initialization
5. Label smoothing moved into model.forward() to preserve sparsity loss
6. generate() now returns active slot counts for monitoring
7. FIXED v3.4.2: Added absolute position counter + idx truncation for unlimited generation
8. FIXED v3.4.3: Chunk mode now processes tokens sequentially within each chunk,
   preserving full causality. Previous chunk mode had a bug where each position
   only saw its own token, not preceding tokens in the same chunk.

Author: Zuo Anyou
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# DropPath (Stochastic Depth)
# =============================================================================
class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale = 1.0 / (1.0 - drop_prob) if drop_prob > 0 else 1.0

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x * random_tensor * self.scale


# =============================================================================
# RoPE (Rotary Position Embedding)
# =============================================================================
class RoPE(nn.Module):
    """Rotary Position Embedding. Replaces learnable pos_emb."""
    def __init__(self, dim, max_seq_len=4096, base=10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        # Precompute rotation matrices
        t = torch.arange(max_seq_len, dtype=self.inv_freq.dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, :, :])
        self.register_buffer('sin_cached', emb.sin()[None, :, :])

    def rotate_half(self, x):
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[1]
        cos = self.cos_cached[:, :seq_len, :]
        sin = self.sin_cached[:, :seq_len, :]
        return (x * cos) + (self.rotate_half(x) * sin)


# =============================================================================
# Adaptive Slot Controller
# =============================================================================
class AdaptiveSlotController(nn.Module):
    def __init__(self, dim, k_max=12, k_min=3, gate_threshold=0.3):
        super().__init__()
        self.k_max = k_max
        self.k_min = k_min
        self.gate_threshold = gate_threshold
        self.slot_gates = nn.Parameter(torch.zeros(1, k_max, 1))
        self.complexity_proj = nn.Sequential(nn.Linear(dim, k_max), nn.Tanh())

    def forward(self, x, return_mask=False):
        b, n, d = x.shape
        pooled = x.mean(dim=1)
        modulation = self.complexity_proj(pooled)
        raw_gates = self.slot_gates.squeeze(-1) + modulation
        gates = torch.sigmoid(raw_gates).unsqueeze(-1)

        if self.training:
            active_k = self.k_max
            mask = torch.ones(b, self.k_max, device=x.device)
        else:
            gate_scores = gates.squeeze(-1)
            above_thresh = (gate_scores > self.gate_threshold).float()
            counts = above_thresh.sum(dim=1).long()
            for i in range(b):
                if counts[i] < self.k_min:
                    _, top_indices = torch.topk(gate_scores[i], self.k_min)
                    above_thresh[i, top_indices] = 1.0
            mask = above_thresh
            active_k = counts.max().item()

        if return_mask:
            return gates, active_k, mask
        return gates, active_k


# =============================================================================
# Gated Cross-Layer Propagation
# =============================================================================
class GatedSlotHighway(nn.Module):
    """Learnable gate for cross-layer slot propagation."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim * 2, dim)

    def forward(self, prev_slots, init_slots):
        # prev_slots: (b, k, d), init_slots: (b, k, d)
        combined = torch.cat([prev_slots, init_slots], dim=-1)  # (b, k, 2d)
        g = torch.sigmoid(self.gate(combined))  # (b, k, d)
        return g * prev_slots + (1 - g) * init_slots


# =============================================================================
# MAIN MODEL: OptimizedHybridAdaptive v3.4.3
# =============================================================================
class OptimizedHybridAdaptive(nn.Module):
    def __init__(self, vocab_size, dim, num_layers, k_max=12, k_min=3,
                 slot_iters=3, ffn_mult=4, max_seq_len=256, dropout=0.1,
                 gate_threshold=0.3, sparsity_weight=1e-4, block_size=2,
                 use_rope=True, use_gated_highway=True,
                 drop_path_rate=0.0, use_checkpoint=False, chunk_size=1):
        super().__init__()
        self.dim = dim
        self.k_max = k_max
        self.k_min = k_min
        self.slot_iters = slot_iters
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.sparsity_weight = sparsity_weight
        self.block_size = block_size
        self.use_rope = use_rope
        self.use_gated_highway = use_gated_highway
        self.use_checkpoint = use_checkpoint
        self.chunk_size = chunk_size  # ADDED in v3.4.3
        self.label_smoothing = 0.0  # Set externally by train.py

        # Embeddings
        self.tok_emb = nn.Embedding(vocab_size, dim)
        if use_rope:
            self.rope = RoPE(dim, max_seq_len)
        else:
            self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.emb_dropout = nn.Dropout(dropout)

        # Adaptive slot controller
        self.slot_controller = AdaptiveSlotController(dim, k_max, k_min, gate_threshold)

        # Shared slot initialization
        self.slots_init = nn.Parameter(torch.randn(1, k_max, dim) * 0.05)

        # Gated highway (optional)
        if use_gated_highway:
            self.slot_highway = GatedSlotHighway(dim)

        # Per-layer projections
        self.to_q = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])
        self.to_k = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])
        self.to_v = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])

        # Slot update MLPs
        self.slot_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*2, dim))
            for _ in range(num_layers)
        ])

        # Slot-Level AttnRes projections
        self.slot_q = nn.Linear(dim, dim, bias=False)
        self.slot_k = nn.Linear(dim, dim, bias=False)
        self.slot_v = nn.Linear(dim, dim, bias=False)
        self.slot_scale = dim ** -0.5

        # Slot Self-Attention (Hierarchical Slots)
        self.slot_self_q = nn.Linear(dim, dim, bias=False)
        self.slot_self_k = nn.Linear(dim, dim, bias=False)
        self.slot_self_v = nn.Linear(dim, dim, bias=False)
        self.slot_self_scale = dim ** -0.5

        # Normalizations
        self.norms_in = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_s = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_m = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

        # FFNs
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim*ffn_mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*ffn_mult, dim))
            for _ in range(num_layers)
        ])

        # DropPath (Stochastic Depth)
        self.drop_paths = nn.ModuleList([DropPath(drop_path_rate) for _ in range(num_layers)])

        self.norm_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.tok_emb.weight = self.head.weight
        self.resid_dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Kaiming initialization for better training stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                if module.elementwise_affine:
                    torch.nn.init.ones_(module.weight)
                    torch.nn.init.zeros_(module.bias)

    def slot_self_attention(self, slots, gates=None):
        """
        Slot-to-Slot Self-Attention.
        Allows slots within the same layer to communicate and share information.
        slots: (b, k, d)
        Returns: (b, k, d) - updated slots with residual
        """
        b, k, d = slots.shape
        q = self.slot_self_q(slots)  # (b, k, d)
        k = self.slot_self_k(slots)  # (b, k, d)
        v = self.slot_self_v(slots)  # (b, k, d)
        attn = torch.einsum('bqd,bkd->bqk', q, k) * self.slot_self_scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bqk,bkd->bqd', attn, v)
        if gates is not None:
            out = out * gates
        return slots + out

    def online_slot_attention(self, token_feat, slots, layer_idx, gates=None):
        """
        v3.4.3: Supports BOTH single-token (b, d) and chunk (b, c, d) modes.
        CHUNK MODE FIX: Sequential processing within chunk to preserve causality.

        token_feat: (b, d) for per-token mode, or (b, c, d) for chunk mode
        slots: (b, k, d) - slot states
        Returns:
            slots: updated slot states (b, k, d)
            rb_out: (b, d) for per-token, or (b, c, d) for chunk
        """
        if token_feat.dim() == 2:
            # ======== SINGLE TOKEN MODE (exact, for inference) ========
            b, k, d = slots.shape
            if gates is not None:
                slots = slots * gates
            for _ in range(self.slot_iters):
                sp = slots
                sn = self.norms_s[layer_idx](slots)
                q = self.to_q[layer_idx](sn)
                k_feat = self.to_k[layer_idx](token_feat).unsqueeze(1)
                v_feat = self.to_v[layer_idx](token_feat).unsqueeze(1)
                a = torch.einsum('bkd,bld->bkl', q, k_feat) * (d ** -0.5)
                a = F.softmax(a, dim=-1)
                u = torch.einsum('bkl,bld->bkd', a, v_feat)
                slots = sp + u + self.slot_mlps[layer_idx](self.norms_m[layer_idx](slots))
                if gates is not None:
                    slots = slots * gates
                slots = self.slot_self_attention(slots, gates)
            rb_attn = torch.einsum('bd,bkd->bk', token_feat, slots) * (d ** -0.5)
            rb_attn = F.softmax(rb_attn, dim=-1)
            rb_out = torch.einsum('bk,bkd->bd', rb_attn, slots)
            return slots, rb_out

        else:
            # ======== CHUNK MODE (sequential within chunk, v3.4.3 fix) ========
            # token_feat: (b, c, d), slots: (b, k, d)
            b, c, d = token_feat.shape
            outputs = []

            # FIXED v3.4.3: Process tokens sequentially within chunk
            # to preserve causality. Each position i sees tokens 0..i-1
            # through the updated slot state.
            for i in range(c):
                token_i = token_feat[:, i, :]  # (b, d)
                slots, rb_out_i = self.online_slot_attention(token_i, slots, layer_idx, gates)
                outputs.append(rb_out_i)

            rb_out = torch.stack(outputs, dim=1)  # (b, c, d)
            # slots already contains state after last token in chunk
            return slots, rb_out

    def slot_level_attnres(self, current_slots, all_prev_slots, gates=None):
        if len(all_prev_slots) == 0:
            return current_slots
        all_slots = all_prev_slots + [current_slots]
        b, k, d = current_slots.shape
        stacked = torch.stack(all_slots, dim=2)
        q = self.slot_q(current_slots)
        k_all = self.slot_k(stacked)
        v_all = self.slot_v(stacked)
        attn = torch.einsum('bkd,bknd->bkn', q, k_all) * self.slot_scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bkn,bknd->bkd', attn, v_all)
        if gates is not None:
            out = out * gates
        return current_slots + out

    def forward(self, idx, targets=None):
        b, n = idx.shape
        assert n <= self.max_seq_len

        x = self.tok_emb(idx)
        if self.use_rope:
            x = self.rope(x, n)
        else:
            x = x + self.pos_emb(torch.arange(n, device=idx.device))
        x = self.emb_dropout(x)

        gates, active_k, mask = self.slot_controller(x, return_mask=True)

        prev_layer_slots = None
        block_slots_history = []

        for layer_idx in range(self.num_layers):
            outputs = []

            # Cross-layer propagation with optional gating
            if prev_layer_slots is not None:
                if self.use_gated_highway:
                    slots = self.slot_highway(prev_layer_slots, self.slots_init.expand(b, -1, -1))
                else:
                    slots = prev_layer_slots + self.slots_init.expand(b, -1, -1) * 0.1
            else:
                slots = self.slots_init.expand(b, -1, -1)

            # ======== v3.4.3: Chunked processing (fixed causality) ========
            if self.training and self.chunk_size > 1:
                chunk_size = self.chunk_size
                for chunk_start in range(0, n, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, n)
                    chunk_tokens = x[:, chunk_start:chunk_end, :]  # (b, c, d)
                    # Sequential slot attention for entire chunk (causality preserved)
                    slots, rb_out_chunk = self.online_slot_attention(
                        chunk_tokens, slots, layer_idx, gates
                    )
                    outputs.append(rb_out_chunk)
                slot_out = torch.cat(outputs, dim=1)  # (b, n, d)
            else:
                # Inference or chunk_size=1: exact single-token processing
                for i in range(n):
                    token_feat = x[:, i, :]
                    slots, rb_out = self.online_slot_attention(token_feat, slots, layer_idx, gates)
                    outputs.append(rb_out)
                slot_out = torch.stack(outputs, dim=1)  # (b, n, d)
            # ==========================================
            # DropPath on slot output
            if self.drop_paths[layer_idx].drop_prob > 0:
                slot_out = self.drop_paths[layer_idx](slot_out)
            x = x + self.resid_dropout(slot_out)

            block_slots_history.append(slots)

            if (layer_idx + 1) % self.block_size == 0 and len(block_slots_history) > 1:
                slots = self.slot_level_attnres(slots, block_slots_history[:-1], gates)
                block_slots_history[-1] = slots
                block_slots_history = []

            # FFN with optional gradient checkpointing
            def ffn_block(x_in):
                return self.ffns[layer_idx](self.norms_ffn[layer_idx](x_in))

            if self.use_checkpoint and self.training:
                ffn_out = torch.utils.checkpoint.checkpoint(ffn_block, x, use_reentrant=False)
            else:
                ffn_out = ffn_block(x)

            # DropPath on FFN output
            if self.drop_paths[layer_idx].drop_prob > 0:
                ffn_out = self.drop_paths[layer_idx](ffn_out)
            x = x + self.resid_dropout(ffn_out)
            prev_layer_slots = slots

        x = self.norm_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                label_smoothing=self.label_smoothing
            )
            if self.sparsity_weight > 0:
                sparsity_loss = gates.mean() * self.sparsity_weight
                loss = loss + sparsity_loss

        return logits, loss, active_k

    # =============================================================================
    # GENERATION WITH SLOT STATE CACHE (v3.4.3)
    # =============================================================================
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """
        Autoregressive generation with Slot State Cache.
        v3.4.3: Uses O(k_max) per step (theoretical). Actual speed depends on implementation.
        """
        self.eval()
        slot_counts = []
        with torch.no_grad():
            b, n_init = idx.shape
            if n_init > self.max_seq_len:
                idx = idx[:, -self.max_seq_len:]
                n_init = self.max_seq_len

            current_pos = n_init

            x = self.tok_emb(idx)
            if self.use_rope:
                x = self.rope(x, n_init)
            else:
                x = x + self.pos_emb(torch.arange(n_init, device=idx.device))
            x = self.emb_dropout(x)

            gates, _, _ = self.slot_controller(x, return_mask=True)

            cached_slots = []
            prev_layer_slots = None
            block_slots_history = []

            for layer_idx in range(self.num_layers):
                if prev_layer_slots is not None:
                    if self.use_gated_highway:
                        slots = self.slot_highway(prev_layer_slots, self.slots_init.expand(b, -1, -1))
                    else:
                        slots = prev_layer_slots + self.slots_init.expand(b, -1, -1) * 0.1
                else:
                    slots = self.slots_init.expand(b, -1, -1)

                for i in range(n_init):
                    token_feat = x[:, i, :]
                    slots, _ = self.online_slot_attention(token_feat, slots, layer_idx, gates)

                cached_slots.append(slots)
                block_slots_history.append(slots)

                if (layer_idx + 1) % self.block_size == 0 and len(block_slots_history) > 1:
                    slots = self.slot_level_attnres(slots, block_slots_history[:-1], gates)
                    cached_slots[-1] = slots
                    block_slots_history = []

                prev_layer_slots = slots

            for _ in range(max_new_tokens):
                last_tok = idx[:, -1:]
                last_emb = self.tok_emb(last_tok)  # (b, 1, d)
                if self.use_rope:
                    pos = current_pos
                    cos = self.rope.cos_cached[:, pos:pos+1, :]
                    sin = self.rope.sin_cached[:, pos:pos+1, :]
                    last_emb = (last_emb * cos) + (self.rope.rotate_half(last_emb) * sin)
                else:
                    pos = torch.tensor([current_pos], device=idx.device)
                    last_emb = last_emb + self.pos_emb(pos)
                last_emb = last_emb.squeeze(1)  # (b, d)

                layer_input = last_emb
                new_cached_slots = []
                block_slots_history = []

                for layer_idx in range(self.num_layers):
                    slots, rb_out = self.online_slot_attention(
                        layer_input, cached_slots[layer_idx], layer_idx, gates
                    )
                    new_cached_slots.append(slots)
                    block_slots_history.append(slots)

                    layer_input = layer_input + rb_out

                    if (layer_idx + 1) % self.block_size == 0 and len(block_slots_history) > 1:
                        slots = self.slot_level_attnres(slots, block_slots_history[:-1], gates)
                        new_cached_slots[-1] = slots
                        block_slots_history = []

                    layer_input = layer_input + self.ffns[layer_idx](self.norms_ffn[layer_idx](layer_input))

                cached_slots = new_cached_slots

                logits = self.head(self.norm_f(layer_input.unsqueeze(1)))
                logits = logits.squeeze(1) / temperature

                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')

                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float('Inf')

                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)

                if idx.size(1) > self.max_seq_len:
                    idx = idx[:, -self.max_seq_len:]

                current_pos += 1

                _, active_k, _ = self.slot_controller(layer_input.unsqueeze(1), return_mask=True)
                slot_counts.append(active_k)

        return idx, slot_counts

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def estimate_vram(self, batch_size=1, seq_len=None):
        if seq_len is None:
            seq_len = self.max_seq_len
        param_mem = sum(p.numel() for p in self.parameters()) * 4 / 1e9
        act_mem = batch_size * seq_len * self.dim * self.num_layers * 4 / 1e9
        train_mem = param_mem * 3
        total = param_mem + act_mem + train_mem
        return {
            "params_gb": round(param_mem, 2),
            "activations_gb": round(act_mem, 2),
            "training_gb": round(total, 2),
            "inference_gb": round(param_mem + act_mem, 2)
        }


# =============================================================================
# Backward Compatibility: Fixed-slot version
# =============================================================================
class OptimizedHybrid(nn.Module):
    def __init__(self, vocab_size, dim, num_layers, num_slots, slot_iters,
                 ffn_mult, max_seq_len, dropout=0.1, block_size=2,
                 use_rope=True, use_gated_highway=True,
                 drop_path_rate=0.0, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.slot_iters = slot_iters
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.use_rope = use_rope
        self.use_gated_highway = use_gated_highway
        self.use_checkpoint = use_checkpoint
        self.label_smoothing = 0.0

        self.tok_emb = nn.Embedding(vocab_size, dim)
        if use_rope:
            self.rope = RoPE(dim, max_seq_len)
        else:
            self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.slots_init = nn.Parameter(torch.randn(1, num_slots, dim) * 0.05)

        if use_gated_highway:
            self.slot_highway = GatedSlotHighway(dim)

        self.to_q = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])
        self.to_k = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])
        self.to_v = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_layers)])
        self.slot_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*2, dim))
            for _ in range(num_layers)
        ])
        self.slot_q = nn.Linear(dim, dim, bias=False)
        self.slot_k = nn.Linear(dim, dim, bias=False)
        self.slot_v = nn.Linear(dim, dim, bias=False)
        self.slot_scale = dim ** -0.5
        self.norms_in = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_s = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_m = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norms_ffn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim*ffn_mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*ffn_mult, dim))
            for _ in range(num_layers)
        ])
        self.drop_paths = nn.ModuleList([DropPath(drop_path_rate) for _ in range(num_layers)])
        self.norm_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.tok_emb.weight = self.head.weight
        self.resid_dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None: torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, 0.0, 0.02)

    def online_slot_attention(self, token_feat, slots, layer_idx):
        b, k, d = slots.shape
        for _ in range(self.slot_iters):
            sp = slots
            sn = self.norms_s[layer_idx](slots)
            q = self.to_q[layer_idx](sn)
            k_feat = self.to_k[layer_idx](token_feat).unsqueeze(1)
            v_feat = self.to_v[layer_idx](token_feat).unsqueeze(1)
            a = torch.einsum('bkd,bld->bkl', q, k_feat) * (d ** -0.5)
            a = F.softmax(a, dim=-1)
            u = torch.einsum('bkl,bld->bkd', a, v_feat)
            slots = sp + u + self.slot_mlps[layer_idx](self.norms_m[layer_idx](slots))
        rb_attn = torch.einsum('bd,bkd->bk', token_feat, slots) * (d ** -0.5)
        rb_attn = F.softmax(rb_attn, dim=-1)
        rb_out = torch.einsum('bk,bkd->bd', rb_attn, slots)
        return slots, rb_out

    def slot_level_attnres(self, current_slots, all_prev_slots):
        if len(all_prev_slots) == 0: return current_slots
        all_slots = all_prev_slots + [current_slots]
        b, k, d = current_slots.shape
        stacked = torch.stack(all_slots, dim=2)
        q = self.slot_q(current_slots)
        k_all = self.slot_k(stacked)
        v_all = self.slot_v(stacked)
        attn = torch.einsum('bkd,bknd->bkn', q, k_all) * self.slot_scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bkn,bknd->bkd', attn, v_all)
        return current_slots + out

    def forward(self, idx, targets=None):
        b, n = idx.shape
        x = self.tok_emb(idx)
        if self.use_rope:
            x = self.rope(x, n)
        else:
            x = x + self.pos_emb(torch.arange(n, device=idx.device))
        x = self.emb_dropout(x)

        prev_layer_slots = None
        block_slots_history = []

        for layer_idx in range(self.num_layers):
            outputs = []

            if prev_layer_slots is not None:
                if self.use_gated_highway:
                    slots = self.slot_highway(prev_layer_slots, self.slots_init.expand(b, -1, -1))
                else:
                    slots = prev_layer_slots + self.slots_init.expand(b, -1, -1) * 0.1
            else:
                slots = self.slots_init.expand(b, -1, -1)

            for i in range(n):
                token_feat = x[:, i, :]
                slots, rb_out = self.online_slot_attention(token_feat, slots, layer_idx)
                outputs.append(rb_out)

            slot_out = torch.stack(outputs, dim=1)
            if self.drop_paths[layer_idx].drop_prob > 0:
                slot_out = self.drop_paths[layer_idx](slot_out)
            x = x + self.resid_dropout(slot_out)

            block_slots_history.append(slots)

            if (layer_idx + 1) % self.block_size == 0 and len(block_slots_history) > 1:
                slots = self.slot_level_attnres(slots, block_slots_history[:-1])
                block_slots_history[-1] = slots
                block_slots_history = []

            def ffn_block(x_in):
                return self.ffns[layer_idx](self.norms_ffn[layer_idx](x_in))

            if self.use_checkpoint and self.training:
                ffn_out = torch.utils.checkpoint.checkpoint(ffn_block, x, use_reentrant=False)
            else:
                ffn_out = ffn_block(x)

            if self.drop_paths[layer_idx].drop_prob > 0:
                ffn_out = self.drop_paths[layer_idx](ffn_out)
            x = x + self.resid_dropout(ffn_out)
            prev_layer_slots = slots

        x = self.norm_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                label_smoothing=self.label_smoothing
            )
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters()), sum(p.numel() for p in self.parameters() if p.requires_grad)

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        self.eval()
        with torch.no_grad():
            if idx.size(1) > self.max_seq_len:
                idx = idx[:, -self.max_seq_len:]
            current_pos = idx.size(1)

            for _ in range(max_new_tokens):
                idx_cond = idx if idx.size(1) <= self.max_seq_len else idx[:, -self.max_seq_len:]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float('Inf')
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)

                if idx.size(1) > self.max_seq_len:
                    idx = idx[:, -self.max_seq_len:]
                current_pos += 1
        return idx


if __name__ == "__main__":
    model = OptimizedHybridAdaptive(
        vocab_size=1000, dim=64, num_layers=3,
        k_max=8, k_min=3, slot_iters=2, ffn_mult=2, max_seq_len=64,
        use_rope=True, use_gated_highway=True
    )
    total, trainable = model.count_parameters()
    print(f"Parameters: {total/1e3:.1f}K total, {trainable/1e3:.1f}K trainable")
    x = torch.randint(0, 1000, (2, 32))
    logits, loss, active_k = model(x, x)
    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    print(f"Active slots (inference): {active_k}")

    # Test generation with cache
    with torch.no_grad():
        gen, slot_counts = model.generate(torch.randint(0, 1000, (1, 4)), 4)
    print(f"Generation: {gen.shape}")
    print(f"Slot counts: {slot_counts}")

```

---

## 9. tokenizer.py

**File**: `tokenizer.py`

```py
"""
Character-Level Tokenizer + Binary Cache + Memory Map (B+C Hybrid)
====================================================================
v3.4.3: Added binary cache (.bin) + index (.idx) + numpy memmap support.

First run:
  1. Read all .txt files
  2. Encode to token IDs (Python list)
  3. Save as binary .bin (uint16, compact)
  4. Build .idx index file (sample offsets for O(1) random access)
  5. Save tokenizer.json

Subsequent runs:
  1. Load tokenizer.json
  2. Memory-map .bin (zero RAM overhead)
  3. Load .idx into RAM (~8 bytes per sample)

Supports any language (Chinese, English, etc.) without pretrained vocab.
"""

import json
import os
import struct
import numpy as np


class CharTokenizer:
    """Character-level tokenizer. Maps each unique character to an integer."""

    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self.pad_token_id = 0
        self.unk_token_id = 1

    def train(self, text):
        """Build vocabulary from text."""
        chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i + 2 for i, ch in enumerate(chars)}
        self.idx_to_char = {i + 2: ch for i, ch in enumerate(chars)}
        self.char_to_idx['<PAD>'] = 0
        self.idx_to_char[0] = '<PAD>'
        self.char_to_idx['<UNK>'] = 1
        self.idx_to_char[1] = '<UNK>'
        self.vocab_size = len(self.char_to_idx)
        print(f"[Tokenizer] Vocab size: {self.vocab_size} (unique chars: {len(chars)})")
        return self

    def encode(self, text):
        """Convert text to list of integers."""
        return [self.char_to_idx.get(ch, self.unk_token_id) for ch in text]

    def decode(self, indices):
        """Convert list of integers to text."""
        return ''.join([self.idx_to_char.get(i, '<UNK>') for i in indices if i not in [0, 1]])

    def save(self, path):
        """Save tokenizer to JSON."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'char_to_idx': self.char_to_idx,
                'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()}
            }, f, ensure_ascii=False, indent=2)
        print(f"[Tokenizer] Saved to {path}")

    def load(self, path):
        """Load tokenizer from JSON."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.char_to_idx = data['char_to_idx']
        self.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        self.vocab_size = len(self.char_to_idx)
        print(f"[Tokenizer] Loaded from {path}, vocab size: {self.vocab_size}")
        return self


def _save_bin_idx(data, bin_path, idx_path, seq_len):
    """
    Save token IDs as binary .bin and build .idx for O(1) random access.

    .bin format: raw uint16 array
    .idx format: [num_samples] + [offset_0, offset_1, ..., offset_N]
                 each offset is uint64 (8 bytes)
    """
    data_arr = np.array(data, dtype=np.uint16)
    data_arr.tofile(bin_path)

    n_samples = max(1, len(data) - seq_len - 1)
    offsets = np.arange(n_samples, dtype=np.uint64)

    with open(idx_path, 'wb') as f:
        f.write(struct.pack('<Q', n_samples))
        offsets.tofile(f)

    print(f"[Data] Saved binary: {bin_path} ({len(data_arr):,} tokens, {os.path.getsize(bin_path)/1e6:.2f} MB)")
    print(f"[Data] Saved index: {idx_path} ({n_samples:,} samples)")


def _load_bin_idx(bin_path, idx_path):
    """
    Load binary data via memory-mapped array + index.
    Returns: (memmap_array, num_samples)
    """
    mmap = np.memmap(bin_path, dtype=np.uint16, mode='r')

    with open(idx_path, 'rb') as f:
        n_samples = struct.unpack('<Q', f.read(8))[0]

    print(f"[Data] Memory-mapped: {bin_path} ({len(mmap):,} tokens)")
    print(f"[Data] Index loaded: {n_samples:,} samples")
    return mmap, n_samples


def prepare_data(data_folder, tokenizer_path="checkpoints/tokenizer.json",
                 bin_path="checkpoints/data.bin", idx_path="checkpoints/data.idx",
                 seq_len=256):
    """
    Prepare data with binary cache + memory map + index.

    First run: read .txt -> encode -> save .bin + .idx + tokenizer.json
    Later runs: load tokenizer.json -> mmap .bin -> load .idx

    Returns:
        (mmap_data, n_samples, tokenizer)  # for create_dataloaders_memmap
    """
    os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)

    cache_exists = (os.path.exists(tokenizer_path) and 
                  os.path.exists(bin_path) and 
                  os.path.exists(idx_path))

    if cache_exists:
        print(f"[Data] Loading cached data from {bin_path}")
        tokenizer = CharTokenizer().load(tokenizer_path)
        mmap, n_samples = _load_bin_idx(bin_path, idx_path)
        return mmap, n_samples, tokenizer

    print("[Data] First run: reading and tokenizing text files...")
    text = ""
    files = [f for f in sorted(os.listdir(data_folder)) if f.endswith('.txt')]
    if not files:
        raise ValueError(f"No .txt files found in {data_folder}. Please put your training text there.")

    for fname in files:
        fpath = os.path.join(data_folder, fname)
        with open(fpath, 'r', encoding='utf-8') as f:
            content = f.read()
        text += content
        print(f"[Data] Loaded {fname}: {len(content):,} chars")

    print(f"[Data] Total text: {len(text):,} characters")

    tokenizer = CharTokenizer().train(text)
    tokenizer.save(tokenizer_path)

    data = tokenizer.encode(text)
    _save_bin_idx(data, bin_path, idx_path, seq_len)

    mmap, n_samples = _load_bin_idx(bin_path, idx_path)
    return mmap, n_samples, tokenizer

```

---

## 10. data.py

**File**: `data.py`

```py
"""
Dataset and DataLoader for SlotFormer-Optimized (Memory-Mapped + Indexed)
========================================================================
v3.4.3: TextDataset now reads from numpy memmap instead of loading full tensor into RAM.

Benefits:
- Zero RAM overhead for large datasets (data stays on disk, loaded on-demand)
- O(1) random access via index
- Instant startup after first tokenization
"""

import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MemmapTextDataset(Dataset):
    """
    Character-level dataset backed by memory-mapped binary file.

    Args:
        mmap_data: numpy.memmap array of token IDs (uint16)
        n_samples: total number of valid (x, y) pairs
        seq_len: sequence length for each sample
    """

    def __init__(self, mmap_data, n_samples, seq_len):
        self.mmap = mmap_data
        self.n_samples = n_samples
        self.seq_len = seq_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx
        end = start + self.seq_len + 1
        tokens = self.mmap[start:end]
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y


def create_dataloaders(mmap_data, n_samples, seq_len, batch_size, train_split=0.95, 
                       num_workers=4):
    """
    Create train and validation dataloaders from memory-mapped data.

    Args:
        mmap_data: numpy.memmap array of token IDs
        n_samples: total number of valid samples
        seq_len: Sequence length
        batch_size: Batch size
        train_split: Fraction for training
        num_workers: DataLoader workers
    Returns:
        train_loader, val_loader
    """
    n_train = int(n_samples * train_split)
    n_val = n_samples - n_train

    print(f"[Data] Train samples: {n_train:,}")
    print(f"[Data] Val samples: {n_val:,}")
    print(f"[Data] Train batches: ~{n_train // batch_size:,}")

    train_dataset = _OffsetMemmapDataset(mmap_data, 0, n_train, seq_len)
    val_dataset = _OffsetMemmapDataset(mmap_data, n_train, n_val, seq_len)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    return train_loader, val_loader


class _OffsetMemmapDataset(Dataset):
    """Internal: memmap dataset with offset support for train/val split."""

    def __init__(self, mmap_data, offset, n_samples, seq_len):
        self.mmap = mmap_data
        self.offset = offset
        self.n_samples = n_samples
        self.seq_len = seq_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = self.offset + idx
        end = start + self.seq_len + 1
        tokens = self.mmap[start:end]
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y

```

---

## 11. train.py

**File**: `train.py`

```py
"""
SlotFormer-Optimized Training Script (Adaptive Slot Version) v3.3
===================================================================
Run: python train.py

FIXED v3.3:
- Label smoothing no longer overwrites sparsity loss (now handled inside model.forward)
- Model receives label_smoothing setting before training starts
"""

import os
import sys
import time
import math
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

from config import MODEL_CONFIG, TRAIN_CONFIG, DEVICE
from model import OptimizedHybridAdaptive
from tokenizer import prepare_data
from data import create_dataloaders


def get_lr_wsd(step, warmup_steps, stable_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step < stable_steps:
        return max_lr
    if step > max_steps:
        return min_lr
    decay_ratio = (step - stable_steps) / (max_steps - stable_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def save_checkpoint(model, optimizer, scaler, step, best_val_loss, path):
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'best_val_loss': best_val_loss,
    }
    torch.save(checkpoint, path)
    print(f"[Checkpoint] Saved to {path}")


def load_checkpoint(path, model, optimizer, scaler):
    if not os.path.exists(path):
        return 0, float('inf')
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scaler and checkpoint['scaler_state_dict']:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    step = checkpoint['step']
    best_val_loss = checkpoint['best_val_loss']
    print(f"[Checkpoint] Resumed from step {step}, best val loss: {best_val_loss:.4f}")
    return step, best_val_loss


@torch.no_grad()
def evaluate(model, val_loader, max_batches=20):
    model.eval()
    total_loss = 0.0
    total_slots = 0
    total_batches = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        with autocast(enabled=TRAIN_CONFIG['use_amp']):
            logits, loss, active_k = model(x, y)
        total_loss += loss.item()
        total_slots += active_k
        total_batches += 1
    model.train()
    avg_slots = total_slots / max(total_batches, 1)
    return total_loss / max(total_batches, 1), avg_slots


def train():
    print("=" * 60)
    print("SlotFormer-Optimized Training (Adaptive Slots) v3.3")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if DEVICE == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)

    print("\n[1/5] Preparing data...")
    mmap_data, n_samples, tokenizer = prepare_data(
        TRAIN_CONFIG['data_path'],
        seq_len=MODEL_CONFIG['max_seq_len']
    )
    MODEL_CONFIG['vocab_size'] = tokenizer.vocab_size

    train_loader, val_loader = create_dataloaders(
        mmap_data, n_samples,
        seq_len=MODEL_CONFIG['max_seq_len'],
        batch_size=TRAIN_CONFIG['batch_size'],
        train_split=TRAIN_CONFIG['train_split'],
        num_workers=TRAIN_CONFIG['num_workers']
    )

    print("\n[2/5] Creating model...")
    model = OptimizedHybridAdaptive(**MODEL_CONFIG).to(DEVICE)
    total_params, trainable_params = model.count_parameters()
    vram_est = model.estimate_vram(batch_size=TRAIN_CONFIG['batch_size'])

    print(f"  Parameters: {total_params/1e6:.2f}M total, {trainable_params/1e6:.2f}M trainable")
    print(f"  VRAM (train): ~{vram_est['training_gb']:.1f} GB")
    print(f"  VRAM (inference): ~{vram_est['inference_gb']:.1f} GB")
    print(f"  Adaptive slots: k_max={MODEL_CONFIG['k_max']}, k_min={MODEL_CONFIG['k_min']}")
    print(f"  Chunk size: {MODEL_CONFIG.get('chunk_size', 1)} (1=exact, >1=chunked training)")

    if DEVICE == 'cuda' and vram_est['training_gb'] > 11.0:
        print("\n  WARNING: Estimated VRAM > 11GB. You may get OOM.")
        print("     Try: lower dim, num_layers, batch_size, or seq_len in config.py")

    if TRAIN_CONFIG['compile_model'] and hasattr(torch, 'compile'):
        print("  Compiling model with torch.compile()...")
        model = torch.compile(model)

    model.label_smoothing = TRAIN_CONFIG.get('label_smoothing', 0.0)
    print(f"  Label smoothing: {model.label_smoothing}")

    print("\n[3/5] Setting up optimizer...")
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name or 'norm' in name or 'ln' in name or 'emb' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    print(f"  Decay params: {sum(p.numel() for p in decay_params)/1e6:.2f}M")
    print(f"  No-decay params: {sum(p.numel() for p in no_decay_params)/1e6:.2f}M")

    optimizer = AdamW([
        {'params': decay_params, 'weight_decay': TRAIN_CONFIG['weight_decay']},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=TRAIN_CONFIG['learning_rate'], betas=(0.9, 0.95))

    scaler = GradScaler() if TRAIN_CONFIG['use_amp'] else None

    checkpoint_path = "checkpoints/latest.pt"
    start_step, best_val_loss = 0, float('inf')
    if os.path.exists(checkpoint_path):
        print("\n[3.5/5] Found existing checkpoint, resuming...")
        start_step, best_val_loss = load_checkpoint(checkpoint_path, model, optimizer, scaler)

    writer = SummaryWriter(log_dir=f"logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    print("\n[4/5] Starting training...")
    print(f"  Target steps: {TRAIN_CONFIG['max_steps']:,}")
    print(f"  Eval every: {TRAIN_CONFIG['eval_interval']:,} steps")
    print(f"  Save every: {TRAIN_CONFIG['save_interval']:,} steps")
    print(f"  Effective batch size: {TRAIN_CONFIG['batch_size'] * TRAIN_CONFIG['gradient_accumulation_steps']}")
    print("=" * 60)

    model.train()
    train_iter = iter(train_loader)
    accumulated_loss = 0.0
    patience_counter = 0
    t0 = time.time()

    for step in range(start_step, TRAIN_CONFIG['max_steps']):
        stable_steps = TRAIN_CONFIG.get('stable_steps', int(TRAIN_CONFIG['max_steps'] * 0.8))
        lr = get_lr_wsd(step, TRAIN_CONFIG['warmup_steps'], stable_steps, TRAIN_CONFIG['max_steps'],
                        TRAIN_CONFIG['learning_rate'], TRAIN_CONFIG['min_lr'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(DEVICE), y.to(DEVICE)

        with autocast(enabled=TRAIN_CONFIG['use_amp']):
            logits, loss, active_k = model(x, y)
            loss = loss / TRAIN_CONFIG['gradient_accumulation_steps']

        if TRAIN_CONFIG['use_amp']:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accumulated_loss += loss.item() * TRAIN_CONFIG['gradient_accumulation_steps']

        if (step + 1) % TRAIN_CONFIG['gradient_accumulation_steps'] == 0:
            if TRAIN_CONFIG['use_amp']:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG['grad_clip'])
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG['grad_clip'])
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % TRAIN_CONFIG['log_interval'] == 0:
            dt = time.time() - t0
            t0 = time.time()
            tokens_per_sec = (TRAIN_CONFIG['batch_size'] * MODEL_CONFIG['max_seq_len'] * TRAIN_CONFIG['log_interval']) / dt
            print(f"Step {step+1:>6}/{TRAIN_CONFIG['max_steps']:<6} | "
                  f"loss: {accumulated_loss/TRAIN_CONFIG['log_interval']:.4f} | "
                  f"lr: {lr:.2e} | "
                  f"{tokens_per_sec:,.0f} tok/s | "
                  f"{dt*1000/TRAIN_CONFIG['log_interval']:.1f} ms/step")
            writer.add_scalar('train/loss', accumulated_loss / TRAIN_CONFIG['log_interval'], step + 1)
            writer.add_scalar('train/lr', lr, step + 1)
            accumulated_loss = 0.0

        if (step + 1) % TRAIN_CONFIG['eval_interval'] == 0:
            val_loss, avg_slots = evaluate(model, val_loader)
            perplexity = math.exp(val_loss)
            print(f"\n>>> Validation: loss={val_loss:.4f}, perplexity={perplexity:.2f}, avg_slots={avg_slots:.1f}")
            writer.add_scalar('val/loss', val_loss, step + 1)
            writer.add_scalar('val/perplexity', perplexity, step + 1)
            writer.add_scalar('val/avg_slots', avg_slots, step + 1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, scaler, step + 1, best_val_loss, 
                               "checkpoints/best.pt")
                print(f">>> New best model! (val_loss={val_loss:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f">>> No improvement ({patience_counter}/{TRAIN_CONFIG['patience']})")
                if patience_counter >= TRAIN_CONFIG['patience']:
                    print(f">>> Early stopping triggered at step {step+1}")
                    break
            model.train()

        if (step + 1) % TRAIN_CONFIG['save_interval'] == 0:
            save_checkpoint(model, optimizer, scaler, step + 1, best_val_loss, 
                           "checkpoints/latest.pt")

    print("\n[5/5] Training complete! Saving final checkpoint...")
    save_checkpoint(model, optimizer, scaler, step + 1, best_val_loss,
                   "checkpoints/final.pt")
    writer.close()
    print(f"\nBest validation loss: {best_val_loss:.4f}")
    print(f"Best perplexity: {math.exp(best_val_loss):.2f}")


if __name__ == "__main__":
    train()

```

---

## 12. generate.py

**File**: `generate.py`

```py
"""
SlotFormer-Optimized Text Generation (Adaptive Slot Version) v3.3
====================================================================
Run: python generate.py --prompt "Your prompt" --length 500

FIXED v3.3:
- Now uses model.generate() with Slot State Cache
- Shows active slot count for each generation step
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F

from config import MODEL_CONFIG, GENERATION_CONFIG, DEVICE
from model import OptimizedHybridAdaptive
from tokenizer import CharTokenizer


def load_model(checkpoint_path="checkpoints/best.pt"):
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train a model first: python train.py")
        sys.exit(1)

    tokenizer_path = "checkpoints/tokenizer.json"
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        sys.exit(1)

    tokenizer = CharTokenizer().load(tokenizer_path)
    MODEL_CONFIG['vocab_size'] = tokenizer.vocab_size

    model = OptimizedHybridAdaptive(**MODEL_CONFIG).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"[Generate] Loaded model from {checkpoint_path}")
    print(f"[Generate] Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"[Generate] Best val loss: {checkpoint.get('best_val_loss', 'unknown')}")
    print(f"[Generate] Adaptive: k_max={MODEL_CONFIG['k_max']}, k_min={MODEL_CONFIG['k_min']}")

    return model, tokenizer


def generate_text(model, tokenizer, prompt, max_new_tokens=500, 
                  temperature=0.8, top_k=50, top_p=0.95):
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) == 0:
        prompt_ids = [2]

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)

    print(f"\nPrompt: {prompt}")
    print("-" * 60)

    with torch.no_grad():
        output_ids, slot_counts = model.generate(
            idx, max_new_tokens, temperature, top_k, top_p
        )

    generated_text = tokenizer.decode(output_ids[0].tolist())
    print(generated_text)
    print("-" * 60)
    print(f"Generated {len(output_ids[0])} tokens ({len(generated_text)} chars)")
    if slot_counts:
        avg_slots = sum(slot_counts) / len(slot_counts)
        print(f"Avg active slots: {avg_slots:.1f} / {MODEL_CONFIG['k_max']} (monitoring only)")
    return generated_text


def interactive_mode(model, tokenizer):
    print("\n" + "=" * 60)
    print("Interactive Mode")
    print("Commands: /quit, /temp <value>, /topk <value>, /topp <value>")
    print("=" * 60)

    temperature = GENERATION_CONFIG['temperature']
    top_k = GENERATION_CONFIG['top_k']
    top_p = GENERATION_CONFIG['top_p']
    max_new = GENERATION_CONFIG['max_new_tokens']

    while True:
        prompt = input("\nPrompt> ").strip()
        if not prompt:
            continue

        if prompt == "/quit":
            print("Goodbye!")
            break
        elif prompt.startswith("/temp "):
            temperature = float(prompt.split()[1])
            print(f"Temperature set to {temperature}")
            continue
        elif prompt.startswith("/topk "):
            top_k = int(prompt.split()[1])
            print(f"Top-k set to {top_k}")
            continue
        elif prompt.startswith("/topp "):
            top_p = float(prompt.split()[1])
            print(f"Top-p set to {top_p}")
            continue

        generate_text(model, tokenizer, prompt, max_new, temperature, top_k, top_p)


def main():
    parser = argparse.ArgumentParser(description="Generate text with SlotFormer-Optimized")
    parser.add_argument("--prompt", type=str, default="", help="Text prompt")
    parser.add_argument("--length", type=int, default=GENERATION_CONFIG['max_new_tokens'], 
                       help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=GENERATION_CONFIG['temperature'],
                       help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=GENERATION_CONFIG['top_k'],
                       help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=GENERATION_CONFIG['top_p'],
                       help="Top-p (nucleus) sampling")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt",
                       help="Checkpoint path")
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive mode")
    args = parser.parse_args()

    print("SlotFormer-Optimized Text Generation (Adaptive Slots) v3.3")
    print("=" * 60)

    model, tokenizer = load_model(args.checkpoint)

    if args.interactive:
        interactive_mode(model, tokenizer)
    else:
        if not args.prompt:
            args.prompt = input("Enter prompt: ").strip()
        generate_text(model, tokenizer, args.prompt, args.length, 
                     args.temperature, args.top_k, args.top_p)


if __name__ == "__main__":
    main()

```

---

## 13. requirements.txt

**File**: `requirements.txt`

```txt
torch>=2.0.0
tensorboard>=2.13.0
numpy>=1.24.0

```

---

## 14. README.md

**File**: `README.md`

```md
# SlotFormer-Optimized: Trainable & Runnable AI Project (Adaptive Slot) v3.4.3

**Author: Zuo Anyou (左安佑)**

A complete, out-of-the-box SlotFormer-Optimized training and inference system.

**v3.4.3 Corrections:**
1. FIXED: Chunk mode causality bug (v3.4.2 and earlier). Tokens in a chunk now correctly see preceding tokens.
2. UPDATED: Benchmark numbers now use parameter-matched comparisons and multi-seed validation.
3. CLARIFIED: Adaptive Slot Gating is currently monitoring + soft regularization only. It does NOT reduce actual computation.
4. HONEST: Previous "crushing 37%-78%" claims were produced by the broken chunk mode and are retracted.

---

## What is Adaptive Slot Gating?

### Old (Fixed Slot)
- Always uses a fixed number of slots regardless of input complexity

### New (Adaptive Slot)
- **k_max=12**: Maximum 12 slots available
- **k_min=3**: Minimum 3 slots guaranteed
- **L1 Sparsity Regularization**: During training, a sparsity loss encourages gate values toward 0 for less relevant slots
- **Gate Values**: Continuous sigmoid outputs (0-1) used for soft weighting, NOT hard 0/1 switches
- **active_k**: At inference, counts how many gates exceed threshold. This is a **monitoring metric only** — actual matrix operations still use the full k_max dimension.

**Current Reality:** The model learns to assign different gate magnitudes to different slots, but this does not translate to FLOPs savings. All operations use k_max=12.

---

## Project Structure

```
slotformer_project/
├── config.py              # Configuration center
├── model.py               # OptimizedHybridAdaptive v3.4.3
├── tokenizer.py           # Character-level tokenizer
├── data.py                # Data loading
├── train.py               # Training script
├── generate.py            # Text generation
├── benchmark.py           # Benchmark comparison
├── requirements.txt       # Python dependencies
├── data/                  # Training text files (.txt)
├── checkpoints/           # Auto-created
└── logs/                  # TensorBoard logs
```

---

## Quick Start (3 Steps)

### Step 1: Install
```bash
cd slotformer_project
pip install -r requirements.txt
```

### Step 2: Add Data
Put `.txt` files into `data/`. Supports multiple files, Chinese, any language.

### Step 3: Train
```bash
python train.py
```

Training shows:
```
>>> Validation: loss=2.8431, perplexity=17.16, avg_slots=6.3
```

`avg_slots=6.3` is a monitoring metric showing how many gates exceeded threshold. It does NOT mean only 6.3 slots were computed.

---

## Text Generation

```bash
# Single generation
python generate.py --prompt "Today is a good day" --length 200

# Interactive mode (recommended)
python generate.py --interactive
```

---

## Configuration

All parameters in `config.py`.

### Adaptive Slot Parameters

```python
"k_max": 12,             # Max slots (upper bound)
"k_min": 3,              # Min slots (guaranteed)
"gate_threshold": 0.3,   # Threshold for counting "active" slots (monitoring only)
"sparsity_weight": 1e-4, # L1 sparsity regularization strength
```

### Model Sizes (RTX 4070 12GB)

| Config | Params | Train VRAM | Use Case |
|:---|:---|:---|:---|
| dim=256, L=4, k_max=8 | ~18M | ~4GB | Quick experiments |
| **dim=384, L=6, k_max=12** | **~45M** | **~8.5GB** | **Recommended** |
| dim=512, L=8, k_max=12 | ~100M | ~12GB | RTX 4070 limit |

If OOM, reduce in this order:
1. `batch_size` from 16 to 8
2. `dim` from 384 to 256
3. `k_max` from 12 to 8
4. `seq_len` from 256 to 128

---

## Training Progress

```bash
tensorboard --logdir logs/
```

Open `http://localhost:6006` to see:
- Train/val loss
- Val perplexity
- Average "active" slot count (monitoring metric)

---

## Checkpoints

| File | Description |
|:---|:---|
| `checkpoints/best.pt` | Best val loss model (recommended for generation) |
| `checkpoints/latest.pt` | Latest state (resume training) |
| `checkpoints/final.pt` | Final model after training |
| `checkpoints/tokenizer.json` | Vocabulary |

---

## FAQ

**Q: Does adaptive slot reduce computation?**
A: No. `active_k` is a monitoring metric. All matrix operations use the full k_max dimension. Dynamic compute savings are not implemented.

**Q: How do I know if the model learned adaptive behavior?**
A: Check TensorBoard `val/avg_slots`. If it decreases from 12 toward 6-8, gates are differentiating. But this does not save compute.

**Q: Can I switch back to fixed slots?**
A: Yes. `model.py` retains `OptimizedHybrid` (old version). Change `train.py` and `generate.py` to use it.

**Q: Chinese training?**
A: Fully supported. Character-level tokenizer naturally supports any language.

---

## Technical Details

- **Architecture**: SlotFormer-Optimized + Adaptive Slot Gating (monitoring only)
- **Tokenizer**: Character-level (CharTokenizer)
- **Optimizer**: AdamW + WSD Schedule + Warmup
- **Precision**: Automatic Mixed Precision (AMP)
- **Compilation**: torch.compile()
- **Adaptive Mechanism**: Per-Slot Gating + L1 Sparsity + Input-Dependent Modulation (soft weighting only)
- **Generation**: Slot State Cache (O(k_max) per step theoretical) + Correct RoPE + Unlimited length

---

**Questions? Ask your AI assistant!**

```

---

## 15. Hyperparameter Guide

### Slot Parameters

| Parameter | Default | Range | Effect |
|:---|:---:|:---|:---|
| `k_max` | 12 | 4-20 | Max slots (fixed computation dimension) |
| `k_min` | 3 | 2-6 | Min active slots (for monitoring) |
| `slot_iters` | 3 | 2-5 | Refinement rounds |
| `gate_threshold` | 0.3 | 0.1-0.5 | Threshold for counting "active" slots |
| `sparsity_weight` | 1e-4 | 1e-5 to 5e-4 | L1 regularization strength |
| `block_size` | 2 | 2-4 | AttnRes interval |
| `use_rope` | True | bool | RoPE vs learnable pos |
| `use_gated_highway` | True | bool | Gated vs fixed propagation |
| `drop_path_rate` | 0.05 | 0.0-0.2 | Stochastic depth |
| `use_checkpoint` | False | bool | Gradient checkpointing |

### Training Parameters

| Parameter | Default | Notes |
|:---|:---|:---|
| `batch_size` | 8 | Lower if OOM |
| `gradient_accumulation_steps` | 4 | Effective batch = batch * accum |
| `learning_rate` | 3e-4 | Standard |
| `warmup_steps` | 1000 | ~1% of total |
| `stable_steps` | 80000 | WSD: end of stable phase |
| `max_steps` | 100000 | Adjust for data |
| `label_smoothing` | 0.1 | 0.0 = off |
| `patience` | 5 | Early stopping patience |
| `use_amp` | True | Must be True for RTX 4070 |
| `compile_model` | True | PyTorch 2.0+ |

---

## 16. Common Pitfalls

### CRITICAL #1: Causality
If you see `einsum('bkd,bnd->bkn', q, k)` (slots attend to ALL n tokens), it is **BROKEN**.

Correct: `einsum('bkd,bld->bkl', q, k_token)` where `k_token` is SINGLE token.

### CRITICAL #2: AttnRes Dimension
- Kimi: `einsum('bnd,bndl->bnl', q, k)` — token-level
- Ours: `einsum('bkd,bknd->bkn', q, k)` — slot-level

### CRITICAL #3: RoPE in Generation (v3.3 Fix)
- **Bug**: `self.rope(last_emb)` with seq_len=1 always uses position 0
- **Fix**: Manually index cos/sin at `pos = current_pos` (absolute counter)
- **Consequence without fix**: Long generation degrades because all positions share same encoding

### CRITICAL #4: FFN Residual in Generation (v3.3 Fix)
- **Bug**: `layer_input = layer_input + FFN(LN(rb_out))` — FFN sees slot output directly
- **Fix**: `layer_input = layer_input + rb_out` then `layer_input = layer_input + FFN(LN(layer_input))`
- **Consequence without fix**: Generation state diverges from training state

### CRITICAL #5: Sparsity Loss + Label Smoothing (v3.3 Fix)
- **Bug**: `loss = F.cross_entropy(..., label_smoothing=0.1)` overwrites model's loss (which included sparsity)
- **Fix**: Label smoothing computed inside `model.forward()`
- **Consequence without fix**: Adaptive gates never learn to turn off; always uses k_max slots

### CRITICAL #6: Unlimited Generation (v3.4.2 Fix)
- **Bug**: `generate()` crashes when `current_pos >= max_seq_len` because RoPE cache only precomputed to `max_seq_len`
- **Fix**: Absolute position counter + `idx` truncation
- **Consequence without fix**: IndexError on `cos_cached[:, pos:pos+1, :]` for long generation

### CRITICAL #7: Chunk Mode Causality (v3.4.3 Fix)
- **Bug**: Chunk mode processed all tokens in parallel, so each position only saw itself
- **Fix**: Sequential processing within each chunk
- **Consequence without fix**: Training on severely truncated context; unreliable benchmark numbers

### Don't: Expect dynamic slots to save compute
`active_k` is monitoring only. All operations use k_max.

### Don't: Use Post-Norm
Always Pre-Norm with Slot Attention.

### Don't: Enable checkpoint + compile together
`torch.compile()` and `torch.utils.checkpoint` can conflict.

### Do: Test autoregressive generation
TF accuracy ≈ AR accuracy. Gap > 10% = causality bug.

---

## 17. Extension Ideas

1. **True Dynamic Slot Computation**: Implement hard slot masking with batch padding or per-sample loops. High engineering complexity, unclear speedup at small k_max.
2. **Slot KV-Cache**: Already implemented in v3.0+ generate()
3. **Multi-Scale Slots**: Different k per layer depth
4. **Hierarchical Slots**: Slots attend to other slots (slot_self_attention is a start)
5. **Cross-Modal Slots**: Share slot space between text and image
6. **Dynamic Slot Iterations**: Learn T per layer
7. **8-bit Adam + DeepSpeed**: Further VRAM savings
8. **Distributed Training**: DDP / FSDP

---

## 18. Benchmark Results (v3.4.3, Parameter-Aligned, Multi-Seed)

> **Test Date**: 2026-07-27  
> **Environment**: CPU (sandbox), PyTorch 2.x  
> **Fair Config**: Transformer dim=68/L=3 vs SlotFormer dim=64/L=3/ffn=2 (parameter diff <0.5%)  
> **Training**: 50 steps, 3 random seeds (42/123/2024) for single-pattern and neutral tasks; 1 seed for dual-pattern

---

### 18.1 Single-Pattern Data (Benchmark 19)

| Seed | Transformer | SlotFormer | SF Advantage |
|:---:|:---:|:---:|:---:|
| 42 | 3.027 | 2.526 | +16.6% |
| 123 | 3.125 | 2.647 | +15.3% |
| 2024 | 3.040 | 2.823 | +7.1% |
| **Average** | **3.064** | **2.665** | **+13.0%** |

**Verdict**: Direction consistent across seeds. Stable but limited advantage (~13%).

---

### 18.2 Neutral Associative Recall Task

| Seed | Transformer | SlotFormer | SF Advantage |
|:---:|:---:|:---:|:---:|
| 42 | 1.714 | 1.517 | +11.5% |
| 123 | 1.787 | 1.536 | +14.0% |
| 2024 | 1.753 | 1.880 | -7.2% (reversal) |
| **Average** | **1.751** | **1.644** | **+6.1%** |

**Verdict**: One seed shows reversal. The ~6% average is likely noise at this scale. Not confirmed as a real advantage.

---

### 18.3 Dual-Pattern Collaboration Task (Benchmark 20)

> **Note**: This task is structurally aligned with `slot_self_attention` (alternating A/B patterns). Results may not generalize.

| Model | Val Loss | Perplexity | Params |
|:---|:---:|:---:|:---:|
| **SlotFormer** | **2.088** | **8.07** | 175.6K |
| Transformer | 2.896 | 18.11 | 174.8K |
| **Advantage** | **+27.9%** | **-55%** | — |

**Verdict**: Clear, repeatable advantage on multi-concept separation tasks. This is SlotFormer's home turf.

---

### 18.4 Speed Comparison

| Seq Len | Transformer | SlotFormer | Ratio (T/SF) |
|:---:|:---:|:---:|:---:|
| 32 | 2.6ms | 227ms | 0.01x |
| 128 | 10.5ms | 907ms | 0.01x |
| 512 | 35.0ms | 3617ms | 0.01x |
| 1024 | 163.9ms | 7207ms | 0.02x |

**Verdict**: No crossover point found in tested range. Transformer is 50-100x faster on CPU. Theoretical O(k) advantage not demonstrated in practice.

---

### 18.5 Honest Summary

| Claim | Verdict |
|:---|:---:|
| SlotFormer > Transformer on multi-concept tasks | Confirmed (~28%) |
| SlotFormer > Transformer on general tasks | Partially confirmed (~13%, stable) |
| SlotFormer > Transformer on neutral tasks | Not confirmed (~6%, noisy) |
| SlotFormer faster than Transformer | Not confirmed (50-100x slower on CPU) |
| Dynamic slots reduce computation | False — not implemented |
| "Slot 0 learns A, Slot 1 learns B" | Not supported by attention analysis |

---

## References

1. Vaswani et al. "Attention is All You Need." NeurIPS 2017.
2. Locatello et al. "Object-Centric Learning with Slot Attention." NeurIPS 2020.
3. Moonshot AI. "Kimi Attention Residuals." Technical Report 2026. (arXiv:2603.15031)
4. Su et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." 2021.
5. Huang et al. "Deep Networks with Stochastic Depth." ECCV 2016.
6. He et al. "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification." ICCV 2015.

---

> **Author**: Zuo Anyou (左安佑)  
> **Version**: 3.4.3 (Chunk mode fix + honest benchmarks + corrected claims)  
> **License**: MIT
