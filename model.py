"""Causal Music Transformer from scratch in PyTorch (RMSNorm + RoPE + SwiGLU)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int = 274
    ctx_len: int = 256
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.08


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f * norm * self.weight.float()).to(x.dtype)


def precompute_rope(head_dim: int, max_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)  # (T, head_dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[start_pos : start_pos + T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[start_pos : start_pos + T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_attn: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin, start_pos=start_pos)
        k = apply_rope(k, cos, sin, start_pos=start_pos)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_kv = (k, v) if use_cache else None
        T_q = q.size(2)
        T_k = k.size(2)

        if return_attn:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = (q @ k.transpose(-2, -1)) * scale
            q_pos = torch.arange(T_q, device=x.device).unsqueeze(1)
            k_pos = torch.arange(T_k, device=x.device).unsqueeze(0)
            mask = k_pos > (T_k - T_q + q_pos)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = attn @ v
        else:
            attn = None
            dropout_p = self.dropout if self.training else 0.0
            if kv_cache is None:
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=dropout_p,
                    is_causal=True,
                )
            elif T_q == 1:
                # Avoid SDPA bug with is_causal=True when T_q=1 and T_k>1.
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
            else:
                q_pos = torch.arange(T_q, device=x.device).unsqueeze(1)
                k_pos = torch.arange(T_k, device=x.device).unsqueeze(0)
                attn_mask = k_pos <= (T_k - T_q + q_pos)
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=False,
                )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        if not use_cache and kv_cache is None:
            return out, attn
        return out, attn, new_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        a_out, attn = self.attn(self.norm1(x), cos, sin, return_attn=return_attn)
        x = x + self.drop(a_out)
        x = x + self.mlp(self.norm2(x))
        return x, attn

    def forward_with_cache(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        a_out, _, new_kv = self.attn(
            self.norm1(x),
            cos,
            sin,
            return_attn=False,
            kv_cache=kv_cache,
            start_pos=start_pos,
            use_cache=True,
        )
        assert new_kv is not None
        x = x + self.drop(a_out)
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class MusicTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.ctx_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.mlp.w2.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attns: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        x = self.drop(self.tok_emb(idx))
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            x, attn = blk(x, self.rope_cos, self.rope_sin, return_attn=return_attns)
            if return_attns and attn is not None:
                attns.append(attn)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, attns

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.drop(self.tok_emb(idx))
        new_past_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            kv_i = past_kv[i] if past_kv is not None else None
            x, new_kv = blk.forward_with_cache(
                x,
                self.rope_cos,
                self.rope_sin,
                kv_cache=kv_i,
                start_pos=start_pos,
            )
            new_past_kv.append(new_kv)
        logits = self.lm_head(self.norm(x))
        return logits, new_past_kv

    @staticmethod
    def _sample_next_token(
        logits_1d: torch.Tensor,
        temperature: float,
        top_p: float,
        generator: torch.Generator | None,
    ) -> int:
        scaled = logits_1d / max(temperature, 1e-4)
        scaled[0] = float("-inf")  # never sample PAD
        scaled[1] = float("-inf")  # never sample BOS
        probs = F.softmax(scaled, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = cum - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            pick = torch.multinomial(sorted_probs, 1, generator=generator).item()
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, 1, generator=generator).item())

    @torch.no_grad()
    def generate(
        self,
        prompt: list[int],
        max_new_tokens: int = 512,
        temperature: float = 0.95,
        top_p: float = 0.92,
        seed: int | None = None,
        use_cache: bool = True,
    ) -> list[int]:
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            if seed is not None:
                g = torch.Generator(device=device)
                g.manual_seed(seed)
            else:
                g = None
            seq = list(prompt)
            if max_new_tokens <= 0:
                return seq

            if use_cache:
                ctx_t = torch.tensor([seq[-self.cfg.ctx_len:]], dtype=torch.long, device=device)
                logits, past_kv = self.forward_with_cache(ctx_t, past_kv=None, start_pos=0)
                stride = min(64, max(1, self.cfg.ctx_len // 4))
                keep_len = max(1, self.cfg.ctx_len - stride)
                for step in range(max_new_tokens):
                    nxt = self._sample_next_token(logits[0, -1], temperature, top_p, g)
                    seq.append(nxt)
                    if step + 1 < max_new_tokens:
                        cache_len = past_kv[0][0].size(2)
                        if cache_len >= self.cfg.ctx_len:
                            tail = seq[-keep_len:]
                            tail_t = torch.tensor([tail], dtype=torch.long, device=device)
                            logits, past_kv = self.forward_with_cache(tail_t, past_kv=None, start_pos=0)
                        else:
                            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                            logits, past_kv = self.forward_with_cache(nxt_t, past_kv=past_kv, start_pos=cache_len)
                return seq

            for _ in range(max_new_tokens):
                ctx = torch.tensor([seq[-self.cfg.ctx_len:]], dtype=torch.long, device=device)
                logits, _, _ = self(ctx)
                nxt = self._sample_next_token(logits[0, -1], temperature, top_p, g)
                seq.append(nxt)
            return seq
        finally:
            self.train(was_training)
