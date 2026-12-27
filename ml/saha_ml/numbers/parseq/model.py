# Scene Text Recognition Model Hub
# Copyright 2022 Darwin Bautista
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for this project (see NOTICE): PARSeq's model, modules and tokenizer from
# https://github.com/baudm/parseq (commit 1902db0), in one file; its training step is in
# saha_ml/numbers/tune.py.
"""PARSeq (Bautista and Atienza, ECCV 2022): a scene text recogniser, used to read shirt numbers."""

from __future__ import annotations

import copy
import math

import torch
from timm.models.vision_transformer import PatchEmbed, VisionTransformer
from torch import Tensor, nn
from torch.nn import functional as F

CHARSET = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)  # the pretrained models' charset_train (94_full); its order sets the token ids


class Tokenizer:
    EOS, BOS, PAD = "[E]", "[B]", "[P]"

    def __init__(self, charset: str = CHARSET) -> None:
        self.itos = (self.EOS, *charset, self.BOS, self.PAD)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.eos_id, self.bos_id, self.pad_id = (
            self.stoi[s] for s in (self.EOS, self.BOS, self.PAD)
        )

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, labels: list[str], device: torch.device | str) -> Tensor:
        """Token ids of labels: <bos>, the characters, <eos>, then <pad> to the longest."""
        n = max(len(t) for t in labels) + 2
        out = torch.full((len(labels), n), self.pad_id, dtype=torch.long)
        for i, t in enumerate(labels):
            ids = [self.bos_id, *(self.stoi[c] for c in t), self.eos_id]
            out[i, : len(ids)] = torch.tensor(ids)
        return out.to(device)

    def decode(self, probs: Tensor) -> list[tuple[str, Tensor]]:
        """Greedy labels of a batch of token distributions (N, L, C), each with its tokens'
        probabilities (the end token's included)."""
        out = []
        for dist in probs:
            p, ids = dist.max(-1)
            ids_l = ids.tolist()
            end = ids_l.index(self.eos_id) if self.eos_id in ids_l else len(ids_l)
            out.append(("".join(self.itos[i] for i in ids_l[:end]), p[: end + 1]))
        return out


class DecoderLayer(nn.Module):
    """A pre-LN transformer decoder layer with two-stream attention (XLNet)."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=eps)
        self.norm2 = nn.LayerNorm(d_model, eps=eps)
        self.norm_q = nn.LayerNorm(d_model, eps=eps)
        self.norm_c = nn.LayerNorm(d_model, eps=eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward_stream(
        self,
        tgt: Tensor,
        tgt_norm: Tensor,
        tgt_kv: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None,
        tgt_key_padding_mask: Tensor | None,
    ) -> Tensor:
        tgt2, _ = self.self_attn(
            tgt_norm, tgt_kv, tgt_kv, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )
        tgt = tgt + self.dropout1(tgt2)
        tgt2, _ = self.cross_attn(self.norm1(tgt), memory, memory)
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(tgt)))))
        return tgt + self.dropout3(tgt2)

    def forward(
        self,
        query: Tensor,
        content: Tensor,
        memory: Tensor,
        query_mask: Tensor | None = None,
        content_mask: Tensor | None = None,
        content_key_padding_mask: Tensor | None = None,
        update_content: bool = True,
    ) -> tuple[Tensor, Tensor]:
        query_norm = self.norm_q(query)
        content_norm = self.norm_c(content)
        query = self.forward_stream(
            query, query_norm, content_norm, memory, query_mask, content_key_padding_mask
        )
        if update_content:
            content = self.forward_stream(
                content, content_norm, content_norm, memory, content_mask, content_key_padding_mask
            )
        return query, content


class Decoder(nn.Module):
    def __init__(self, layer: DecoderLayer, num_layers: int, norm: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(num_layers))
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        query: Tensor,
        content: Tensor,
        memory: Tensor,
        query_mask: Tensor | None = None,
        content_mask: Tensor | None = None,
        content_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        for i, mod in enumerate(self.layers):
            last = i == len(self.layers) - 1
            query, content = mod(
                query, content, memory, query_mask, content_mask, content_key_padding_mask,
                update_content=not last,
            )  # fmt: skip
        return self.norm(query)


class Encoder(VisionTransformer):
    def __init__(
        self,
        img_size: tuple[int, int],
        patch_size: tuple[int, int],
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
    ) -> None:
        super().__init__(
            img_size,
            patch_size,
            3,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            embed_layer=PatchEmbed,
            num_classes=0,
            global_pool="",
            class_token=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_features(x)  # all tokens


class TokenEmbedding(nn.Module):
    def __init__(self, charset_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(charset_size, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, tokens: Tensor) -> Tensor:
        return math.sqrt(self.embed_dim) * self.embedding(tokens)


class PARSeq(nn.Module):
    """The base model's settings (configs/model/parseq.yaml) are the defaults."""

    def __init__(
        self,
        num_tokens: int,
        max_label_length: int = 25,
        img_size: tuple[int, int] = (32, 128),
        patch_size: tuple[int, int] = (4, 8),
        embed_dim: int = 384,
        enc_num_heads: int = 6,
        enc_mlp_ratio: int = 4,
        enc_depth: int = 12,
        dec_num_heads: int = 12,
        dec_mlp_ratio: int = 4,
        dec_depth: int = 1,
        refine_iters: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_label_length = max_label_length
        self.refine_iters = refine_iters
        self.encoder = Encoder(
            img_size, patch_size, embed_dim, enc_depth, enc_num_heads, enc_mlp_ratio
        )
        layer = DecoderLayer(embed_dim, dec_num_heads, embed_dim * dec_mlp_ratio, dropout)
        self.decoder = Decoder(layer, num_layers=dec_depth, norm=nn.LayerNorm(embed_dim))
        self.head = nn.Linear(embed_dim, num_tokens - 2)  # neither <bos> nor <pad> is predicted
        self.text_embed = TokenEmbedding(num_tokens, embed_dim)
        self.pos_queries = nn.Parameter(torch.zeros(1, max_label_length + 1, embed_dim))
        self.dropout = nn.Dropout(p=dropout)

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        tgt_padding_mask: Tensor | None = None,
        tgt_query: Tensor | None = None,
        tgt_query_mask: Tensor | None = None,
    ) -> Tensor:
        n, length = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])  # <bos>: the null context
        tgt_emb = self.pos_queries[:, : length - 1] + self.text_embed(tgt[:, 1:])
        tgt_emb = self.dropout(torch.cat([null_ctx, tgt_emb], dim=1))
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :length].expand(n, -1, -1)
        tgt_query = self.dropout(tgt_query)
        return self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)

    @torch.inference_mode()
    def forward(
        self,
        tokenizer: Tokenizer,
        images: Tensor,
        max_length: int | None = None,
        memory: Tensor | None = None,
    ) -> Tensor:
        """Logits (N, L, C) of images (N, 3, 32, 128, scaled to [-1, 1]): autoregressive greedy
        decoding, then `refine_iters` cloze refinements. `memory`: the images' encoding, if
        already made."""
        max_length = min(max_length or self.max_label_length, self.max_label_length)
        bs, num_steps, dev = images.shape[0], max_length + 1, images.device
        memory = self.encoder(images) if memory is None else memory
        pos_queries = self.pos_queries[:, :num_steps].expand(bs, -1, -1)
        tgt_mask = query_mask = torch.triu(
            torch.ones((num_steps, num_steps), dtype=torch.bool, device=dev), 1
        )
        tgt_in = torch.full((bs, num_steps), tokenizer.pad_id, dtype=torch.long, device=dev)
        tgt_in[:, 0] = tokenizer.bos_id
        logits = []
        for i in range(num_steps):
            j = i + 1
            tgt_out = self.decode(
                tgt_in[:, :j], memory, tgt_mask[:j, :j],
                tgt_query=pos_queries[:, i:j], tgt_query_mask=query_mask[i:j, :j],
            )  # fmt: skip
            p_i = self.head(tgt_out)
            logits.append(p_i)
            if j < num_steps:
                tgt_in[:, j] = p_i.squeeze(1).argmax(-1)
                if (tgt_in == tokenizer.eos_id).any(dim=-1).all():
                    break
        out = torch.cat(logits, dim=1)
        if self.refine_iters:
            # as the original: query_mask is tgt_mask, so both become the cloze mask
            query_mask[
                torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool, device=dev), 2)
            ] = 0
            bos = torch.full((bs, 1), tokenizer.bos_id, dtype=torch.long, device=dev)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, out[:, :-1].argmax(-1)], dim=1)
                tgt_padding_mask = (tgt_in == tokenizer.eos_id).int().cumsum(-1) > 0
                tgt_out = self.decode(
                    tgt_in, memory, tgt_mask, tgt_padding_mask, pos_queries,
                    query_mask[:, : tgt_in.shape[1]],
                )  # fmt: skip
                out = self.head(tgt_out)
        return out
