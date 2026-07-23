"""
model.py — Encoder-Free Vision-Language Model

Architecture:
  Image (224x224x3)
    -> Conv2d(3, 768, kernel=16, stride=16)   # patchify + project
    -> flatten -> (196, 768)
    -> + learnable positional embedding
    -> [image tokens: 196 x 768]

  Text (tokenized by GPT-2 tokenizer)
    -> GPT2Tokenizer -> input_ids
    -> GPT-2 wte (word token embeddings)
    -> [text tokens: T x 768]

  Concatenate -> (196+T, 768)
    -> + GPT-2 wpe (learned position embeddings)
    -> GPT-2 transformer blocks (12 layers, 12 heads)
    -> GPT-2 lm_head -> logits

  Loss: cross-entropy ONLY on text-token positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class EncoderFreeVLM(nn.Module):
    """Encoder-Free Vision-Language Model with patch-embedding vision frontend
    and a pretrained GPT-2 small (124M) decoder backbone.

    The image is split into 16x16 patches (14x14 grid = 196 tokens), linearly
    projected to d=768, summed with learnable spatial position embeddings, then
    prepended to the text token embeddings before entering the GPT-2 transformer.

    Attention mask design:
      - Image tokens attend bidirectionally to all other image tokens.
      - Text tokens attend to ALL image tokens + causally to preceding text tokens.
      - Image tokens do NOT attend to text tokens.
    """

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    IMAGE_SIZE: int = 224
    PATCH_SIZE: int = 16
    NUM_PATCHES: int = (IMAGE_SIZE // PATCH_SIZE) ** 2  # 196
    HIDDEN_DIM: int = 768

    def __init__(self, gpt2_model_name: str = "gpt2"):
        super().__init__()

        # ---- Vision frontend (random init) ----
        # A single Conv2d performs both patchification and linear projection:
        #   (B, 3, 224, 224) -> (B, 768, 14, 14)
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=self.HIDDEN_DIM,
            kernel_size=self.PATCH_SIZE,
            stride=self.PATCH_SIZE,
        )

        # Learnable spatial position embeddings for the 196 image patches
        self.image_pos_embed = nn.Parameter(
            torch.zeros(1, self.NUM_PATCHES, self.HIDDEN_DIM)
        )
        nn.init.trunc_normal_(self.image_pos_embed, std=0.02)

        # ---- Language backbone (pretrained GPT-2 small) ----
        self.gpt2: GPT2LMHeadModel = GPT2LMHeadModel.from_pretrained(gpt2_model_name)
        self.tokenizer: GPT2Tokenizer = GPT2Tokenizer.from_pretrained(gpt2_model_name)

        # GPT-2 has no pad token by default; use eos_token for padding
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Freeze nothing at the module level -- differential LRs are applied
        # by the optimizer (see train.py).

    # ------------------------------------------------------------------
    # Attention mask builder
    # ------------------------------------------------------------------
    @staticmethod
    def _build_4d_attention_mask(
        image_len: int,
        text_len: int,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Build a (B, 1, total_len, total_len) additive attention mask.

        Mask values (added to pre-softmax attention scores):
          0.0        -> attend
          -inf       -> do NOT attend

        Rules:
          - Image <-> Image  : full bidirectional  (0.0)
          - Text  -> Image  : full access          (0.0)
          - Text  -> Text   : causal / lower-tri   (0.0 for i>=j, -inf for i<j)
          - Image -> Text   : NO access            (-inf)
        """
        total = image_len + text_len
        mask = torch.full((total, total), float("-inf"), device=device, dtype=dtype)

        # Image attends to image  (top-left block)
        mask[:image_len, :image_len] = 0.0

        # Text attends to image  (bottom-left block)
        mask[image_len:, :image_len] = 0.0

        # Text attends to text causally  (bottom-right block)
        if text_len > 0:
            causal = torch.tril(
                torch.ones(text_len, text_len, device=device, dtype=dtype)
            )
            causal = causal.masked_fill(causal == 0, float("-inf"))
            mask[image_len:, image_len:] = causal

        # Expand to (B, 1, total, total) so it broadcasts over attention heads
        return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, total, total)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,          # (B, 3, 224, 224)
        input_ids: torch.Tensor,             # (B, T)  -- padded text token ids
        labels: torch.Tensor | None = None,  # (B, T)  -- -100 for ignored positions
    ) -> dict[str, torch.Tensor | None]:
        """
        Returns:
            dict with keys "loss" (scalar or None) and "logits" (B, total_len, vocab).
        """
        B = pixel_values.size(0)
        device = pixel_values.device
        text_len = input_ids.size(1)

        # ---------- 1. Image patch embedding ----------
        # (B, 3, 224, 224) -> (B, 768, 14, 14) -> (B, 196, 768)
        img_embeds = self.patch_embed(pixel_values)           # (B, 768, 14, 14)
        img_embeds = img_embeds.flatten(2).transpose(1, 2)   # (B, 196, 768)
        img_embeds = img_embeds + self.image_pos_embed       # add spatial position

        # ---------- 2. Text token embedding ----------
        # Use GPT-2's word-token embedding table (wte)
        text_embeds = self.gpt2.transformer.wte(input_ids)   # (B, T, 768)

        # ---------- 3. Concatenate ----------
        combined = torch.cat([img_embeds, text_embeds], dim=1)  # (B, 196+T, 768)

        # ---------- 4. Add GPT-2 learned position embeddings ----------
        position_ids = torch.arange(
            combined.size(1), device=device
        ).unsqueeze(0).expand(B, -1)
        pos_embeds = self.gpt2.transformer.wpe(position_ids)
        hidden = self.gpt2.transformer.drop(combined + pos_embeds)

        # ---------- 5. Build custom 4D attention mask ----------
        attn_mask_4d = self._build_4d_attention_mask(
            image_len=self.NUM_PATCHES,
            text_len=text_len,
            device=device,
            dtype=hidden.dtype,
            batch_size=B,
        )

        # ---------- 6. Run GPT-2 transformer blocks manually ----------
        # We bypass GPT2Model.forward() so that the standard causal mask is
        # NOT applied on top of our custom mask.
        for block in self.gpt2.transformer.h:                 # 12 x GPT2Block
            residual = hidden
            hidden = block.ln_1(hidden)
            # GPT2Attention.forward accepts a 4D mask directly
            attn_out = block.attn(
                hidden,
                attention_mask=attn_mask_4d,
                use_cache=False,
            )[0]
            hidden = residual + attn_out

            residual = hidden
            hidden = block.ln_2(hidden)
            hidden = residual + block.mlp(hidden)

        hidden = self.gpt2.transformer.ln_f(hidden)           # final LayerNorm

        # ---------- 7. LM head -> logits ----------
        logits: torch.Tensor = self.gpt2.lm_head(hidden)      # (B, 196+T, vocab)

        # ---------- 8. Loss (text positions only) ----------
        loss = None
        if labels is not None:
            # Causal: logit at position p predicts token at position p+1.
            # Text tokens occupy positions [196, 196+T-1].
            #   logit[195]  -> predicts text token 0  (position 196)
            #   logit[196]  -> predicts text token 1  (position 197)
            #   ...
            #   logit[195+T-1] -> predicts text token T-1
            #
            # The last logit (position 195+T) has no label, so we drop it.
            text_logits = logits[
                :, self.NUM_PATCHES - 1 : self.NUM_PATCHES - 1 + text_len, :
            ]
            text_logits = text_logits.contiguous()            # (B, T, vocab)

            loss = F.cross_entropy(
                text_logits.view(-1, text_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,                            # padding tokens
            )

        return {"loss": loss, "logits": logits}

    # ------------------------------------------------------------------
    # Parameter groups for differential learning rates
    # ------------------------------------------------------------------
    def param_groups(self, patch_lr: float, backbone_lr: float) -> list[dict]:
        """Return parameter groups for the optimizer with differential LRs.

        Args:
            patch_lr:     learning rate for patch_embed + image_pos_embed.
            backbone_lr:  learning rate for the GPT-2 backbone.

        Returns:
            List of dicts suitable for torch.optim.AdamW(params=...).
        """
        vision_params = set(self.patch_embed.parameters()) | {self.image_pos_embed}

        vision_group = []
        backbone_group = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param in vision_params:
                vision_group.append(param)
            else:
                backbone_group.append(param)

        return [
            {"params": vision_group, "lr": patch_lr, "name": "vision"},
            {"params": backbone_group, "lr": backbone_lr, "name": "backbone"},
        ]

    # ------------------------------------------------------------------
    # Generation helper (for inference / qualitative checks)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = 50,
    ) -> list[str]:
        """Simple autoregressive generation given an image.

        Uses KV-caching for efficiency.  The image is encoded once, then text
        tokens are sampled one-by-one.
        """
        self.eval()
        B = pixel_values.size(0)
        device = pixel_values.device

        # ---- Encode image once ----
        img_embeds = self.patch_embed(pixel_values)
        img_embeds = img_embeds.flatten(2).transpose(1, 2)
        img_embeds = img_embeds + self.image_pos_embed       # (B, 196, 768)

        img_pos = self.gpt2.transformer.wpe(
            torch.arange(self.NUM_PATCHES, device=device).unsqueeze(0).expand(B, -1)
        )
        hidden = self.gpt2.transformer.drop(img_embeds + img_pos)

        # First forward through all blocks to get image KV cache
        attn_mask = self._build_4d_attention_mask(
            self.NUM_PATCHES, 0, device, hidden.dtype, B
        )
        present_kv_list: list[tuple] = []
        current_hidden = hidden
        for block in self.gpt2.transformer.h:
            residual = current_hidden
            normed = block.ln_1(current_hidden)
            attn_result = block.attn(
                normed, attention_mask=attn_mask, use_cache=True
            )
            present_kv_list.append(attn_result[1])  # (key, value) pair
            current_hidden = residual + attn_result[0]
            residual = current_hidden
            current_hidden = residual + block.mlp(block.ln_2(current_hidden))

        past_key_values = tuple(present_kv_list)
        current_hidden = self.gpt2.transformer.ln_f(current_hidden)

        # ---- Autoregressive loop ----
        generated_ids: list[list[int]] = [[] for _ in range(B)]

        for step in range(max_new_tokens):
            # Logits from last position
            logits_step = self.gpt2.lm_head(
                current_hidden[:, -1:, :]
            )  # (B, 1, vocab)
            logits_step = logits_step / temperature

            if top_k is not None:
                v, _ = torch.topk(logits_step, top_k, dim=-1)
                logits_step[logits_step < v[:, :, -1:]] = float("-inf")

            probs = F.softmax(logits_step, dim=-1)
            next_ids = torch.multinomial(probs.view(B, -1), num_samples=1)

            for b in range(B):
                generated_ids[b].append(next_ids[b].item())

            # Stop early if all sequences hit EOS
            eos_id = self.tokenizer.eos_token_id
            if all(tok == eos_id for tok in next_ids.view(-1).tolist()):
                break

            # Embed the new token for the next step
            next_embeds = self.gpt2.transformer.wte(next_ids)  # (B, 1, 768)
            next_pos = self.gpt2.transformer.wpe(
                torch.tensor([[self.NUM_PATCHES + step]], device=device)
            )
            current_hidden = self.gpt2.transformer.drop(next_embeds + next_pos)

            # Build attention mask: 1 new query attending to all prior keys
            total_keys = self.NUM_PATCHES + step + 1
            step_mask = torch.zeros(
                B, 1, 1, total_keys, device=device, dtype=current_hidden.dtype
            )

            # Forward through blocks with KV cache
            new_kv_list: list[tuple] = []
            for i, block in enumerate(self.gpt2.transformer.h):
                residual = current_hidden
                normed = block.ln_1(current_hidden)
                attn_result = block.attn(
                    normed,
                    layer_past=past_key_values[i],
                    attention_mask=step_mask,
                    use_cache=True,
                )
                new_kv_list.append(attn_result[1])
                current_hidden = residual + attn_result[0]
                residual = current_hidden
                current_hidden = residual + block.mlp(block.ln_2(current_hidden))

            past_key_values = tuple(new_kv_list)
            current_hidden = self.gpt2.transformer.ln_f(current_hidden)

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
