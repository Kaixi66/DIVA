"""DIVA relevance estimation and dual-space attenuation for projected patch tokens."""
import logging
import math
from typing import Optional

import torch
from torch import nn

logger = logging.getLogger(__name__)


class RelevanceBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=0.0)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_mult * dim),
            nn.GELU(),
            nn.Linear(ffn_mult * dim, dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_input = self.attn_norm(tokens)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        tokens = tokens + attn_output
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        return tokens


class DIVA(nn.Module):
    """Estimate anchors and apply input attenuation.

    Pass projected patches [B,N,D], text embeddings [B,T,D], a boolean
    instruction mask [B,T] and the patch count per camera. Returns weighted
    patches, anchors [B,N,1] and text weights. The contrastive alignment
    score implements Grounded Text Pooling. Other modes support ablations.
    """

    def __init__(
        self,
        llm_dim: int,
        use_text_summary: bool = True,
        use_vision_tokens: bool = True,
        hidden_dim: int = 512,
        text_pooling_mode: str = "grounded",
        text_pool_hidden_dim: int = 128,
        cross_attention_dim: int = 256,
        cross_attention_heads: int = 1,
        gate_mlp_depth: int = 1,
        contrastive_visual_tau: float = 0.1,
        contrastive_text_tau: float = 0.05,
        gazing_mode: str = "self_attention",
        self_attn_dim: int = 512,
        self_attn_heads: int = 8,
        self_attn_layers: int = 1,
    ):
        super().__init__()
        # Older OFT checkpoints serialize Grounded Text Pooling under this name.
        if text_pooling_mode == "contrastive_alignment_score":
            text_pooling_mode = "grounded"
        if text_pooling_mode not in {"mean", "mlp", "cross_attention", "grounded"}:
            raise ValueError(
                "`text_pooling_mode` must be one of "
                "['mean', 'mlp', 'cross_attention', 'grounded'], "
                f"got {text_pooling_mode!r}"
            )
        if gate_mlp_depth <= 0:
            raise ValueError(f"`gate_mlp_depth` must be positive, got {gate_mlp_depth}")
        if contrastive_visual_tau <= 0:
            raise ValueError(f"`contrastive_visual_tau` must be positive, got {contrastive_visual_tau}")
        if contrastive_text_tau <= 0:
            raise ValueError(f"`contrastive_text_tau` must be positive, got {contrastive_text_tau}")
        if gazing_mode not in {"mlp", "self_attention"}:
            raise ValueError(f"`gazing_mode` must be one of ['mlp', 'self_attention'], got {gazing_mode!r}")
        if self_attn_dim <= 0:
            raise ValueError(f"`self_attn_dim` must be positive, got {self_attn_dim}")
        if self_attn_heads <= 0:
            raise ValueError(f"`self_attn_heads` must be positive, got {self_attn_heads}")
        if self_attn_dim % self_attn_heads != 0:
            raise ValueError(
                "`self_attn_dim` must be divisible by `self_attn_heads`; "
                f"got {self_attn_dim} and {self_attn_heads}"
            )
        if self_attn_layers <= 0:
            raise ValueError(f"`self_attn_layers` must be positive, got {self_attn_layers}")
        self.llm_dim = llm_dim
        self.use_text_summary = use_text_summary
        self.use_vision_tokens = use_vision_tokens
        self.hidden_dim = hidden_dim
        self.text_pooling_mode = text_pooling_mode
        self.text_pool_hidden_dim = text_pool_hidden_dim
        self.cross_attention_dim = cross_attention_dim
        self.cross_attention_heads = cross_attention_heads
        self.cross_attention_head_dim = None
        self.gate_mlp_depth = gate_mlp_depth
        self.contrastive_visual_tau = contrastive_visual_tau
        self.contrastive_text_tau = contrastive_text_tau
        self.gazing_mode = gazing_mode
        self.self_attn_dim = self_attn_dim
        self.self_attn_heads = self_attn_heads
        self.self_attn_layers = self_attn_layers
        self.text_pool = None
        self.text_query = None
        self.text_key = None
        self.text_value = None
        self.text_output = None
        self.visual_attn_ln = None
        self.text_attn_ln = None
        self.gate = None
        self.context_proj = None
        self.gazing_blocks = nn.ModuleList()
        self.gate_out = None
        self.gazing_output_ln = None
        self.gate_visual_ln = nn.LayerNorm(llm_dim)
        self.gate_text_ln = nn.LayerNorm(llm_dim)
        self.last_text_pool_mask = None
        self.last_contrastive_scores = None
        anchor_input_dim = 2 * llm_dim if self.use_text_summary and self.use_vision_tokens else llm_dim
        if self.text_pooling_mode == "mlp":
            self.text_pool = nn.Sequential(
                nn.Linear(llm_dim, text_pool_hidden_dim),
                nn.Tanh(),
                nn.Linear(text_pool_hidden_dim, 1),
            )
        elif self.text_pooling_mode == "cross_attention":
            if self.cross_attention_heads <= 0:
                raise ValueError(
                    "`cross_attention_heads` must be positive, "
                    f"got {self.cross_attention_heads}"
                )
            if self.cross_attention_dim % self.cross_attention_heads != 0:
                raise ValueError(
                    "`cross_attention_dim` must be divisible by `cross_attention_heads`; got "
                    f"{self.cross_attention_dim} and {self.cross_attention_heads}"
            )
            self.cross_attention_head_dim = self.cross_attention_dim // self.cross_attention_heads
            self.visual_attn_ln = nn.LayerNorm(llm_dim)
            self.text_attn_ln = nn.LayerNorm(llm_dim)
            self.text_query = nn.Linear(llm_dim, cross_attention_dim, bias=False)
            self.text_key = nn.Linear(llm_dim, cross_attention_dim, bias=False)
            self.text_value = nn.Linear(llm_dim, cross_attention_dim, bias=False)
            self.text_output = nn.Linear(cross_attention_dim, llm_dim, bias=False)

        if self.gazing_mode == "mlp":
            gate_layers = [nn.Linear(anchor_input_dim, hidden_dim), nn.GELU()]
            for _ in range(gate_mlp_depth - 1):
                gate_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            gate_layers.append(nn.Linear(hidden_dim, 1))
            self.gate = nn.Sequential(*gate_layers)
        else:
            self.context_proj = nn.Linear(anchor_input_dim, self_attn_dim)
            self.gazing_blocks = nn.ModuleList(
                [RelevanceBlock(self_attn_dim, self_attn_heads) for _ in range(self_attn_layers)]
            )
            self.gazing_output_ln = nn.LayerNorm(self_attn_dim)
            self.gate_out = nn.Linear(self_attn_dim, 1)

    @staticmethod
    def _pool_text_embeddings(
        language_embeddings: torch.Tensor, language_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if language_attention_mask is None:
            return language_embeddings.mean(dim=1)

        text_mask = language_attention_mask.to(dtype=language_embeddings.dtype).unsqueeze(-1)  # [B, T, 1]
        valid_token_counts = text_mask.sum(dim=1).clamp(min=1.0)  # [B, 1]
        masked_language_embeddings = language_embeddings * text_mask
        return masked_language_embeddings.sum(dim=1) / valid_token_counts

    def forward(
        self,
        visual_tokens: torch.Tensor,
        language_embeddings: torch.Tensor,
        language_attention_mask: Optional[torch.Tensor] = None,
        language_text_pool_mask: Optional[torch.Tensor] = None,
        patches_per_image: Optional[int] = None,
    ):
        # visual_tokens: [B, N, D]
        # language_embeddings: [B, T, D]
        self.last_text_pool_mask = None
        self.last_contrastive_scores = None
        text_pool_mask = language_text_pool_mask
        if text_pool_mask is not None:
            text_pool_mask = text_pool_mask.to(device=language_embeddings.device, dtype=torch.bool)
            if language_attention_mask is not None:
                text_pool_mask = text_pool_mask & language_attention_mask.to(device=language_embeddings.device).bool()
            has_pool_token = text_pool_mask.any(dim=1, keepdim=True)
            if not has_pool_token.all():
                fallback_mask = (
                    language_attention_mask.to(device=language_embeddings.device).bool()
                    if language_attention_mask is not None
                    else torch.ones_like(text_pool_mask, dtype=torch.bool)
                )
                logger.warning(
                    "text pool mask has no valid tokens for at least one sample; falling back to attention mask."
                )
                text_pool_mask = torch.where(has_pool_token, text_pool_mask, fallback_mask)
        else:
            text_pool_mask = language_attention_mask
            if text_pool_mask is not None:
                text_pool_mask = text_pool_mask.to(device=language_embeddings.device, dtype=torch.bool)

        if text_pool_mask is not None:
            self.last_text_pool_mask = text_pool_mask.detach().bool()

        text_pool_weights = None
        if not self.use_text_summary:
            anchor_input = self.gate_visual_ln(visual_tokens)
        elif self.text_pooling_mode == "mean":
            # Pool only valid language tokens so padding does not leak into the text summary.
            pooled_text = self._pool_text_embeddings(language_embeddings, text_pool_mask)  # [B, D]
            pooled_text = pooled_text.unsqueeze(1).expand(-1, visual_tokens.shape[1], -1)  # [B, N, D]
        elif self.text_pooling_mode == "mlp":
            text_pool_scores = self.text_pool(language_embeddings).squeeze(-1)  # [B, T]
            if text_pool_mask is not None:
                text_pool_scores = text_pool_scores.masked_fill(~text_pool_mask.bool(), -1e9)
            text_pool_weights = torch.softmax(text_pool_scores, dim=1)  # [B, T]
            if text_pool_mask is not None:
                text_pool_weights = text_pool_weights * text_pool_mask.to(dtype=text_pool_weights.dtype)
                text_pool_weights = text_pool_weights / text_pool_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            pooled_text = torch.sum(text_pool_weights.unsqueeze(-1) * language_embeddings, dim=1)  # [B, D]
            pooled_text = pooled_text.unsqueeze(1).expand(-1, visual_tokens.shape[1], -1)  # [B, N, D]
        elif self.text_pooling_mode == "cross_attention":
            attn_visual_tokens = self.visual_attn_ln(visual_tokens)
            attn_language_embeddings = self.text_attn_ln(language_embeddings)
            text_queries = self.text_query(attn_visual_tokens)  # [B, N, A]
            text_keys = self.text_key(attn_language_embeddings)  # [B, T, A]
            text_values = self.text_value(attn_language_embeddings)  # [B, T, A]
            batch_size, num_visual_tokens, _ = text_queries.shape
            num_text_tokens = text_keys.shape[1]
            num_heads, head_dim = self.cross_attention_heads, self.cross_attention_head_dim
            text_queries = text_queries.view(batch_size, num_visual_tokens, num_heads, head_dim).transpose(1, 2)
            text_keys = text_keys.view(batch_size, num_text_tokens, num_heads, head_dim).transpose(1, 2)
            text_values = text_values.view(batch_size, num_text_tokens, num_heads, head_dim).transpose(1, 2)
            text_pool_scores = torch.matmul(text_queries, text_keys.transpose(-1, -2)) / math.sqrt(
                head_dim
            )  # [B, H, N, T]
            if text_pool_mask is not None:
                expanded_text_pool_mask = text_pool_mask.unsqueeze(1).unsqueeze(1).bool()
                text_pool_scores = text_pool_scores.masked_fill(~expanded_text_pool_mask, -1e9)
            text_pool_weights = torch.softmax(text_pool_scores, dim=-1)  # [B, H, N, T]
            if text_pool_mask is not None:
                text_pool_weights = text_pool_weights * text_pool_mask.unsqueeze(1).unsqueeze(1).to(
                    dtype=text_pool_weights.dtype
                )
                text_pool_weights = text_pool_weights / text_pool_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            pooled_text = torch.matmul(text_pool_weights, text_values)  # [B, H, N, Dh]
            pooled_text = pooled_text.transpose(1, 2).contiguous().view(
                batch_size, num_visual_tokens, self.cross_attention_dim
            )
            pooled_text = self.text_output(pooled_text)  # [B, N, D]
            text_pool_weights = text_pool_weights.mean(dim=1)  # [B, N, T]
        else:
            visual_norm = torch.nn.functional.normalize(visual_tokens.float(), dim=-1)
            text_norm = torch.nn.functional.normalize(language_embeddings.float(), dim=-1)
            similarity = torch.matmul(text_norm, visual_norm.transpose(1, 2))  # [B, T, N]

            visual_weights = torch.softmax(similarity / self.contrastive_visual_tau, dim=-1)
            local_evidence = torch.sum(visual_weights * similarity, dim=-1)  # [B, T]
            global_baseline = similarity.mean(dim=-1)  # [B, T]
            grounding_scores = local_evidence - global_baseline
            self.last_contrastive_scores = grounding_scores.detach()

            if text_pool_mask is not None:
                grounding_scores = grounding_scores.masked_fill(~text_pool_mask.bool(), -1e9)
            text_pool_weights = torch.softmax(grounding_scores / self.contrastive_text_tau, dim=1)  # [B, T]
            if text_pool_mask is not None:
                text_pool_weights = text_pool_weights * text_pool_mask.to(dtype=text_pool_weights.dtype)
                text_pool_weights = text_pool_weights / text_pool_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)

            pooled_text = torch.sum(
                text_pool_weights.to(dtype=language_embeddings.dtype).unsqueeze(-1) * language_embeddings,
                dim=1,
            )  # [B, D]
            pooled_text = pooled_text.unsqueeze(1).expand(-1, visual_tokens.shape[1], -1)  # [B, N, D]

        if self.use_text_summary:
            normalized_intent = self.gate_text_ln(pooled_text)
            if self.use_vision_tokens:
                normalized_patches = self.gate_visual_ln(visual_tokens)
                anchor_input = torch.cat([normalized_patches, normalized_intent], dim=-1)  # [B, N, 2D]
            else:
                anchor_input = normalized_intent  # [B, N, D]
        if self.gazing_mode == "mlp":
            anchor_logits = self.gate(anchor_input)  # [B, N, 1]
        else:
            conditioned_patches = self.context_proj(anchor_input)
            conditioned_patches = self._estimate_relevance(conditioned_patches, patches_per_image)
            conditioned_patches = self.gazing_output_ln(conditioned_patches)
            anchor_logits = self.gate_out(conditioned_patches)  # [B, N, 1]
        anchors = torch.sigmoid(anchor_logits)  # [B, N, 1]
        attenuated_patches = visual_tokens * anchors
        return attenuated_patches, anchors, text_pool_weights

    def _estimate_relevance(self, tokens: torch.Tensor, patches_per_image: Optional[int]) -> torch.Tensor:
        if patches_per_image is None or patches_per_image <= 0 or tokens.shape[1] % patches_per_image != 0:
            if patches_per_image is not None:
                logger.warning(
                    "Invalid patches_per_image for relevance estimation; falling back to full visual sequence. "
                    f"tokens={tokens.shape[1]}, patches_per_image={patches_per_image}"
                )
            for block in self.gazing_blocks:
                tokens = block(tokens)
            return tokens

        batch_size, num_visual_tokens, dim = tokens.shape
        num_images = num_visual_tokens // patches_per_image
        tokens = tokens.reshape(batch_size * num_images, patches_per_image, dim)
        for block in self.gazing_blocks:
            tokens = block(tokens)
        return tokens.reshape(batch_size, num_images * patches_per_image, dim)


def latent_scale(anchors, threshold=0.3, strength=0.5):
    """Multipliers for the visual slice at the entrance of each decoder layer."""
    gate = anchors.clamp(0, 1)
    return torch.where(gate < threshold, 1 - strength * (1 - gate), torch.ones_like(gate))


def budget_loss(anchors, patches_per_image, target=0.4):
    """Average the squared deviation separately across samples and views."""
    if patches_per_image <= 0 or anchors.shape[1] % patches_per_image:
        raise ValueError("Expected a whole number of camera views")
    means = anchors.reshape(anchors.shape[0], -1, patches_per_image).mean(-1)
    return (means - target).square().mean()
