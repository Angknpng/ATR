import warnings

import torch
import torch.nn.functional as F
from torch import nn

from Code.lib.model import SegDINOHead, SegDINOv2Head, _load_dinov3_backbone
from Code.lib.model_dino_base_BlockAdapter import AdapterBlockWrapper


def _as_tokens(feature):
    if isinstance(feature, (tuple, list)):
        feature = feature[0]
    return feature


class RetrieveInject(nn.Module):
    """RGB-driven fg/bg thermal retrieval with a reparameterized 3-expert gate.

    The injection is the well-conditioned coordinate of the fg/bg/null simplex:

        inject = xr + g * out_proj( a * E_fg + (1 - a) * E_bg )

      - a  in [0, 1] : DIRECTION mixing of the two content experts.
                       fg expert attends the fg thermal sub-pool, bg expert the
                       bg sub-pool. a is conditioned on RGB only, so that its
                       spatial map can be cleanly attributed to fg/bg structure.
      - g  in [0, 1] : STRENGTH gate. g -> 0 is the null expert (no injection),
                       implemented as an independent gate rather than a constant
                       competing for softmax mass (avoids the self-reinforcing
                       collapse and the missing-middle-state issue of null=0).

    g is conditioned on RGB AND on the retrieval discriminative contrast
    s_fg - s_bg (NOT the total matchability s_fg + s_bg). Background tokens have
    high s_bg / low s_fg -> negative contrast -> g is suppressed, which turns the
    "background has the highest cross-modal matchability" problem into a force
    that LOWERS background injection. s is kept differentiable so gradients flow
    through the retrieval contrast back into phi.
    """

    def __init__(self, dim, proj_dim=256, heads=8, topk=8, m_fg=32, m_bg=32,
                 gate_hidden_ratio=4, eps=1e-6, g_contrast_only=False):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim={} must be divisible by heads={}.".format(dim, heads))
        if proj_dim < 1:
            raise ValueError("proj_dim must be >= 1, got {}.".format(proj_dim))
        if topk < 1:
            raise ValueError("topk must be >= 1, got {}.".format(topk))
        if m_fg < 1 or m_bg < 1:
            raise ValueError("m_fg and m_bg must be >= 1, got {}/{}.".format(m_fg, m_bg))

        self.proj_dim = int(proj_dim)
        self.heads = int(heads)
        self.topk = int(topk)
        self.m_fg = int(m_fg)
        self.m_bg = int(m_bg)
        self.eps = float(eps)
        self.g_contrast_only = bool(g_contrast_only)
        self.head_dim = dim // self.heads
        self.scale = self.head_dim ** -0.5

        self.phi = nn.Linear(dim, self.proj_dim, bias=False)
        self.ln_r = nn.LayerNorm(dim)
        self.ln_t = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        gate_hidden = max(dim // int(gate_hidden_ratio), 8)
        # direction expert mixing a: conditioned on RGB only
        self.ln_a = nn.LayerNorm(dim)
        self.alpha_head = nn.Sequential(
            nn.Linear(dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        # strength gate g: conditioned on the thermal retrieval contrast
        # (s_fg - s_bg); by default ALSO on the direct RGB features xr_l.
        # g_contrast_only=True drops the RGB feature input and gates on the
        # retrieval contrast alone.
        self.ln_g = None if self.g_contrast_only else nn.LayerNorm(dim)
        gate_in_dim = 1 if self.g_contrast_only else dim + 1
        self.gate_head = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )

    def _expert_attend(self, q, xr_p, xt_cand, xt_cand_p):
        """Masked cross-attention from RGB tokens to one thermal sub-pool.

        q        : (B, N, h, dh) pre-projected RGB queries (shared across experts)
        xr_p     : (B, N, P)     L2-normalized RGB phi features
        xt_cand  : (B, M, D)     raw thermal candidates of this expert
        xt_cand_p: (B, M, P)     L2-normalized thermal phi features of candidates
        returns  : (B, N, D) expert output, (B, N) retrieval strength s (topk-mean
                   of the phi-space similarity; differentiable through phi),
                   (B, N, k) selected values/indices, and (B, N, M) full
                   phi-space similarity.
        """
        B, N, h, dh = q.shape
        D = h * dh
        M = xt_cand.shape[1]

        ret = torch.einsum("bnp,bmp->bnm", xr_p, xt_cand_p)
        k_ret = min(self.topk, M)
        topv, topi = ret.topk(k_ret, dim=-1)
        s = topv.mean(dim=-1)  # (B, N), in [-1, 1], NOT detached

        xt_norm = self.ln_t(xt_cand)
        kk = self.k(xt_norm).view(B, M, h, dh)
        vv = self.v(xt_norm).view(B, M, h, dh)

        logits = torch.einsum("bnhd,bmhd->bhnm", q, kk) * self.scale
        sel = torch.zeros(B, N, M, dtype=torch.bool, device=q.device)
        sel.scatter_(2, topi, True)
        logits = logits.masked_fill(~sel.unsqueeze(1), float("-inf"))
        attn = logits.softmax(dim=-1)

        out = torch.einsum("bhnm,bmhd->bnhd", attn, vv).reshape(B, N, D)
        return out, s, topv, topi, ret

    def forward(self, xr_l, xt_l, m_c_det, collect_debug=False):
        B, N, D = xr_l.shape
        if xt_l.shape != xr_l.shape:
            raise AssertionError(
                "RGB/T feature shape mismatch: {} vs {}.".format(xr_l.shape, xt_l.shape)
            )
        if m_c_det.shape != (B, N):
            raise AssertionError(
                "Expected m_c_det shape {}, got {}.".format((B, N), m_c_det.shape)
            )

        m_c_det = m_c_det.detach().to(dtype=xr_l.dtype)
        xr_p = F.normalize(self.phi(xr_l), dim=-1)
        xt_p = F.normalize(self.phi(xt_l), dim=-1)

        # --- RGB fg/bg prototypes (unchanged) ---
        wf = m_c_det.unsqueeze(-1)
        wb = (1.0 - m_c_det).unsqueeze(-1)
        pf = F.normalize((wf * xr_p).sum(dim=1) / (wf.sum(dim=1) + self.eps), dim=-1)
        pb = F.normalize((wb * xr_p).sum(dim=1) / (wb.sum(dim=1) + self.eps), dim=-1)

        # --- select fg / bg thermal candidate sub-pools (kept separate) ---
        sim_f = (xt_p * pf.unsqueeze(1)).sum(dim=-1)
        sim_b = (xt_p * pb.unsqueeze(1)).sum(dim=-1)
        mf = min(self.m_fg, N)
        mb = min(self.m_bg, N)
        _, idx_f = sim_f.topk(mf, dim=-1)
        _, idx_b = sim_b.topk(mb, dim=-1)

        xt_f = torch.gather(xt_l, 1, idx_f.unsqueeze(-1).expand(-1, -1, D))
        xt_b = torch.gather(xt_l, 1, idx_b.unsqueeze(-1).expand(-1, -1, D))
        P = xt_p.shape[-1]
        xt_f_p = torch.gather(xt_p, 1, idx_f.unsqueeze(-1).expand(-1, -1, P))
        xt_b_p = torch.gather(xt_p, 1, idx_b.unsqueeze(-1).expand(-1, -1, P))

        # --- two content experts share q/k/v; differ only in the attended pool ---
        h, dh = self.heads, self.head_dim
        q = self.q(self.ln_r(xr_l)).view(B, N, h, dh)
        E_fg, s_fg, topv_fg, topi_fg, sim_fg_pool = self._expert_attend(
            q, xr_p, xt_f, xt_f_p
        )
        E_bg, s_bg, _, _, _ = self._expert_attend(q, xr_p, xt_b, xt_b_p)

        # --- direction a (RGB-conditioned) ---
        a = torch.sigmoid(self.alpha_head(self.ln_a(xr_l))).squeeze(-1)   # (B,N)

        # --- strength g (thermal retrieval contrast s_fg - s_bg; +RGB by default) ---
        contrast = (s_fg - s_bg).unsqueeze(-1)                            # (B,N,1)
        if self.g_contrast_only:
            g_in = contrast                                              # (B,N,1)
        else:
            g_in = torch.cat([self.ln_g(xr_l), contrast], dim=-1)
        g = torch.sigmoid(self.gate_head(g_in)).squeeze(-1)              # (B,N)

        content = a.unsqueeze(-1) * E_fg + (1.0 - a).unsqueeze(-1) * E_bg
        inject = xr_l + g.unsqueeze(-1) * self.out_proj(content)

        stats = {
            "g": g,            # (B,N) injection strength; g->0 == null expert
            "alpha": a,        # (B,N) fg/bg direction
            "s_fg": s_fg.detach(),
            "s_bg": s_bg.detach(),
            "idx_f": idx_f.detach().cpu(),       # (B,m_fg) global token indices
            "idx_b": idx_b.detach().cpu(),       # (B,m_bg) global token indices
            "topi_fg": topi_fg.detach().cpu(),   # (B,N,k) indices within idx_f
        }
        if collect_debug:
            stats.update(
                {
                    "topv_fg": topv_fg.detach().cpu(),
                    "sim_fg_pool": sim_fg_pool.detach().cpu(),
                }
            )
        return inject, stats


class PrototypeRetrievalFusion(nn.Module):
    def __init__(
        self,
        dim,
        n_levels=4,
        heads=8,
        topk=8,
        proj_dim=256,
        m_fg=32,
        m_bg=32,
        pool_m=None,
        tau_null=0.7,
        per_level_prior=False,
        eps=1e-6,
        g_contrast_only=False,
    ):
        super().__init__()
        self.g_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.blocks = nn.ModuleList(
            [
                RetrieveInject(
                    dim,
                    proj_dim=proj_dim,
                    heads=heads,
                    topk=topk,
                    m_fg=m_fg,
                    m_bg=m_bg,
                    eps=eps,
                    g_contrast_only=g_contrast_only,
                )
                for _ in range(n_levels)
            ]
        )
        self.proj_dim = int(proj_dim)
        self.m_fg = int(m_fg)
        self.m_bg = int(m_bg)
        self.pool_m = int(pool_m) if pool_m is not None else self.m_fg + self.m_bg
        # tau_null: allowed mean null weight (1 - g) before anti-collapse kicks in.
        # Equivalently a soft LOWER bound tau_g = 1 - tau_null on mean(g): if the
        # network drives g to ~0 everywhere (method becomes empty), it is gently
        # penalized. This is a safety rail, NOT a push to use thermal -- keep the
        # weight small and treat a still-collapsing g as a DIAGNOSTIC, not a bug
        # to be masked.
        self.tau_null = float(tau_null)
        self.tau_g = 1.0 - self.tau_null
        self.eps = float(eps)
        self.per_level_prior = bool(per_level_prior)
        self.ablate = False

    @property
    def cross(self):
        return self.blocks

    def set_ablate(self, flag):
        self.ablate = bool(flag)

    def forward(self, rgb_feats, ther_feats, collect_debug=False):
        rgb_feats = [_as_tokens(feature) for feature in rgb_feats]
        ther_feats = [_as_tokens(feature) for feature in ther_feats]
        if len(rgb_feats) != len(ther_feats):
            raise AssertionError(
                "RGB/T feature count mismatch: {} vs {}.".format(
                    len(rgb_feats), len(ther_feats)
                )
            )
        if len(rgb_feats) != len(self.blocks):
            raise AssertionError(
                "Expected {} feature levels, got {}.".format(
                    len(self.blocks), len(rgb_feats)
                )
            )

        xr_last = rgb_feats[-1]
        B, N, _ = xr_last.shape
        g_logits = self.g_head(xr_last).squeeze(-1)
        m_c = torch.sigmoid(g_logits)
        m_c_det = m_c.detach()

        fused = []
        g_all, a_all = [], []
        debug = {} if collect_debug else None
        for level, (xr_l, xt_l) in enumerate(zip(rgb_feats, ther_feats)):
            if self.ablate:
                fused.append(xr_l)
                continue
            if self.per_level_prior:
                prior_l = torch.sigmoid(self.g_head(xr_l)).squeeze(-1).detach()
            else:
                prior_l = m_c_det
            inj, st = self.blocks[level](
                xr_l, xt_l, prior_l, collect_debug=collect_debug
            )
            fused.append(inj)
            g_all.append(st["g"])
            a_all.append(st["alpha"])
            if collect_debug:
                debug[level] = {
                    "idx_f": st["idx_f"],
                    "idx_b": st["idx_b"],
                    "topi_fg": st["topi_fg"],
                    "topv_fg": st["topv_fg"],
                    "sim_fg_pool": st["sim_fg_pool"],
                }

        if g_all:
            g = torch.stack(g_all, dim=0).mean(dim=0)        # (B,N)
            alpha = torch.stack(a_all, dim=0).mean(dim=0)    # (B,N)

            # anti-collapse: penalize only if mean(g) falls below tau_g.
            balance_loss = (self.tau_g - g.mean()).clamp_min(0.0).pow(2)

            fg_mask = (m_c_det > 0.5).to(dtype=g.dtype)
            bg_mask = 1.0 - fg_mask
            fg_n = fg_mask.sum() + self.eps
            bg_n = bg_mask.sum() + self.eps
            # injection strength by region (kept under ratio_fg/ratio_bg keys)
            ratio_fg = (g * fg_mask).sum() / fg_n
            ratio_bg = (g * bg_mask).sum() / bg_n
            # Q2 monitor: direction by region. Expect alpha_fg > alpha_bg if a
            # learns fg/bg structure (fg region wants fg-thermal, bg wants bg).
            alpha_fg = (alpha * fg_mask).sum() / fg_n
            alpha_bg = (alpha * bg_mask).sum() / bg_n
            g_mean = g.mean()
            alpha_mean = alpha.mean()
            g_tokens = g.detach()
            alpha_tokens = alpha.detach()
        else:
            zero = g_logits.new_tensor(0.0)
            balance_loss = zero
            ratio_fg = zero
            ratio_bg = zero
            alpha_fg = zero
            alpha_bg = zero
            g_mean = zero
            alpha_mean = zero
            g_tokens = g_logits.new_zeros(B, N)
            alpha_tokens = g_logits.new_zeros(B, N)

        aux = {
            "g_logits": g_logits,
            "M_c": m_c.detach(),
            "ratio_fg": ratio_fg.detach(),
            "ratio_bg": ratio_bg.detach(),
            "alpha_fg": alpha_fg.detach(),
            "alpha_bg": alpha_bg.detach(),
            "g_mean": g_mean.detach(),
            "alpha_mean": alpha_mean.detach(),
            "g_tokens": g_tokens,          # (B,N) -> reshaped to map in ATR.forward
            "alpha_tokens": alpha_tokens,  # (B,N) -> reshaped to map in ATR.forward
            "balance_loss": balance_loss,  # NOT detached: contributes to total loss
        }
        if collect_debug:
            aux["debug"] = debug
        return fused, aux


class ATR(nn.Module):
    """Dual frozen DINOv3 backbones with block adapters and prototype retrieval fusion."""

    def __init__(
        self,
        dino_repo_dir="/path/to/dinov3",
        dino_checkpoint=None,
        encoder_size="base",
        use_adapter=True,
        adapter_bottleneck=64,
        adapter_scale=1.0,
        adapter_dropout=0.0,
        adapter_block_indices=None,
        adapter_all=False,
        train_norm=True,
        backbone_eval=False,
        fuse_heads=8,
        topk_fuse=8,
        proj_dim=256,
        m_fg=32,
        m_bg=32,
        pool_m=None,
        tau_null=0.7,
        per_level_prior=False,
        g_contrast_only=False,
        decoder="segdino",
        dpt_channels=128,
        dpt_norm=False,
        dpt_depthwise=False,
        dpt_resscale=False,
        deep_sup=False,
    ):
        super().__init__()
        if encoder_size not in ("small", "base", "large"):
            raise ValueError("Unsupported encoder_size: {}".format(encoder_size))
        if encoder_size != "base":
            warnings.warn(
                "BlockAdapter PEFT is currently smoke-tested only with encoder_size='base'; "
                "got encoder_size={!r}.".format(encoder_size),
                UserWarning,
            )

        self.encoder_size = encoder_size
        self.intermediate_layer_idx = {
            "small": [2, 5, 8, 11],
            "base": [2, 5, 8, 11],
            "large": [4, 11, 17, 23],
        }
        self.patch_size = 16
        self.use_adapter = use_adapter
        self.train_norm = train_norm
        self.backbone_peft_locked = True
        self.backbone_eval = bool(backbone_eval)
        self.fuse_heads = int(fuse_heads)
        self.topk_fuse = int(topk_fuse)
        self.proj_dim = int(proj_dim)
        if pool_m is not None and m_fg == 32 and m_bg == 32:
            m_fg = max(int(pool_m) // 2, 1)
            m_bg = max(int(pool_m) - m_fg, 1)
        self.m_fg = int(m_fg)
        self.m_bg = int(m_bg)
        self.pool_m = self.m_fg + self.m_bg
        self.tau_null = float(tau_null)
        self.decoder = str(decoder)
        self.dpt_channels = int(dpt_channels)
        self.dpt_norm = bool(dpt_norm)
        self.dpt_depthwise = bool(dpt_depthwise)
        self.dpt_resscale = bool(dpt_resscale)
        self.deep_sup = bool(deep_sup)
        self.g_contrast_only = bool(g_contrast_only)
        if self.decoder not in ("segdino", "dpt"):
            raise ValueError("Unsupported decoder: {}".format(self.decoder))

        self.rgb_dino = _load_dinov3_backbone(
            dino_repo_dir, dino_checkpoint, encoder_size
        )
        self.t_dino = _load_dinov3_backbone(
            dino_repo_dir, dino_checkpoint, encoder_size
        )

        default_adapter_indices = {
            "small": [6, 7, 8, 9, 10, 11],
            "base": [6, 7, 8, 9, 10, 11],
            "large": list(range(12, 24)),
        }
        if adapter_all:
            adapter_block_indices = list(range(len(self.rgb_dino.blocks)))
        elif adapter_block_indices is None:
            adapter_block_indices = default_adapter_indices[encoder_size]
        self.adapter_block_indices = tuple(int(index) for index in adapter_block_indices)
        self._validate_adapter_indices()

        if self.use_adapter:
            for backbone in (self.rgb_dino, self.t_dino):
                self._inject_adapters(
                    backbone,
                    bottleneck_dim=adapter_bottleneck,
                    scale=adapter_scale,
                    dropout=adapter_dropout,
                )

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("thermal_mean", mean)
        self.register_buffer("thermal_std", std)

        embed_dim = self.rgb_dino.embed_dim
        self.fusion = PrototypeRetrievalFusion(
            dim=embed_dim,
            heads=self.fuse_heads,
            topk=self.topk_fuse,
            proj_dim=self.proj_dim,
            m_fg=self.m_fg,
            m_bg=self.m_bg,
            pool_m=self.pool_m,
            tau_null=self.tau_null,
            per_level_prior=per_level_prior,
            g_contrast_only=self.g_contrast_only,
        )
        if self.decoder == "dpt":
            self.decode_head = SegDINOv2Head(
                nclass=1,
                in_channels=embed_dim,
                features=self.dpt_channels,
                use_norm=self.dpt_norm,
                use_depthwise=self.dpt_depthwise,
                deep_sup=self.deep_sup,
                use_resscale=self.dpt_resscale,
            )
        else:
            self.decode_head = SegDINOHead(nclass=1, in_channels=embed_dim)

        self.freeze_backbone_except_adapters(train_norm=train_norm)
        self._print_trainable_parameter_summary()

    def _validate_adapter_indices(self):
        block_count = len(self.rgb_dino.blocks)
        if len(set(self.adapter_block_indices)) != len(self.adapter_block_indices):
            raise ValueError(
                "adapter_block_indices contains duplicates: {}".format(
                    self.adapter_block_indices
                )
            )
        invalid = [
            index
            for index in self.adapter_block_indices
            if index < 0 or index >= block_count
        ]
        if invalid:
            raise ValueError(
                "Adapter block indices {} are outside the valid range [0, {}).".format(
                    invalid, block_count
                )
            )

    def _inject_adapters(self, backbone, bottleneck_dim, scale, dropout):
        for index in self.adapter_block_indices:
            backbone.blocks[index] = AdapterBlockWrapper(
                block=backbone.blocks[index],
                dim=backbone.embed_dim,
                bottleneck_dim=bottleneck_dim,
                scale=scale,
                dropout=dropout,
            )

    @staticmethod
    def _is_norm_module(module_name, module):
        class_name = module.__class__.__name__.lower()
        leaf_name = module_name.rsplit(".", 1)[-1].lower()
        return (
            isinstance(module, nn.LayerNorm)
            or "norm" in class_name
            or leaf_name.startswith("norm")
            or leaf_name.endswith("_norm")
            or leaf_name.startswith("ln")
        )

    def _iter_backbone_norm_parameters(self):
        for backbone in (self.rgb_dino, self.t_dino):
            for module_name, module in backbone.named_modules():
                if self._is_norm_module(module_name, module):
                    yield from module.parameters(recurse=False)

    def freeze_backbone_except_adapters(self, train_norm=True):
        self.train_norm = train_norm
        for backbone in (self.rgb_dino, self.t_dino):
            backbone.requires_grad_(False)

        for backbone in (self.rgb_dino, self.t_dino):
            for module in backbone.modules():
                if isinstance(module, AdapterBlockWrapper):
                    module.adapter.requires_grad_(True)

        if train_norm:
            for param in self._iter_backbone_norm_parameters():
                param.requires_grad_(True)

        self.decode_head.requires_grad_(True)
        self.fusion.requires_grad_(True)

    def trainable_parameter_summary(self):
        total_params = sum(param.numel() for param in self.parameters())
        trainable_params = sum(
            param.numel() for param in self.parameters() if param.requires_grad
        )
        adapter_params = sum(
            param.numel()
            for module in self.modules()
            if isinstance(module, AdapterBlockWrapper)
            for param in module.adapter.parameters()
        )
        decoder_params = sum(param.numel() for param in self.decode_head.parameters())
        fusion_params = sum(param.numel() for param in self.fusion.parameters())

        norm_param_ids = {
            id(param)
            for param in self._iter_backbone_norm_parameters()
            if param.requires_grad
        }
        norm_trainable_params = sum(
            param.numel()
            for param in self.parameters()
            if id(param) in norm_param_ids
        )

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": trainable_params / max(total_params, 1),
            "adapter_params": adapter_params,
            "decoder_params": decoder_params,
            "fusion_params": fusion_params,
            "norm_trainable_params": norm_trainable_params,
        }

    def _print_trainable_parameter_summary(self):
        summary = self.trainable_parameter_summary()
        print(
            "[PEFT] total params: {total_params:,} | trainable params: "
            "{trainable_params:,} | trainable ratio: {ratio:.4f}%".format(
                ratio=100.0 * summary["trainable_ratio"],
                **summary,
            ),
            flush=True,
        )
        print(
            "[PEFT] adapter params: {adapter_params:,} | decoder params: "
            "{decoder_params:,} | fusion params: {fusion_params:,} | "
            "norm trainable params: {norm_trainable_params:,}".format(**summary),
            flush=True,
        )

    def _extract_features(self, backbone, x):
        return backbone.get_intermediate_layers(
            x,
            n=self.intermediate_layer_idx[self.encoder_size],
        )

    def forward(self, rgb, t, collect_debug=False):
        input_size = rgb.shape[-2:]
        patch_h = input_size[0] // self.patch_size
        patch_w = input_size[1] // self.patch_size

        rgb_features = [_as_tokens(feature) for feature in self._extract_features(self.rgb_dino, rgb)]
        t = (t - self.thermal_mean) / self.thermal_std
        thermal_features = [_as_tokens(feature) for feature in self._extract_features(self.t_dino, t)]

        fused, aux = self.fusion(
            rgb_features,
            thermal_features,
            collect_debug=collect_debug,
        )
        head_out = self.decode_head(fused, patch_h, patch_w)
        if isinstance(head_out, tuple):
            out, deep_outs = head_out
        else:
            out, deep_outs = head_out, []
        out = F.interpolate(
            out,
            size=input_size,
            mode="bilinear",
            align_corners=True,
        )
        b = rgb.shape[0]
        aux["g_map"] = aux.pop("g_logits").reshape(b, 1, patch_h, patch_w)
        aux["alpha_map"] = aux.pop("alpha_tokens").reshape(b, 1, patch_h, patch_w)
        aux["g_gate_map"] = aux.pop("g_tokens").reshape(b, 1, patch_h, patch_w)
        aux["deep_outs"] = deep_outs
        return out, aux

    def set_ablate(self, flag):
        self.fusion.set_ablate(flag)

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, "backbone_eval", False):
            self.rgb_dino.eval()
            self.t_dino.eval()
        return self

    def load_pre(self, pre_model):
        if pre_model is None:
            return
        print("DINOv3 backbones are loaded during model construction.")
        print("Skip legacy pre_model path: {}".format(pre_model))

    def backbone_info(self):
        return {
            "rgb_backbone": "DINOv3",
            "thermal_backbone": "DINOv3",
            "selected_layers": self.intermediate_layer_idx[self.encoder_size],
            "adapter_blocks": list(self.adapter_block_indices),
            "use_adapter": self.use_adapter,
            "train_norm": self.train_norm,
            "patch_size": self.patch_size,
            "embed_dim": self.rgb_dino.embed_dim,
            "fusion": "PrototypeRetrievalFusion",
            "pool_m": self.pool_m,
            "m_fg": self.m_fg,
            "m_bg": self.m_bg,
            "proj_dim": self.proj_dim,
            "topk_fuse": self.topk_fuse,
            "decoder": self.decoder,
            "dpt_channels": self.dpt_channels,
            "dpt_norm": self.dpt_norm,
            "dpt_depthwise": self.dpt_depthwise,
            "dpt_resscale": self.dpt_resscale,
            "deep_sup": self.deep_sup,
            "fuse_heads": self.fuse_heads,
            "tau_null": self.tau_null,
            "g_contrast_only": self.g_contrast_only,
        }
