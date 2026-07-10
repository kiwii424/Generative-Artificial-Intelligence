"""From-scratch conditional EDM UNet (ADM/EDM style, no diffusers).

- ResBlock: GroupNorm+SiLU+Conv with AdaGN (scale/shift from time+cond embedding)
- Self-attention at resolutions {16, 8}
- Noise embedding: sinusoidal(c_noise) -> MLP
- Conditioning: [CLIP_pooled || animal_emb || object_emb] -> MLP, with a learnable
  null embedding for classifier-free guidance (whole cond replaced when dropped)

The network outputs F_theta; EDM preconditioning (D = c_skip*x + c_out*F) is applied
in edm.py so train & sample share one code path.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class PositionalEmbedding(nn.Module):
    """Sinusoidal embedding of a continuous scalar (c_noise = 0.25*ln(sigma))."""

    def __init__(self, dim, max_period=10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, x):  # x: (B,)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=x.device).float() / half
        )
        args = x[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, groups=32, dropout=0.1):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(groups, in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * out_ch))
        self.out_norm = nn.GroupNorm(groups, out_ch)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1)),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb).chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.out_layers(h)
        return self.skip(x) + h


class AttnBlock(nn.Module):
    def __init__(self, ch, groups=32, head_ch=64):
        super().__init__()
        self.num_heads = max(1, ch // head_ch)
        assert ch % self.num_heads == 0
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = zero_module(nn.Conv2d(ch, ch, 1))

    def forward(self, x):
        B, ch, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, ch // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]              # (B, heads, dh, HW)
        # (B, heads, HW, dh) for memory-efficient SDPA (handles 1/sqrt(dh) scaling)
        out = F.scaled_dot_product_attention(
            q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        out = out.transpose(-1, -2).reshape(B, ch, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class EmbedSequential(nn.Module):
    """Sequential that passes emb only to ResBlocks."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, emb):
        for layer in self.layers:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x


class Conditioning(nn.Module):
    """[CLIP_pooled || animal_emb || object_emb] -> MLP, with learnable null for CFG."""

    def __init__(self, n_animals, n_objects, out_dim,
                 clip_dim=C.CLIP_DIM, a_emb=C.ANIMAL_EMB, o_emb=C.OBJECT_EMB):
        super().__init__()
        self.animal = nn.Embedding(n_animals, a_emb)
        self.object = nn.Embedding(n_objects, o_emb)
        self.mlp = nn.Sequential(
            nn.Linear(clip_dim + a_emb + o_emb, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.null = nn.Parameter(torch.zeros(out_dim))

    def forward(self, clip, a_idx, o_idx, drop):
        c = torch.cat([clip, self.animal(a_idx), self.object(o_idx)], dim=-1)
        c = self.mlp(c)
        if drop is not None:
            c = torch.where(drop[:, None], self.null[None, :].to(c.dtype), c)
        return c


class UNet(nn.Module):
    def __init__(self, n_animals, n_objects,
                 in_ch=C.IN_CHANNELS, base=C.BASE_CHANNELS, ch_mult=C.CHANNEL_MULT,
                 num_res_blocks=C.NUM_RES_BLOCKS, attn_res=C.ATTN_RESOLUTIONS,
                 img_size=C.IMG_SIZE, groups=C.NUM_GROUPS, dropout=C.DROPOUT,
                 head_ch=C.HEAD_CHANNELS, emb_dim=C.EMB_DIM):
        super().__init__()
        self.emb_dim = emb_dim
        self.pos_emb = PositionalEmbedding(base)
        self.time_mlp = nn.Sequential(
            nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cond = Conditioning(n_animals, n_objects, emb_dim)

        def attn_here(res):
            return res in attn_res

        # Down
        self.input_blocks = nn.ModuleList(
            [EmbedSequential(nn.Conv2d(in_ch, base, 3, padding=1))])
        chans = [base]
        ch = base
        ds = img_size
        for level, mult in enumerate(ch_mult):
            out_ch = base * mult
            for _ in range(num_res_blocks):
                layers = [ResBlock(ch, out_ch, emb_dim, groups, dropout)]
                ch = out_ch
                if attn_here(ds):
                    layers.append(AttnBlock(ch, groups, head_ch))
                self.input_blocks.append(EmbedSequential(*layers))
                chans.append(ch)
            if level != len(ch_mult) - 1:
                self.input_blocks.append(EmbedSequential(Downsample(ch)))
                chans.append(ch)
                ds //= 2

        # Middle
        self.middle = EmbedSequential(
            ResBlock(ch, ch, emb_dim, groups, dropout),
            AttnBlock(ch, groups, head_ch),
            ResBlock(ch, ch, emb_dim, groups, dropout),
        )

        # Up
        self.output_blocks = nn.ModuleList()
        for level, mult in list(enumerate(ch_mult))[::-1]:
            out_ch = base * mult
            for i in range(num_res_blocks + 1):
                skip_ch = chans.pop()
                layers = [ResBlock(ch + skip_ch, out_ch, emb_dim, groups, dropout)]
                ch = out_ch
                if attn_here(ds):
                    layers.append(AttnBlock(ch, groups, head_ch))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(ch))
                    ds *= 2
                self.output_blocks.append(EmbedSequential(*layers))

        self.out = nn.Sequential(
            nn.GroupNorm(groups, ch), nn.SiLU(),
            zero_module(nn.Conv2d(ch, in_ch, 3, padding=1)),
        )

    def forward(self, x, c_noise, clip, a_idx, o_idx, drop=None):
        emb = self.time_mlp(self.pos_emb(c_noise)) + self.cond(clip, a_idx, o_idx, drop)
        hs = []
        h = x
        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)
        h = self.middle(h, emb)
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        return self.out(h)


def build_unet(n_animals, n_objects, variant="base"):
    if variant == "base":
        return UNet(n_animals, n_objects)
    if variant == "small":
        return UNet(n_animals, n_objects, base=96)
    if variant == "tiny":
        return UNet(n_animals, n_objects, base=32, ch_mult=(1, 2, 2), attn_res=(8,))
    raise ValueError(variant)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_model(ckpt_path, device):
    """Load an EMA checkpoint saved by train.py. Returns (model, ckpt_dict)."""
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["config"]
    model = build_unet(len(cfg["animals"]), len(cfg["objects"]), cfg["variant"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


if __name__ == "__main__":
    # local smoke: build + forward + param count (torch only, no data)
    import sys
    variant = sys.argv[1] if len(sys.argv) > 1 else "base"
    dev = C.get_device()
    net = build_unet(10, 10, variant).to(dev)
    n = count_params(net)
    print(f"variant={variant} params={n/1e6:.2f}M device={dev}")
    B = 4
    x = torch.randn(B, 3, 64, 64, device=dev)
    c_noise = torch.randn(B, device=dev)
    clip = torch.randn(B, C.CLIP_DIM, device=dev)
    a = torch.randint(0, 10, (B,), device=dev)
    o = torch.randint(0, 10, (B,), device=dev)
    drop = torch.zeros(B, dtype=torch.bool, device=dev)
    y = net(x, c_noise, clip, a, o, drop)
    print("forward ok, out shape", tuple(y.shape))
    drop[:] = True
    y2 = net(x, c_noise, clip, a, o, drop)
    print("null-cond forward ok, out shape", tuple(y2.shape))
