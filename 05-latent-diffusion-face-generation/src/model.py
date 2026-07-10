"""UNet architecture (trained from scratch - the only allowed pretrained model is the VAE)."""

from diffusers import UNet2DModel

# Latent space: 256x256x3 --(sd-vae-ft-mse, f8)--> 32x32x4
LATENT_SIZE = 32
LATENT_CHANNELS = 4
VAE_SCALING_FACTOR = 0.18215  # encode: multiply, decode: divide


def build_unet(variant="base"):
    """Randomly initialized UNet2DModel for 32x32x4 latents.

    variant:
        base  - Phase 1 default (~70M params)
        large - Phase 2 sweep candidate
        tiny  - local MPS smoke test only
    """
    common = dict(
        sample_size=LATENT_SIZE,
        in_channels=LATENT_CHANNELS,
        out_channels=LATENT_CHANNELS,
        layers_per_block=2,
        norm_num_groups=32,
        dropout=0.1,
    )
    if variant == "base":
        return UNet2DModel(
            block_out_channels=(128, 256, 512, 512),  # 32 -> 16 -> 8 -> 4
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=8,
            **common,
        )
    if variant == "large":
        return UNet2DModel(
            block_out_channels=(192, 384, 768, 768),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=8,
            **common,
        )
    if variant == "tiny":
        common["norm_num_groups"] = 16
        return UNet2DModel(
            block_out_channels=(32, 64),
            down_block_types=("DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=8,
            **common,
        )
    raise ValueError(f"Unknown variant: {variant}")


if __name__ == "__main__":
    for v in ("base", "large", "tiny"):
        m = build_unet(v)
        n = sum(p.numel() for p in m.parameters())
        print(f"{v}: {n / 1e6:.1f}M params")
