"""Local weights only. Put the upstream vjepa2 checkout on PYTHONPATH."""

from safetensors.torch import load_file


def load_video(path):
    from app.vjepa_2_1.models.vision_transformer import vit_base

    encoder = vit_base(
        img_size=(384, 384),
        patch_size=16,
        num_frames=64,
        tubelet_size=2,
        use_sdpa=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    )
    encoder.load_state_dict(load_file(str(path)))
    return encoder.requires_grad_(False).eval()
