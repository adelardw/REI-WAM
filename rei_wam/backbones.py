"""Local weights only. Put the upstream vjepa2 checkout on PYTHONPATH."""

import torch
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


def load_text(path):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32)
    return model.requires_grad_(False).eval(), tokenizer
