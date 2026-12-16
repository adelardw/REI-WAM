"""One frozen InternVL. Only instruction positions are exported to V-JEPA."""

import torch
from torch.nn import functional as F

REVISION = "014c0583a0d4bedf29fbe2dbff4f865eb998e171"
WEIGHTS = "fdf8d51c7db5e31938300642b1bebce7f28592a2adefafc931cb8c21a8395517"


def shift_keys(keys, offset, inverse_freq):
    """Undo just the constant image prefix offset in Qwen's split-half layout."""
    phase = offset * inverse_freq.float()
    a, b = keys.float().chunk(2, dim=-1)
    c, s = phase.cos(), phase.sin()
    return torch.cat((a * c + b * s, b * c - a * s), -1).to(keys.dtype)


class InstructionReader:
    def __init__(self, path, device):
        from transformers import AutoTokenizer, InternVLForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = (
            InternVLForConditionalGeneration.from_pretrained(
                path, dtype=dtype, local_files_only=True
            )
            .to(device)
            .requires_grad_(False)
            .eval()
        )
        self.image = "<img>" + "<IMG_CONTEXT>" * 256 + "</img>\n"
        self.header = self.tokenizer.encode(self.image, add_special_tokens=False)
        if self.header.count(self.model.config.image_token_id) != 256:
            raise ValueError("Wrong single-tile image prefix")

    def pixels(self, rgb):
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB [batch,height,width,3]")
        x = rgb.to(self.model.device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(
            x, (448, 448), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
        mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return ((x - mean) / std).to(self.model.dtype)

    @torch.no_grad()
    def prefill(self, texts, rgb=None):
        tokens = self.tokenizer(
            [t + "\n" for t in texts],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.model.device)
        ids, valid = tokens.input_ids, tokens.attention_mask.bool()
        offset, mask, pixels = 0, valid, None
        if rgb is not None:
            if len(rgb) != len(texts):
                raise ValueError("One current frame per instruction")
            pixels = self.pixels(rgb)
            offset = len(self.header)
            ids = torch.cat((ids.new_tensor(self.header).expand(len(ids), -1), ids), 1)
            mask = F.pad(valid, (offset, 0), value=True)
        cache = self.model.model(
            input_ids=ids,
            attention_mask=mask.long(),
            pixel_values=pixels,
            use_cache=True,
        ).past_key_values
        layers = cache.layers[1::2]
        k = torch.stack([x.keys[:, :, offset:] for x in layers], 1)
        v = torch.stack([x.values[:, :, offset:] for x in layers], 1)
        if k.shape != (len(ids), 12, 2, valid.size(1), 64):
            raise ValueError("Expected twelve layers of two 64-channel KV heads")
        if offset:
            freq = self.model.model.language_model.rotary_emb.inv_freq
            k = shift_keys(k, offset, freq)
        return torch.stack((k, v), 2).half(), valid

    @torch.no_grad()
    def observe(self, text, rgb=None, *, generate_text=False, max_new_tokens=64):
        """Optional independent chat response. Decoded text never feeds controls."""
        prefix = self.prefill([text], rgb)
        if not generate_text:
            return prefix, None
        chat = [{"role": "user", "content": ("" if rgb is None else self.image) + text}]
        prompt = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        args = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(
            self.model.device
        )
        if rgb is not None:
            args["pixel_values"] = self.pixels(rgb)
        ids = self.model.generate(
            **args, do_sample=False, max_new_tokens=max_new_tokens
        )
        return prefix, self.tokenizer.decode(
            ids[0, args.input_ids.shape[1] :], skip_special_tokens=True
        )
