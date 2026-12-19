"""Compact training, validation and checkpoint reload on CPU."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_policy import fake_encoder
from torch.nn import functional as F

from recipes.protocol import BUDGETS, COMPACT_EXPERT, EXPERT_DROPOUT
from recipes.train import configure_dropout, load
from rei_wam.forecast import ForecastExpert


def make_policy(root, budget):
    args = SimpleNamespace(assets=root, device="cpu", budget=budget)
    with patch("recipes.train.load_video", return_value=fake_encoder()):
        return load(args)[1]


def test_compact_dropout_and_eval(tmp_path):
    model = make_policy(tmp_path, COMPACT_EXPERT)
    expert = model.expert
    assert BUDGETS[COMPACT_EXPERT] == BUDGETS[EXPERT_DROPOUT]
    assert expert.chunk.shape == (1, 8, 192)
    assert expert.blocks[0].ff[0].out_features == 576
    assert sum(p.numel() for p in expert.parameters()) == 2_492_552
    x, t = torch.randn(2, 8, 7), torch.tensor([0.1, 0.9])
    states = torch.randn(2, 4, 8)
    near = torch.randn(2, 4, 100, 384, requires_grad=True)
    far = torch.randn(2, 3, 25, 384, requires_grad=True)
    with torch.no_grad():
        expert.far_gate.fill_(0.25)

    def check_rates(*, attention, residual, ffn):
        assert all(block.self_attn.dropout == attention for block in expert.blocks)
        assert expert.residual_dropout.p == residual
        assert expert.ffn_dropout.p == ffn

    def forward(training):
        expert.train(training)
        calls = []
        hook = expert.residual_dropout.register_forward_hook(
            lambda _module, args, out: calls.append((args[0], out))
        )
        with patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa:
            y = expert(x, t, expert.context((near, far), states))
        hook.remove()
        cross = [c for c in sdpa.call_args_list if c.args[0].shape[1] == 12]
        assert [c.args[1].size(-2) for c in cross] == [400, 400, 75]
        assert all(c.kwargs["dropout_p"] == (0.05 if training else 0) for c in cross)
        assert len(calls) == 6
        assert all(torch.equal(a, b) != training for a, b in calls)
        return y

    configure_dropout(model, COMPACT_EXPERT, 600)
    check_rates(attention=0, residual=0, ffn=0)
    ref = forward(False)
    configure_dropout(model, COMPACT_EXPERT, 601)
    check_rates(attention=0.05, residual=0.02, ffn=0.02)
    pred = forward(True)
    assert pred.shape == (2, 8, 7) and not torch.equal(pred, ref)
    pred.square().mean().backward()
    for feature in (near, far, expert.time[0].weight, expert.final_norm.affine.weight):
        assert torch.isfinite(feature.grad).all() and feature.grad.norm() > 0
    torch.testing.assert_close(forward(False), ref, atol=0, rtol=0)


def test_reload_and_step_replay(tmp_path):
    model = make_policy(tmp_path, COMPACT_EXPERT)
    restored = make_policy(tmp_path, COMPACT_EXPERT)
    restored.restore(model.learned_state())
    x, t = torch.randn(2, 8, 7), torch.rand(2)
    states = torch.randn(2, 4, 8)
    z = torch.randn(2, 4, 100, 384)

    def update(m, step):
        torch.manual_seed(1912 + step)
        configure_dropout(m, COMPACT_EXPERT, step)
        return m.train().expert(x, t, m.expert.context(z, states))

    a = update(model, 10001)
    torch.testing.assert_close(a, update(restored, 10001), rtol=0, atol=0)
    assert not torch.equal(a, update(restored, 10002))
    legacy = make_policy(tmp_path, EXPERT_DROPOUT)
    legacy.expert.load_state_dict(ForecastExpert(True).state_dict(), strict=True)
    configure_dropout(legacy, EXPERT_DROPOUT, 10001)
    assert legacy.expert.chunk.shape[-1] == 256
    assert legacy.expert.residual_dropout.p == 0
    assert all(b.self_attn.dropout == 0 for b in legacy.expert.blocks)


def test_shared_peak_and_preclip_logging(tmp_path):
    import math

    from recipes.protocol import COMPACT_LOW_LR
    from recipes.train import module_grad_norms

    b = BUDGETS[COMPACT_LOW_LR]
    assert (b.steps, b.warmup, b.batch) == (100000, 600, 24)
    assert b.rates(600) == (1e-6, 1e-6)
    for step, expected in [
        (1, 1e-6 / 600),
        (300, 5e-7),
        (50300, 5.5e-7),
        (100000, 1e-7),
    ]:
        assert all(math.isclose(v, expected) for v in b.rates(step))
    model = make_policy(tmp_path, COMPACT_LOW_LR)
    configure_dropout(model, COMPACT_LOW_LR, 601)
    assert model.expert.chunk.shape[-1] == 192
    assert model.expert.residual_dropout.p == model.expert.ffn_dropout.p == 0.02
    assert all(block.self_attn.dropout == 0.05 for block in model.expert.blocks)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
            p.grad.flatten()[0] = 1.0
    norms = module_grad_norms(model)
    assert len(norms) == 14 and norms["lora_2"] > 0
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), b.clip)
    assert math.isclose(math.hypot(*norms.values()), before.item(), rel_tol=1e-5)
    assert math.isclose(math.hypot(*module_grad_norms(model).values()), 1, rel_tol=1e-5)
