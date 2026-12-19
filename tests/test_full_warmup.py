from types import SimpleNamespace
import numpy as np
import torch
from recipes.protocol import FULL_WARMUP, BUDGETS
from recipes.batches import Windows
from recipes.train import configure_dropout, module_grad_norms
from test_compact_expert import make_policy


def test_full_warmup(tmp_path):
    b = BUDGETS[FULL_WARMUP]
    assert (b.steps, b.warmup, b.batch) == (100000, 20000, 48)
    rates = np.array([b.rates(i) for i in range(1, 100001)])
    assert np.array_equal(*rates.T)
    assert np.all(np.diff(rates[:20000, 0]) > 0)
    assert np.all(np.diff(rates[19999:, 0]) < 0)
    np.testing.assert_allclose(rates[[9999, 19999, -1], 0], [3e-5, 6e-5, 6e-6])
    m = make_policy(tmp_path, FULL_WARMUP)
    assert (
        m.expert.chunk.shape[-1] == 256 and m.expert.blocks[0].ff[0].out_features == 768
    )
    for step, att, p in [(20000, 0, 0), (20001, 0.05, 0.02)]:
        configure_dropout(m, FULL_WARMUP, step)
        assert m.expert.residual_dropout.p == m.expert.ffn_dropout.p == p
        assert m.expert.blocks[0].self_attn.dropout == att
    for param in m.parameters():
        if param.requires_grad:
            param.grad = torch.zeros_like(param)
    assert len(module_grad_norms(m)) == 14


def test_batch_pairing():
    d = SimpleNamespace(names=["test"], task=np.zeros(50, dtype=int))
    reader = SimpleNamespace(prefill=lambda labels, rgb: (rgb, rgb))
    data = SimpleNamespace(
        reader=reader,
        train=[d],
        frames=[(np.arange(50), None)],
        rows=np.stack((np.zeros(50, int), np.arange(50)), 1),
        pairs=np.array([[48, 49]]),
    )
    rows = np.arange(48)
    noise, t = torch.randn(48, 8, 7), torch.rand(48)
    pics = Windows.plan(data, rows, noise, t, 20000)
    assert len(pics) == 6 and max(pics) < 44
    assert rows[-4:].tolist() == [48, 49, 48, 49]
    torch.testing.assert_close(noise[-4::2], noise[-3::2])
    torch.testing.assert_close(t[-4::2], t[-3::2])
