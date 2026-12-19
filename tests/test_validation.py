from types import SimpleNamespace
from unittest.mock import patch

import torch

from recipes.protocol import BUDGETS, FULL_WARMUP
from recipes.train import validate
from test_compact_expert import make_policy


def test_validation_matches_one_training_draw(tmp_path):
    budget = BUDGETS[FULL_WARMUP]
    model = make_policy(tmp_path, FULL_WARMUP).eval()
    n = 5
    batch = dict(frames=torch.randn(n, 2, 200, 768), prefix=torch.arange(n),
                 states=torch.randn(n, 4, 8), actions=torch.randn(n, 8, 7),
                 targets=torch.randn(n, 4, 100, 768))

    def get(ids, encoder, validation):
        assert validation
        return {key: value[ids] for key, value in batch.items()}

    data = SimpleNamespace(ids=range(n), device='cpu', get=get)
    gen = torch.Generator().manual_seed(2027)
    noise = torch.randn(n, 8, 7, generator=gen)
    tau = torch.rand(n, generator=gen)
    weight = 6.85
    valid = torch.tensor([[1,1,1], [1,1,0], [1,0,0], [0,0,0], [1,1,1]], dtype=torch.bool)
    far = torch.randn(n, 3, 25, 768)
    ids = torch.arange(n * 3).reshape(n, 3)
    labels = (far.flatten(0, 1).numpy(), ids.numpy(), valid.numpy())
    def fake_targets(encoder, frames, mask):
        result = torch.zeros_like(far[:len(mask)])
        result[mask] = frames
        return result
    with torch.no_grad(), patch('recipes.train.far_targets', side_effect=fake_targets):
        # Replace the image backbone only. Use real predictor, expert and loss.
        with patch.object(model, 'prepare', side_effect=lambda x, t, s: model.predictor(x, s)):
            truth = dict(batch, targets=(batch["targets"], far, valid))
            fm, video = model(**truth, noise=noise, tau=tau)
            expected = fm.mean() + weight * video.mean(0).sum()
            for micro in [2, 5]:
                with patch.object(model, 'losses', wraps=model.losses) as losses:
                    out = validate(model, None, data, micro, weight, labels, budget=budget)
                    actual_tau = torch.cat([c.args[-1] for c in losses.call_args_list])
                    torch.testing.assert_close(actual_tau, tau)
                torch.testing.assert_close(torch.tensor(out['flow']), fm.mean())
                torch.testing.assert_close(torch.tensor(out['loss']), expected)
                assert not model.training
