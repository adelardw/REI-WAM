import torch
from unittest.mock import patch
from test_compact_expert import make_policy
from recipes.protocol import FULL_WARMUP

def test_static(tmp_path):
    m = make_policy(tmp_path, FULL_WARMUP)
    states = torch.randn(1,4,8)
    views = torch.randn(1,2,200,768,requires_grad=True)
    z = m.predictor(views,states)
    assert [v.shape for v in z] == [(1,4,100,384),(1,3,25,384)]
    assert not hasattr(m.predictor,'command')
    noise = torch.randn(1,8,7)
    fm, vis = m.losses(z,states,torch.randn_like(noise),torch.randn(1,4,100,768),noise,torch.rand(1))
    fm.sum().backward(retain_graph=True)
    assert m.predictor.out.weight.grad is None
    for v in (views, m.predictor.query,m.expert.kv.weight):
        assert v.grad.norm()>0 and v.grad.isfinite().all()
    vis.sum().backward()
    assert m.predictor.out.weight.grad.norm()>0
    m.eval()
    counts=[]
    def record(module,args,result):
        counts.append(module)
    for module in (m.predictor,m.expert.kv,m.expert,m.predictor.out):
        module.register_forward_hook(record)
    with patch.object(m,'prepare',side_effect=lambda *a:m.predictor(views,states)):
        out=m.sample(None,None,states,noise)
        assert [counts.count(v) for v in (m.predictor,m.expert.kv,m.expert,m.predictor.out)]==[1,1,5,0]
        torch.testing.assert_close(out,m.sample(None,None,states,noise))
        assert not torch.equal(out,m.sample(None,None,states,-noise))
