import torch

from curate import active
from curate.attribution import last_layer_grads
from curate.continual import EWC, ReplayBuffer
from curate.model import SignNet
from curate.ood import Mahalanobis, auroc, energy_score, fpr_at_tpr, msp_score


def test_entropy_and_margin_prefer_uncertain():
    logits = torch.tensor([[10.0, 0, 0], [1.0, 1.0, 1.0], [3.0, 2.9, 0]])
    assert active.entropy_select(logits, 1).item() == 1
    assert active.margin_select(logits, 1).item() in (1, 2)
    assert active.margin_select(logits, 3)[0].item() == 1  # exact tie between top two classes


def test_random_select_is_deterministic_and_unique():
    a, b = active.random_select(100, 10, seed=3), active.random_select(100, 10, seed=3)
    assert torch.equal(a, b) and len(set(a.tolist())) == 10


def test_coreset_picks_far_points_first():
    pool = torch.tensor([[0.0, 0], [0.1, 0], [10, 10], [-10, 10]])
    labeled = torch.tensor([[0.0, 0]])
    picks = active.coreset_select(pool, labeled, 2).tolist()
    assert set(picks) == {2, 3}


def test_badge_embedding_matches_autograd():
    torch.manual_seed(0)
    head = torch.nn.Linear(4, 3, bias=False)
    emb = torch.randn(1, 4)
    logits = head(emb)
    yhat = logits.argmax(1)
    torch.nn.functional.cross_entropy(logits, yhat).backward()
    ours = active.badge_embeddings(logits.detach(), emb)
    assert torch.allclose(ours.view(3, 4), head.weight.grad, atol=1e-6)


def test_kmeanspp_returns_k_distinct():
    x = torch.randn(50, 5)
    picks = active.kmeanspp_select(x, 10, seed=0)
    assert len(set(picks.tolist())) == 10


def test_ood_scores_rank_confident_inputs_as_in_distribution():
    confident = torch.tensor([[12.0, 0, 0]])
    flat = torch.tensor([[0.1, 0.0, 0.05]])
    assert msp_score(confident) < msp_score(flat)
    assert energy_score(confident) < energy_score(flat)


def test_mahalanobis_flags_far_cluster():
    torch.manual_seed(0)
    emb = torch.cat([torch.randn(200, 4), torch.randn(200, 4) + 5])
    y = torch.cat([torch.zeros(200), torch.ones(200)]).long()
    m = Mahalanobis(emb, y, 2)
    near, far = m.score(torch.zeros(1, 4)), m.score(torch.full((1, 4), -20.0))
    assert far > near


def test_auroc_and_fpr():
    s_in, s_out = torch.tensor([0.0, 1.0, 2.0]), torch.tensor([3.0, 4.0])
    assert auroc(s_in, s_out) == 1.0
    assert auroc(s_out, s_in) == 0.0
    assert fpr_at_tpr(s_in, s_out) == 0.0
    assert abs(auroc(torch.tensor([1.0, 2]), torch.tensor([1.0, 2])) - 0.5) < 1e-9


def test_last_layer_grads_match_autograd():
    torch.manual_seed(0)
    model = SignNet(5).eval()
    x = torch.randint(0, 255, (2, 3, 32, 32), dtype=torch.uint8)
    y = torch.tensor([1, 3])
    ours = last_layer_grads(model, x, y)
    for i in range(2):
        model.zero_grad()
        from curate.data import normalize

        torch.nn.functional.cross_entropy(model(normalize(x[i : i + 1])), y[i : i + 1]).backward()
        ref = torch.cat([model.head.weight.grad, model.head.bias.grad.unsqueeze(1)], dim=1).flatten()
        assert torch.allclose(ours[i], ref, atol=1e-5)


def test_replay_buffer_capacity_and_coverage():
    buf = ReplayBuffer(50, seed=0)
    buf.add(torch.arange(1000))
    idx = buf.indices()
    assert len(idx) == 50 and len(set(idx.tolist())) == 50
    assert idx.max() > 500  # reservoir keeps late items too


def test_ewc_penalty_zero_at_anchor_and_positive_after_change():
    torch.manual_seed(0)
    model = SignNet(3)
    x = torch.randint(0, 255, (20, 3, 32, 32), dtype=torch.uint8)
    y = torch.randint(0, 3, (20,))
    ewc = EWC(lam=1.0)
    ewc.consolidate(model, x, y, n=20, batch_size=10)
    assert ewc.penalty(model).item() == 0.0
    with torch.no_grad():
        model.head.weight.add_(1.0)
    assert ewc.penalty(model).item() > 0
