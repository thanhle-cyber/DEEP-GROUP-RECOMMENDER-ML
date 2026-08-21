"""Forward-shape, freezing and checkpoint tests for every model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.aggregator import GroupAggregationMLP
from src.models.backbones import GMF, NCF, build_backbone
from src.models.baselines import build_baseline
from src.models.checkpoint import describe, list_checkpoints, load_model, save_checkpoint
from src.models.group_models import GroupModel, build_group_model

N_USERS, N_ITEMS, K, B = 943, 1682, 8, 5


@pytest.mark.parametrize("kind", ["gmf", "ncf"])
def test_backbone_forward_shape(kind):
    model = build_backbone(kind, N_USERS, N_ITEMS, factors=K)
    users = torch.randint(0, N_USERS, (B,))
    items = torch.randint(0, N_ITEMS, (B,))
    out = model(users, items)
    assert out.shape == (B,)
    assert torch.isfinite(out).all()


def test_backbone_embedding_shapes():
    gmf = GMF(N_USERS, N_ITEMS, factors=K)
    assert gmf.user_embedding.weight.shape == (N_USERS, K)
    assert gmf.item_embedding.weight.shape == (N_ITEMS, K)
    ncf = NCF(N_USERS, N_ITEMS, factors=K, layers=[64, 32, 16, 8])
    assert ncf.user_latent_dim == K


def test_forward_from_user_latent_matches_embedding_path():
    for kind in ("gmf", "ncf"):
        model = build_backbone(kind, 50, 40, factors=K).eval()
        users = torch.randint(0, 50, (B,))
        items = torch.randint(0, 40, (B,))
        with torch.no_grad():
            a = model(users, items)
            b = model.forward_from_user_latent(model.user_embedding(users), items)
        assert torch.allclose(a, b, atol=1e-6)


def test_forward_from_user_latent_rejects_wrong_shape():
    model = build_backbone("gmf", 50, 40, factors=K)
    with pytest.raises(ValueError):
        model.forward_from_user_latent(torch.zeros(B, K + 1), torch.zeros(B, dtype=torch.long))


def test_sigmoid_scaled_output_within_rating_range():
    model = build_backbone("ncf", 50, 40, factors=K, output="sigmoid_scaled",
                           rating_min=1.0, rating_max=5.0)
    out = model(torch.randint(0, 50, (32,)), torch.randint(0, 40, (32,)))
    detached = out.detach()
    assert float(detached.min()) >= 1.0 and float(detached.max()) <= 5.0


def test_aggregator_shape_and_paper_layers():
    agg = GroupAggregationMLP(N_USERS, layers=[64, 32, 16, 8], activation="relu")
    assert agg.out_dim == 8
    out = agg(torch.zeros(B, N_USERS))
    assert out.shape == (B, 8)
    widths = [m.out_features for m in agg.net if isinstance(m, torch.nn.Linear)]
    assert widths == [64, 32, 16, 8]
    assert any(isinstance(m, torch.nn.ReLU) for m in agg.net)


def test_aggregator_rejects_wrong_input_dim():
    agg = GroupAggregationMLP(20, layers=[8])
    with pytest.raises(ValueError):
        agg(torch.zeros(B, 21))


@pytest.mark.parametrize("kind,expected", [("gmf", "ggmf"), ("ncf", "gncf")])
def test_group_model_forward_and_name(kind, expected):
    model = build_group_model(kind, N_USERS, N_ITEMS, factors=K,
                              agg_layers=[64, 32, 16, 8], ncf_layers=[64, 32, 16, 8])
    assert model.name == expected
    multi_hot = torch.zeros(B, N_USERS)
    multi_hot[:, :3] = 1.0
    items = torch.randint(0, N_ITEMS, (B,))
    out = model(multi_hot, items)
    assert out.shape == (B,)
    assert model.group_latent(multi_hot).shape == (B, K)


def test_group_model_dim_mismatch_raises():
    with pytest.raises(ValueError):
        build_group_model("gmf", N_USERS, N_ITEMS, factors=8, agg_layers=[64, 32, 16])


def test_backbone_is_frozen_during_group_training():
    model = build_group_model("gmf", 50, 40, factors=K, agg_layers=[16, K])
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.aggregator.parameters())
    before = model.backbone.user_embedding.weight.detach().clone()
    opt = torch.optim.Adam(model.trainable_parameters(), lr=0.1)
    multi_hot = torch.zeros(4, 50)
    multi_hot[:, :2] = 1.0
    items = torch.randint(0, 40, (4,))
    loss = torch.nn.functional.l1_loss(model(multi_hot, items), torch.full((4,), 4.0))
    loss.backward()
    opt.step()
    assert torch.equal(before, model.backbone.user_embedding.weight)
    assert model.backbone.user_embedding.weight.grad is None
    model.train()
    assert not model.backbone.training  # frozen backbone stays in eval mode


def test_unfreeze_enables_backbone_grads():
    model = build_group_model("ncf", 30, 20, factors=K, agg_layers=[16, K], ncf_layers=[16, 8])
    model.unfreeze()
    assert all(p.requires_grad for p in model.backbone.parameters())


@pytest.mark.parametrize("variant", ["ipa", "mo_avg"])
@pytest.mark.parametrize("kind", ["gmf", "ncf"])
def test_baseline_forward_shape_and_name(variant, kind):
    backbone = build_backbone(kind, 60, 50, factors=K, ncf_layers=[16, 8])
    model = build_baseline(variant, backbone)
    multi_hot = torch.zeros(B, 60)
    multi_hot[0, [1, 2, 3]] = 1.0
    multi_hot[1:, [4, 5]] = 1.0
    items = torch.randint(0, 50, (B,))
    out = model(multi_hot, items)
    assert out.shape == (B,)
    assert model.name == f"{variant}_{kind}"


def test_ipa_equals_mean_of_individual_predictions():
    backbone = build_backbone("ncf", 40, 30, factors=K, ncf_layers=[16, 8]).eval()
    ipa = build_baseline("ipa", backbone).eval()
    members = [3, 7, 11]
    item = 5
    multi_hot = torch.zeros(1, 40)
    multi_hot[0, members] = 1.0
    with torch.no_grad():
        group = float(ipa(multi_hot, torch.tensor([item])).item())
        individual = backbone(
            torch.tensor(members), torch.full((len(members),), item, dtype=torch.long)
        )
    assert group == pytest.approx(float(individual.mean()), abs=1e-5)


def test_mo_avg_equals_head_on_mean_embedding():
    backbone = build_backbone("gmf", 40, 30, factors=K).eval()
    mo = build_baseline("mo_avg", backbone).eval()
    members = [1, 2]
    multi_hot = torch.zeros(1, 40)
    multi_hot[0, members] = 1.0
    with torch.no_grad():
        got = float(mo(multi_hot, torch.tensor([4])).item())
        latent = backbone.user_embedding.weight[members].mean(dim=0, keepdim=True)
        want = float(backbone.forward_from_user_latent(latent, torch.tensor([4])).item())
    assert got == pytest.approx(want, abs=1e-6)


def test_group_prediction_is_permutation_invariant():
    model = build_group_model("gmf", 60, 40, factors=K, agg_layers=[16, K]).eval()
    items = torch.tensor([2])
    a = torch.zeros(1, 60)
    a[0, [1, 5, 9]] = 1.0
    b = torch.zeros(1, 60)
    b[0, [9, 1, 5]] = 1.0
    with torch.no_grad():
        assert torch.allclose(model(a, items), model(b, items))


@pytest.mark.parametrize("model_type", ["gmf", "ncf", "ggmf", "gncf"])
def test_checkpoint_round_trip(tmp_path, model_type):
    arch = {
        "n_users": 60, "n_items": 40, "factors": K, "ncf_layers": [16, 8],
        "dropout": 0.0, "output": "linear", "rating_min": 1.0, "rating_max": 5.0,
        "agg_layers": [16, K], "agg_activation": "relu", "freeze_backbone": True,
    }
    if model_type in ("gmf", "ncf"):
        model = build_backbone(model_type, **{k: arch[k] for k in
                                              ("n_users", "n_items", "factors", "ncf_layers",
                                               "dropout", "output", "rating_min", "rating_max")})
        stage = "individual"
    else:
        model = build_group_model("gmf" if model_type == "ggmf" else "ncf", **arch)
        stage = "group"
    path = tmp_path / f"{model_type}.pt"
    save_checkpoint(path, model, model_type=model_type, stage=stage, arch=arch,
                    data_meta={"dataset": "synthetic", "n_users": 60, "n_items": 40},
                    train_meta={"lr": 0.001, "target": "mean"},
                    metrics={"test": {"mae": 0.5}})
    loaded, blob = load_model(path)
    assert blob["model_type"] == model_type and blob["stage"] == stage
    assert type(loaded) is type(model)
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.allclose(v1, v2)
    info = describe(path)
    assert info["model_type"] == model_type and info["n_users"] == 60
    found = list_checkpoints(tmp_path)
    assert any(Path_ok(c["path"], model_type) for c in found)
    if isinstance(loaded, GroupModel):
        multi_hot = torch.zeros(2, 60)
        multi_hot[:, :2] = 1.0
        assert loaded(multi_hot, torch.tensor([1, 2])).shape == (2,)


def Path_ok(path: str, model_type: str) -> bool:
    return path.endswith(f"{model_type}.pt")


def test_predictions_are_finite_for_all_group_sizes():
    model = build_group_model("ncf", 60, 40, factors=K, agg_layers=[16, K], ncf_layers=[16, 8]).eval()
    for size in range(2, 11):
        multi_hot = torch.zeros(1, 60)
        multi_hot[0, list(range(size))] = 1.0
        with torch.no_grad():
            out = model(multi_hot, torch.tensor([3]))
        assert np.isfinite(float(out.item()))
