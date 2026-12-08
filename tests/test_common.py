"""Vector math in code/common.py (the study's extraction recipe)."""
import numpy as np
import pytest

pytest.importorskip("torch")
import common  # noqa: E402


def test_project_out_leaves_orthogonal_vector():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(16, 3)))[0].T          # 3 orthonormal rows
    v = rng.normal(size=16)
    w = common.project_out(v, basis)
    assert np.allclose(basis @ w, 0, atol=1e-10)


def test_diff_vector_is_mean_difference_without_denoising():
    acts = np.array([[1.0, 0], [3, 0], [0, 1], [0, 3]])
    cats = ["H1", "H2", "B", "C1"]
    v = common.diff_vector(acts, cats, ["H1", "H2"], denoise=False)
    assert np.allclose(v, [2 - 0, 0 - 2])


def test_diff_vector_denoising_removes_the_main_control_axis():
    rng = np.random.default_rng(1)
    ctrl = np.c_[rng.normal(scale=10, size=200), rng.normal(scale=0.1, size=200)]   # controls vary along x
    pos = ctrl[:50] + [5.0, 1.0]
    acts = np.r_[pos, ctrl]
    cats = ["H1"] * 50 + ["B"] * 200
    v = common.diff_vector(acts, cats, ["H1"])
    basis = common._pca_basis(ctrl)
    assert basis.shape[0] == 1 and abs(basis[0, 0]) > 0.99          # the controls' one big axis is ~x
    assert np.allclose(basis @ v, 0, atol=1e-10) and v[1] > 0.5     # removed exactly; the y offset survives
    assert abs(v[0]) < 0.01


def test_auc_of_perfect_and_reversed_separation():
    acts = np.array([[2.0], [3.0], [-1.0], [-2.0]])
    cats = ["H1", "H1", "B", "B"]
    assert common.auc_of(acts, cats, np.array([1.0]), ["H1"]) == 1.0
    assert common.auc_of(acts, cats, np.array([-1.0]), ["H1"]) == 0.0
    assert np.isnan(common.auc_of(acts, ["B"] * 4, np.array([1.0]), ["H1"]))


def test_kfold_auc_on_separable_sets():
    # every sentence varies a lot along one nuisance axis (dim 1: the top control PC, which the denoising removes)
    # and a little elsewhere; the positives are shifted along dim 0
    rng = np.random.default_rng(2)
    n_sets, per = 10, 6
    acts, cats, sets = [], [], []
    for s in range(n_sets):
        for i in range(per):
            pos = i < 3
            x = rng.normal(scale=0.3, size=8)
            x[1] += rng.normal(scale=10)
            x[0] += 3.0 if pos else 0.0
            acts.append(x)
            cats.append("H1" if pos else "B")
            sets.append(f"s{s}")
    mean, sd = common.kfold_auc(np.array(acts), cats, sets, ["H1"])
    assert mean == 1.0 and sd == 0.0


def test_cosine_and_zscore():
    assert common.cosine(np.r_[1.0, 0], np.r_[2.0, 0]) == pytest.approx(1.0)
    assert np.isnan(common.cosine(np.zeros(2), np.r_[1.0, 0]))
    ref = np.random.default_rng(3).normal(size=(500, 4))
    z = common.zscore_proj(ref, np.r_[1.0, 0, 0, 0], ref)
    assert abs(z.mean()) < 1e-9 and z.std() == pytest.approx(1.0, rel=1e-6)


def test_torchvision_guard_can_be_skipped(monkeypatch):
    monkeypatch.setenv("PLEASURE_ALLOW_TORCHVISION", "1")
    assert common.disable_mismatched_torchvision() is False
