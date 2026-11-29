import numpy as np
import pytest
import torch

from concept_model import NextConcept, run, validate_vectors


def test_future_vectors_cannot_change_earlier_outputs():
    torch.manual_seed(42)
    model = NextConcept(3).eval()
    first = torch.randn(2, 8, 3)
    second = first.clone()
    second[:, 4:] += 100
    torch.testing.assert_close(model(first)[:, :4], model(second)[:, :4])


def test_real_gradient_update_and_checkpoint(tmp_path):
    values = np.stack([np.sin(np.arange(64) / 5), np.cos(np.arange(64) / 5)], axis=1)
    model, report, mean, scale = run(values, steps=2)
    path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), path)
    loaded = NextConcept(2)
    loaded.load_state_dict(torch.load(path, weights_only=True))
    assert report["test_rows"] == 13
    assert np.isfinite(report["model_rmse_vector_units"])


def test_bad_vectors_rejected():
    for values in [np.zeros((2, 3)), np.ones(40), np.full((40, 2), np.nan)]:
        with pytest.raises(ValueError):
            validate_vectors(values)
