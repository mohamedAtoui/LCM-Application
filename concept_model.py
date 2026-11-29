"""A causal next-vector prototype inspired by large concept models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class NextConcept(nn.Module):
    def __init__(self, dimension, width=32, heads=4):
        super().__init__()
        self.input = nn.Linear(dimension, width)
        self.positions = nn.Parameter(torch.randn(128, width) * 0.01)
        layer = nn.TransformerEncoderLayer(
            width, heads, 64, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.output = nn.Linear(width, dimension)

    def forward(self, vectors):
        length = vectors.shape[1]
        if length < 1 or length > len(self.positions):
            raise ValueError("Sequence length must be between 1 and 128")
        hidden = self.input(vectors) + self.positions[:length]
        mask = torch.ones(length, length, dtype=torch.bool, device=vectors.device).triu(1)
        return self.output(self.encoder(hidden, mask=mask))


def validate_vectors(values):
    values = np.asarray(values, dtype=np.float32)
    if (
        values.ndim != 2
        or values.shape[0] < 32
        or values.shape[1] < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected at least 32 finite vectors in a (rows, dimensions) array")
    return values


def run(values, steps=200, seed=42):
    values = validate_vectors(values)
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    window = 8
    split = int(len(values) * 0.8)
    mean = values[:split].mean(0)
    scale = values[:split].std(0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    normalized = (values - mean) / scale
    x = torch.tensor(np.stack([normalized[t - window : t] for t in range(window, len(values))]))
    y = torch.tensor(normalized[window:])
    training_rows = split - window
    model = NextConcept(values.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    history = []
    for step in range(1, steps + 1):
        model.train()
        selected = torch.randint(training_rows, (16,))
        predicted = model(x[selected])[:, -1]
        loss = nn.functional.mse_loss(predicted, y[selected])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            history.append({"step": step, "training_batch_mse": loss.item()})
    model.eval()
    with torch.no_grad():
        predicted = model(x[training_rows:])[:, -1].numpy() * scale + mean
    actual = values[split:]
    report = {
        "config": {
            "steps": steps,
            "seed": seed,
            "window": window,
            "width": 32,
            "heads": 4,
            "layers": 1,
            "batch_size": 16,
            "lr": 0.002,
        },
        "training_rows": split,
        "test_rows": len(actual),
        "dimensions": values.shape[1],
        "model_rmse_vector_units": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "previous_vector_rmse_vector_units": float(
            np.sqrt(np.mean((values[split - 1 : -1] - actual) ** 2))
        ),
        "history": history,
        "torch_version": torch.__version__,
    }
    return model, report, mean, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings", type=Path, help="Optional .npy array, rows in sequence order; no pickles"
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/smoke"))
    args = parser.parse_args()
    if args.embeddings:
        vectors = np.load(args.embeddings, allow_pickle=False)
        source = {
            "kind": "user-supplied embeddings",
            "sha256": hashlib.sha256(args.embeddings.read_bytes()).hexdigest(),
        }
    else:
        phase = np.linspace(0, 8 * np.pi, 256)
        vectors = np.stack([np.sin(phase), np.cos(phase)], axis=1)
        source = {"kind": "synthetic unit-circle vectors; no linguistic meaning", "rows": 256}
    model, report, mean, scale = run(vectors, args.steps, args.seed)
    report["source"] = source
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dimension": report["dimensions"],
            "mean": torch.tensor(mean),
            "scale": torch.tensor(scale),
            "config": report["config"],
        },
        args.output / "checkpoint.pt",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
