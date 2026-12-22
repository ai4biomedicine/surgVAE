"""Run surgVAE on a CSV of preoperative features. Defaults to the bundled example."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from checkpoints import FIGSHARE_IDS, load_model, published_checkpoint
from schema import FEATURES, OUTCOMES


EXAMPLE = Path(__file__).parent / "examples" / "inputs.csv"


def read_table(path, columns):
    """Select columns in model order from a CSV or tab-separated export."""
    with Path(path).open(encoding="utf-8-sig") as f:
        sep = "\t" if "\t" in f.readline() else ","
    table = pd.read_csv(path, sep=sep, dtype={"row_id": str, "Unnamed: 0": str})
    if table.columns[0] in ("row_id", "Unnamed: 0"):
        table = table.set_index(table.columns[0]).rename_axis("row_id")
        if not table.index.is_unique or table.index.hasnans:
            raise ValueError("Each row needs a unique ID.")
    if set(table.columns) != set(columns):
        missing = sorted(set(columns) - set(table.columns))
        extra = sorted(set(table.columns) - set(columns))
        raise ValueError(
            f"Expected {len(columns)} columns. Missing {missing[:3]}, extra {extra[:3]}."
        )
    return table[list(columns)].astype("float32")


def read_inputs(path):
    data = read_table(path, FEATURES)
    values = data.to_numpy()
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Supply finite features greater than -1 for log(1 + x).")
    # The named columns already exclude the extra column removed in test.py.
    return torch.from_numpy(np.log(values + 1)), data.index


def read_labels(path, index):
    labels = read_table(path, OUTCOMES)
    if not labels.index.identical(index):
        raise ValueError("Input and label row counts and optional row IDs must match in order.")
    if not labels.isin([0, 1]).all().all():
        raise ValueError("Outcome labels must be binary (0 or 1).")
    return labels.to_numpy()


@torch.inference_mode()
def predict(net, inputs, batch_size=16, device="cpu"):
    """The six heads use encoder statistics directly, so skip sampling and decoding."""
    net.eval().to(device)
    predictions = []
    for batch in inputs.split(batch_size):
        stats = net.encoder(net.feature_encoder(batch.to(device)))
        logits = torch.stack([head(stats) for head in net.classifiers], dim=1)
        # Exclude the dummy third class before softmax, as in test.py.
        predictions.append(logits[..., :2].softmax(dim=-1)[..., 1].cpu())
    return torch.cat(predictions).numpy()


def predict_csv(path=EXAMPLE, *, fold=0, checkpoint=None, batch_size=16, device="cpu"):
    """Return six scores per input row as a pandas DataFrame."""
    inputs, index = read_inputs(path)
    net = load_model(checkpoint or published_checkpoint(fold))
    scores = predict(net, inputs, batch_size, device)
    return pd.DataFrame(scores, index=index, columns=OUTCOMES)


def print_metrics(labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score

    print(f"{'Outcome':<20} {'AUROC':>8} {'AUPRC (AP)':>12}")
    for name, y, p in zip(OUTCOMES, labels.T, scores.T):
        if np.unique(y).size < 2:
            print(f"{name:<20} {'N/A':>8} {'N/A':>12}  (one class)")
        else:
            print(f"{name:<20} {roc_auc_score(y, p):8.4f} {average_precision_score(y, p):12.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fold",
        type=int,
        choices=range(len(FIGSHARE_IDS)),
        default=0,
        help="Figshare model to use (default 0).",
    )
    source.add_argument("--checkpoint", type=Path, help="Local surgVAE model pickle.")
    parser.add_argument(
        "--input", type=Path, default=EXAMPLE, help="Defaults to examples/inputs.csv."
    )
    parser.add_argument("--labels", type=Path, help="Optional binary outcomes for evaluation.")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if any(
        args.output.resolve() == p.resolve()
        for p in (args.input, args.labels, args.checkpoint)
        if p
    ):
        parser.error("Choose a separate output file.")
    scores = predict_csv(
        args.input,
        fold=args.fold,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        device=args.device,
    )
    if args.labels:
        labels = read_labels(args.labels, scores.index)
        print_metrics(labels, scores.to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=scores.index.name is not None)
    print(scores.head(3).to_string(index=False))
    print(f"Saved {len(scores)} rows to {args.output}")


if __name__ == "__main__":
    main()
