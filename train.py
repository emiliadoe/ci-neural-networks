import argparse
import numpy as np

from features import load_dataset
from mlp import MLPClassifier


def accuracy(model: MLPClassifier, X: np.ndarray, y: np.ndarray) -> float:
    return float((model.predict(X) == y).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--out", default="checkpoint.npz")
    args = parser.parse_args()

    ds = load_dataset(args.data)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]

    model = MLPClassifier(X_tr.shape[1], args.hidden, len(ds["classes"]))
    rng = np.random.default_rng(42)

    train_losses, val_accs = [], []
    best_val_acc = -1.0
    best_weights = None

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(len(X_tr))
        epoch_losses = []
        for start in range(0, len(X_tr), args.batch_size):
            idx = perm[start : start + args.batch_size]
            epoch_losses.append(model.train_step(X_tr[idx], y_tr[idx], lr=args.lr, l2=args.l2))

        loss = float(np.mean(epoch_losses))
        va_acc = accuracy(model, X_va, y_va)
        train_losses.append(loss)
        val_accs.append(va_acc)

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_weights = (model.W1.copy(), model.b1.copy(), model.W2.copy(), model.b2.copy())

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={loss:.4f} | val_acc={va_acc:.3f}")

    W1, b1, W2, b2 = best_weights
    np.savez(
        args.out,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        mean=ds["mean"],
        std=ds["std"],
        classes=np.array(ds["classes"]),
        train_losses=np.array(train_losses),
        val_accs=np.array(val_accs),
        hidden=args.hidden,
        lr=args.lr,
    )
    print(f"Saved best model (val_acc={best_val_acc:.3f}) to {args.out}")


if __name__ == "__main__":
    main()