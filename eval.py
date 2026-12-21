import argparse
import matplotlib.pyplot as plt
import numpy as np

from features import load_dataset
from mlp import MLPClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--ckpt", default="checkpoint.npz")
    args = parser.parse_args()

    ckpt = np.load(args.ckpt)
    ds = load_dataset(args.data)
    classes = list(ckpt["classes"])
    num_classes = len(classes)

    model = MLPClassifier(ds["X_test"].shape[1], int(ckpt["hidden"]), num_classes)
    model.W1, model.b1 = ckpt["W1"], ckpt["b1"]
    model.W2, model.b2 = ckpt["W2"], ckpt["b2"]

    probs = model.predict_proba(ds["X_test"])
    preds = np.argmax(probs, axis=1)
    y_test = ds["y_test"]
    test_acc = float((preds == y_test).mean())
    print(f"Test Accuracy: {test_acc:.3f} ({(preds == y_test).sum()}/{len(y_test)})")

    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for true_i, pred_i in zip(y_test, preds):
        cm[true_i, pred_i] += 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(ckpt["train_losses"], label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)

    ax2 = axes[0].twinx()
    ax2.plot(ckpt["val_accs"], color="orange", label="Val Acc")
    ax2.set_ylabel("Val Accuracy")

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks(range(num_classes), classes, rotation=20)
    axes[1].set_yticks(range(num_classes), classes)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].set_title("Confusion Matrix")
    for r in range(num_classes):
        for c in range(num_classes):
            axes[1].text(c, r, str(cm[r, c]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    plt.savefig("report_metrics.png", dpi=150)
    print("Saved report_metrics.png")

    # Print up to 5 misclassified images for error analysis
    wrong = np.where(preds != y_test)[0]
    print(f"Misclassified samples ({len(wrong)} total):")
    for i in wrong[:5]:
        print(
            f"  {ds['test_paths'][i]} | true={classes[y_test[i]]} "
            f"| pred={classes[preds[i]]} (conf={probs[i, preds[i]]:.2f})"
        )


if __name__ == "__main__":
    main()