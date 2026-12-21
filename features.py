from pathlib import Path
import numpy as np
from PIL import Image


def extract_features(img_path: Path, size: int = 128) -> np.ndarray:
    img = Image.open(img_path).convert("RGB").resize((size, size))

    # Color histogram in HSV (8 + 8 + 8 = 24 features)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=8, range=(0.0, 1.0))
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=8, range=(0.0, 1.0))
    v_hist, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0.0, 1.0))
    color_feats = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    color_feats /= color_feats.sum() + 1e-8

    # Brightness & saturation stats (4 features)
    stats = np.array(
        [
            hsv[:, :, 1].mean(),
            hsv[:, :, 1].std(),
            hsv[:, :, 2].mean(),
            hsv[:, :, 2].std(),
        ],
        dtype=np.float32,
    )

    # Simple edge/gradient magnitude histogram (8 bins + strong-edge ratio = 9 features)
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    mag = np.sqrt(gx**2 + gy**2)
    edge_hist, _ = np.histogram(mag, bins=8, range=(0.0, 1.0))
    edge_hist = edge_hist.astype(np.float32)
    edge_hist /= edge_hist.sum() + 1e-8
    strong_edge = np.array([(mag > 0.25).mean()], dtype=np.float32)

    return np.concatenate([color_feats, stats, edge_hist, strong_edge])


def load_dataset(data_dir: str = "data", seed: int = 42):
    root = Path(data_dir)
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if len(classes) < 2:
        raise ValueError(f"Expected class folders inside {data_dir}, found: {classes}")

    rng = np.random.default_rng(seed)
    X_parts, y_parts, paths_all = [], [], []
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for label_idx, cls_name in enumerate(classes):
        files = [p for p in sorted((root / cls_name).iterdir()) if p.suffix.lower() in exts]
        feats, valid_paths = [], []
        for f in files:
            try:
                feats.append(extract_features(f))
                valid_paths.append(str(f))
            except Exception:
                continue

        idx = rng.permutation(len(feats))
        feats = np.asarray(feats, dtype=np.float32)[idx]
        valid_paths = [valid_paths[i] for i in idx]

        n = len(feats)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)

        X_parts.append((feats[:n_train], feats[n_train : n_train + n_val], feats[n_train + n_val :]))
        y_parts.append(
            (
                np.full(n_train, label_idx, dtype=np.int64),
                np.full(n_val, label_idx, dtype=np.int64),
                np.full(n - n_train - n_val, label_idx, dtype=np.int64),
            )
        )
        paths_all.append(valid_paths[n_train + n_val :])

    X_train = np.vstack([p[0] for p in X_parts])
    X_val = np.vstack([p[1] for p in X_parts])
    X_test = np.vstack([p[2] for p in X_parts])

    y_train = np.concatenate([p[0] for p in y_parts])
    y_val = np.concatenate([p[1] for p in y_parts])
    y_test = np.concatenate([p[2] for p in y_parts])
    test_paths = [p for sub in paths_all for p in sub]

    # Standardize using training split only (prevents data leakage)
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-8

    return {
        "classes": classes,
        "X_train": (X_train - mean) / std,
        "y_train": y_train,
        "X_val": (X_val - mean) / std,
        "y_val": y_val,
        "X_test": (X_test - mean) / std,
        "y_test": y_test,
        "test_paths": test_paths,
        "mean": mean,
        "std": std,
    }