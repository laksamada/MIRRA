import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from davis2017.metrics import db_eval_boundary, db_eval_iou
from PIL import Image

ROOT = Path(os.environ.get("MIRRA_DATA", "data"))
SPLITS = {"davis17_train": ("davis/DAVIS", "train"), "davis17_val": ("davis/DAVIS", "val"),
          "segtrackv2": ("segtrackv2/davis_fmt", "all"), "ytvos19": ("ytvos19_test100", "all")}


def videos(dataset):
    folder, split = SPLITS[dataset]
    return (ROOT / folder / f"ImageSets/2017/{split}.txt").read_text().split()


def load(dataset, video):
    folder = ROOT / SPLITS[dataset][0]
    frames = sorted((folder / "JPEGImages/480p" / video).glob("*.jpg"))
    images = np.stack([np.array(Image.open(p).convert("RGB")) for p in frames])
    labels = np.stack([np.array(Image.open(folder / "Annotations/480p" / video / f"{p.stem}.png")) for p in frames])
    return images, np.where(labels == 255, 0, labels)


def patch_labels(label, K, h, w):
    H, W = label.shape
    rows = ((np.arange(h) + 0.5) * H / h).astype(int)
    cols = ((np.arange(w) + 0.5) * W / w).astype(int)
    grid = torch.from_numpy(label[rows][:, cols].astype(np.int64)).cuda()
    return F.one_hot(grid.where(grid < K, 0).flatten(), K).T.float()


def evaluate(prediction, truth):
    scores = {"J": [], "F": []}
    for c in range(1, truth[0].max() + 1):
        a, b = (truth == c)[1:-1], (prediction == c)[1:-1]
        scores["J"].append(float(np.mean(db_eval_iou(a, b))))
        scores["F"].append(float(np.mean(db_eval_boundary(a, b))))
    return scores


def summary(per_video):
    J, F = (100 * np.mean([x for v in per_video.values() for x in v[key]]) for key in "JF")
    return {"J&F": (J + F) / 2, "J": J, "F": F}
