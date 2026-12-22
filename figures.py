import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage

from data import load, videos
from tables import MAIN, architectures, read

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH, RED, BLUE, GREY = 3.45, "#C0392B", "#2B5FA8", "#7F8C8D"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})


def save(fig, name):
    out = Path("outputs/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", dpi=400)
    plt.close(fig)


def metrics(n=160, tolerance=4):
    y, x = np.mgrid[:n, :n]
    truth = ((x - 80) / 55) ** 2 + ((y - 80) / 62) ** 2 <= 1
    mask = (((x - 81) / 55) ** 2 + ((y - 79) / 61) ** 2 <= 1) & ~((x > 105) & (y > 95))
    mask |= (x - 30) ** 2 + (y - 40) ** 2 <= 16 ** 2
    edge_t, edge_m = (m & ~ndimage.binary_erosion(m) for m in (truth, mask))
    near_t, near_m = (ndimage.distance_transform_edt(~e) <= tolerance for e in (edge_t, edge_m))
    J = (truth & mask).sum() / (truth | mask).sum()
    P, R = (edge_m & near_t).sum() / edge_m.sum(), (edge_t & near_m).sum() / edge_t.sum()
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH * 0.66, 1.17))
    fig.subplots_adjust(left=0, right=1, top=0.87, bottom=0, wspace=0.04)
    image = np.ones((n, n, 3))
    image[truth & ~mask], image[mask & ~truth], image[truth & mask] = (0.72, 0.8, 0.95), (0.98, 0.76, 0.7), 0.65
    ax[0].imshow(image)
    ax[0].contour(truth, [0.5], colors=[BLUE], linewidths=0.7)
    ax[0].contour(mask, [0.5], colors=[RED], linewidths=0.7)
    ax[0].set_title(rf"$\mathcal{{J}}={J:.2f}$", pad=2, fontsize=6.5)
    image = np.ones((n, n, 3))
    image[near_t] = 0.86, 0.91, 0.98
    image[ndimage.binary_dilation(edge_t)] = 0.17, 0.37, 0.66
    image[ndimage.binary_dilation(edge_m & near_t)] = 0.1, 0.6, 0.25
    image[ndimage.binary_dilation(edge_m & ~near_t)] = 0.85, 0.1, 0.1
    ax[1].imshow(image)
    ax[1].set_title(rf"$P_{{\mathrm{{b}}}}={P:.2f}$, $R_{{\mathrm{{b}}}}={R:.2f}$, $\mathcal{{F}}={2 * P * R / (P + R):.2f}$", pad=2, fontsize=6)
    for a in ax:
        a.axis("off")
    save(fig, "metrics")


def geometry():
    tags = {"v3-S": (4, -1), "v3-B": (4, 0), "v3-L": (4, 0), "v2-S": (4, 1), "CLIP": (-22, -13), "SAM2": (8, -17),
            "CNX-S": (-23, -1.5), "CNX-B": (-11, 3.5), "CNXv2-T": (-12, -7), "R50": (3, -9), "EffV2-S": (3, -1.5)}
    rows = list(zip(tags, tags.values(), architectures().values()))
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 1.35))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.25, wspace=0.32)
    for tag, offset, r in rows:
        cnn = tag.startswith(("CNX", "R50", "Eff"))
        left.plot(r["alpha"], r["gain"], "s" if cnn else "o", ms=2.8, color=RED if cnn else BLUE)
        line = dict(arrowstyle="-", lw=0.4, color="0.5", shrinkA=0, shrinkB=1.5) if tag in ("SAM2", "CLIP") else None
        left.annotate(tag, (r["alpha"], r["gain"]), offset, textcoords="offset points", fontsize=5, color="0.2", arrowprops=line)
    left.plot([], [], "o", ms=2.8, color=BLUE, label="Transformer")
    left.plot([], [], "s", ms=2.8, color=RED, label="CNN")
    left.axhline(0, lw=0.4, color="0.6")
    left.set(xlim=(0, 1), ylim=(-8, 19.5))
    left.set_xlabel(r"Anisotropy $\alpha$", labelpad=1)
    left.set_ylabel(r"$\Delta$ $\mathcal{J}$&$\mathcal{F}$", labelpad=1)
    left.legend(fontsize=5, frameon=False, handlelength=0.8, loc="upper left")
    rows.sort(key=lambda row: row[2]["alpha"])
    for i, (_, _, r) in enumerate(rows):
        right.plot(r["share"][::-1], [i, i], lw=0.5, color="0.75", zorder=1)
        right.plot(r["share"][0], i, "o", ms=2.6, color=GREY, label="kNN (cosine)" if i == 0 else None)
        right.plot(r["share"][1], i, "D", ms=2.4, color=BLUE, label="MIRRA (ridge)" if i == 0 else None)
    right.set_yticks(range(len(rows)), [row[0] for row in rows], fontsize=4.6)
    right.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    right.tick_params(axis="y", length=0, pad=1)
    right.set(xlim=(0, 1), ylim=(-0.7, len(rows) - 0.3))
    right.set_xlabel(r"Leading-direction share $|\phi_1|\,/\,\Sigma_j|\phi_j|$", labelpad=1)
    right.legend(fontsize=4.8, frameon=False, handlelength=0.8, loc="lower right")
    for a in (left, right):
        a.spines[["top", "right"]].set_visible(False)
    save(fig, "geometry")


def xai(video="india", t=76, obj=3):
    frames, truth = load("davis17_val", video)
    frame, member, background = frames[t], truth[t] == obj, truth[t] == 0
    H, W = member.shape
    ys, xs = np.nonzero(member)
    height = min(max(max(np.ptp(ys), np.ptp(xs) / 1.6) * 1.7, 120), H)
    width = min(height * 1.6, W)
    height = width / 1.6
    top = int(np.clip((ys.min() + ys.max() - height) / 2, 0, H - height))
    side = int(np.clip((xs.min() + xs.max() - width) / 2, 0, W - width))
    crop = slice(top, int(top + height)), slice(side, int(side + width))
    outline = member & ~ndimage.binary_erosion(member, iterations=5)
    total = 2 * WIDTH * 0.23 * height / width + 0.28
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH, total))
    fig.subplots_adjust(left=0.075, right=0.997, top=1 - 0.15 / total, bottom=0.005, wspace=0.03, hspace=0.05)
    for row, name, label in zip(ax, ("dinov3_vitb16", "convnext_s_dinov3"), ("ViT-B", "ConvNeXt-S")):
        maps = np.load(f"results/analysis/maps_{name}.npz")
        panels = [("Frame", None, None)]
        for title, key, digits in (("prototype cosine", "cosine", 2), (r"cosine $-\ \phi_1$", "rest", 3), ("MIRRA: ridge", "ridge", 2)):
            m = np.array(Image.fromarray(maps[key].astype(np.float32)).resize((W, H), Image.BILINEAR))
            text = f"obj {m[member].mean():.{digits}f} / bg {m[background].mean():.{digits}f}".replace("-", "\u2212")
            shown = (m - m.min()) / (np.ptp(m) + 1e-12) if key == "rest" else m.clip(0, 1)
            panels.append((title, plt.get_cmap("magma")(shown)[..., :3], text))
        for a, (title, image, text) in zip(row, panels):
            image = frame / 255 if image is None else image
            image[outline] = 0, 1, 0
            a.imshow(image[crop])
            a.set(xticks=[], yticks=[])
            a.spines[:].set_linewidth(0.4)
            if a in ax[0]:
                a.set_title(title, fontsize=5.6, pad=2)
            if text:
                a.text(0.03, 0.05, text, transform=a.transAxes, fontsize=4.8, color="w", bbox=dict(fc="k", alpha=0.45, lw=0, pad=0.8))
        row[0].set_ylabel(label, fontsize=6, labelpad=2)
    save(fig, "xai")


def objects():
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 1.4))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.97, bottom=0.235, wspace=0.3)
    area = [100 * (first == c).mean() for first in (load("davis17_val", v)[1][0] for v in videos("davis17_val"))
            for c in range(1, first.max() + 1)]
    for key, label, color, marker in ((MAIN[0], "ViT-B", BLUE, "o"), (MAIN[2], "ConvNeXt-S", RED, "s")):
        runs = read("davis17_val", key)["runs"]
        before, after = (np.array([50 * (j + f) for v in videos("davis17_val") for j, f in zip(*runs[name]["per_video"][v].values())])
                         for name in ("knn_tuned_ref", "mirra"))
        style = dict(color=color, ms=2.2, alpha=0.8, mew=0)
        left.plot(before, after, marker, label=label, **style)
        right.plot(area, after - before, marker, **style)
        gain, small = after - before, np.array(area) < 1
        print(f"{label}: {(gain > 0.5).sum()} objects better, {(gain < -0.5).sum()} worse by more than 0.5, "
              f"gain {gain[small].mean():.1f} on {small.sum()} small objects, {gain[~small].mean():.1f} on the others, "
              f"{gain[before < 60].mean():.1f} on {(before < 60).sum()} with kNN below 60, {gain[before >= 60].mean():.1f} above")
    left.plot([0, 100], [0, 100], lw=0.5, color="0.6", zorder=0)
    left.set(xlim=(0, 100), ylim=(0, 100))
    left.set_xlabel(r"kNN propagation $\mathcal{J}$&$\mathcal{F}$", labelpad=1)
    left.set_ylabel(r"MIRRA $\mathcal{J}$&$\mathcal{F}$", labelpad=1)
    left.legend(fontsize=5.5, frameon=False, handlelength=0.8, loc="lower right")
    right.axhline(0, lw=0.5, color="0.6", zorder=0)
    right.set_xscale("log")
    right.set_xlabel("Object area in frame 0 (%)", labelpad=1)
    right.set_ylabel(r"$\Delta$ $\mathcal{J}$&$\mathcal{F}$", labelpad=1)
    for a in (left, right):
        a.spines[["top", "right"]].set_visible(False)
    save(fig, "objects")


def qualitative():
    colors = np.array([[228, 69, 58], [51, 175, 85], [60, 123, 235]])
    rows = (("dinov3_vitb16", "india", 79, "ViT-B"), ("convnext_s_dinov3", "dogs-jump", 16, "ConvNeXt-S"),
            ("sam21_hiera_bplus", "dogs-jump", 48, "SAM 2.1"))
    fig, ax = plt.subplots(3, 3, figsize=(WIDTH, 1.98))
    fig.subplots_adjust(left=0.04, right=0.998, top=0.935, bottom=0.004, wspace=0.02, hspace=0.03)
    for row, (backbone, video, t, label) in zip(ax, rows):
        frames, truth = load("davis17_val", video)
        masks = np.load(f"results/analysis/masks_{backbone}.npz")
        for a, title, mask in zip(row, ("Ground truth", "kNN propagation", "MIRRA"), (truth[t], masks["knn"], masks["mirra"])):
            image = frames[t].astype(float)
            image[mask > 0] = 0.4 * image[mask > 0] + 0.6 * colors[mask[mask > 0] - 1]
            a.imshow(image.astype(np.uint8))
            a.set(xticks=[], yticks=[])
            a.spines[:].set_linewidth(0.4)
            if a in ax[0]:
                a.set_title(title, fontsize=6.5, pad=2)
        row[0].set_ylabel(label, fontsize=6, labelpad=2)
        print(label, video, t, *(f"object {c}: {(a & b).sum() / max((a | b).sum(), 1):.2f}"
              for name in ("knn", "mirra") for c in range(1, truth[0].max() + 1) for a, b in [(truth[t] == c, masks[name] == c)]))
    save(fig, "qualitative")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("metrics", "geometry", "xai", "objects", "qualitative"):
        globals()[name]()
