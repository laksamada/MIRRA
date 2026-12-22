import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BACKBONES = {
    "dinov3_vits16": "DINOv3 ViT-S/16", "dinov3_vitb16": "DINOv3 ViT-B/16", "dinov3_vitl16": "DINOv3 ViT-L/16",
    "dinov2_vits14": "DINOv2 ViT-S/14", "clip_dfn_vitb16": "CLIP ViT-B/16 (DFN)", "sam21_hiera_bplus": "SAM 2.1 Hiera-B+",
    "convnext_s_dinov3": "ConvNeXt-S (DINOv3)", "convnext_b_in22k": "ConvNeXt-B (IN-22k)",
    "convnextv2_t_fcmae": "ConvNeXtV2-T (FCMAE)", "resnet50": "ResNet-50", "efficientnetv2_s_in21k": "EfficientNetV2-S (IN-21k)"}
MAIN = ["dinov3_vitb16", "sam21_hiera_bplus", "convnext_s_dinov3"]
KNN = ["knn_default", "knn_default_ref", "knn_tuned", "knn_tuned_ref"]


def read(folder, backbone):
    return json.loads(Path(f"results/{folder}/{backbone}.json").read_text())


def scores(dataset, backbone):
    return {name: run["summary"]["J&F"] for name, run in read(dataset, backbone)["runs"].items()}


def architectures():
    rows = {}
    for key, label in BACKBONES.items():
        s, a = scores("davis17_val", key), read("analysis", key)
        share = np.mean([v["leading_share"] for v in a["per_video"].values()], axis=0)
        rows[label] = {"alpha": a["anisotropy"], "same": s["knn_tuned_ref"], "best": max(s[k] for k in KNN),
                       "mirra": s["mirra"], "gain": s["mirra"] - s["knn_tuned_ref"], "share": share}
    return rows


def bold(value, condition=True):
    return rf"\textbf{{{value:.2f}}}" if condition else f"{value:.2f}"


def signed(value):
    return f"${value:+.2f}$"


def main_table():
    rows = {"kNN prop., default": "knn_default", "kNN prop., default +ref.": "knn_default_ref",
            "kNN prop., tuned": "knn_tuned", "kNN prop., tuned +ref.": "knn_tuned_ref", "MIRRA w/o ref.": "mirra_noref"}
    vit, sam, cnx = (read("davis17_val", b)["runs"] for b in MAIN)
    u, v = (read("uziel", b)["summary"] for b in MAIN[:2])
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{DINOv3 ViT-B} & SAM 2.1 & ConvNeXt-S \\ \cmidrule(lr){2-4}",
             r"Method & $\mathcal{J}\&\mathcal{F}$ & $\mathcal{J}$ & $\mathcal{F}$ & $\mathcal{J}\&\mathcal{F}$ & $\mathcal{J}\&\mathcal{F}$ \\",
             r"\midrule",
             rf"Uziel et al.~\cite{{uziel2023vit}} & {u['J&F']:.2f} & {u['J']:.2f} & {u['F']:.2f} & {v['J&F']:.2f} & -- \\"]
    for label, k in rows.items():
        cells = [vit[k]["summary"][m] for m in ("J&F", "J", "F")] + [r[k]["summary"]["J&F"] for r in (sam, cnx)]
        lines.append(f"{label} & " + " & ".join(f"{c:.2f}" for c in cells) + r" \\")
    s = vit["mirra"]["summary"]
    last = [bold(s["J&F"]), f"{s['J']:.2f}", f"{s['F']:.2f}", *(bold(r["mirra"]["summary"]["J&F"]) for r in (sam, cnx))]
    return lines + [r"\midrule", "MIRRA (ours) & " + " & ".join(last) + r" \\"]


def dataset_table():
    lines, gains = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
                    r"Backbone & DAVIS-17 & SegTrack-v2 & YT-VOS-19$^\dagger$ \\", r"\midrule"], []
    for key, label in zip(MAIN, ("DINOv3 ViT-B", "SAM 2.1 Hiera-B+", "ConvNeXt-S")):
        cells = []
        for dataset in ("davis17_val", "segtrackv2", "ytvos19"):
            s = scores(dataset, key)
            gains.append(s["mirra"] - s["knn_tuned_ref"])
            cells.append(rf"{s['knn_tuned_ref']:.2f} $\rightarrow$ {bold(s['mirra'], gains[-1] > 0)}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    wins = sum(g > 0 for g in gains)
    return lines + [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{Mean $\Delta$ = {signed(np.mean(gains))}, wins {wins}/9}} \\"]


def architecture_table():
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Backbone & $\alpha$ & kNN (same prop.) & best kNN & MIRRA & $\Delta$ \\", r"\midrule"]
    for label, r in architectures().items():
        lines.append(f"{label} & {r['alpha']:.2f} & {r['same']:.2f} & {r['best']:.2f} & "
                     rf"{bold(r['mirra'], r['mirra'] > r['best'])} & {signed(r['gain'])} \\")
    return lines


def ablation_table():
    rows = {r"w/o propagation ($\pi\equiv 1$)": "no_propagation", "w/o memory update": "no_update",
            "w/o class balance": "no_balance", "w/o calibration": "no_calibration",
            "w/o refinement": "mirra_noref", "w/o ridge (kNN only)": "knn_tuned_ref"}
    vit, cnx = scores("davis17_val", MAIN[0]), scores("davis17_val", MAIN[2])
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Configuration & ViT-B & $\Delta$ & ConvNeXt-S & $\Delta$ \\", r"\midrule",
             rf"MIRRA (full) & {bold(vit['mirra'])} &  & {bold(cnx['mirra'])} &  \\", r"\midrule"]
    for label, k in rows.items():
        lines.append(f"{label} & " + " & ".join(f"{s[k]:.2f} & {signed(s[k] - s['mirra'])}" for s in (vit, cnx)) + r" \\")
    return lines


def sensitivity_table():
    s = scores("davis17_val", MAIN[0])
    rows = {r"Ridge strength $\lambda$": [("$10^{-4}$", "lambda_1e-4"), ("$10^{-3}$", "mirra"), ("$10^{-2}$", "lambda_1e-2"), ("$10^{-1}$", "lambda_1e-1")],
            r"Appearance weight $\gamma$": [("1", "gamma_1"), ("2", "mirra"), ("3", "gamma_3")],
            "Update interval (frames)": [("5", "mirra"), ("10", "update_10"), ("20", "update_20")]}
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule"]
    for label, runs in rows.items():
        pad = " & " * (4 - len(runs))
        lines += [r"\midrule"] if len(lines) > 2 else []
        lines += [f"{label} & " + " & ".join(value for value, _ in runs) + pad + r" \\",
                  r"$\mathcal{J}\&\mathcal{F}$ & " + " & ".join(bold(s[k], k == "mirra") for _, k in runs) + pad + r" \\"]
    return lines


if __name__ == "__main__":
    out = Path("outputs/tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("main", main_table), ("cross_dataset", dataset_table),
                        ("cross_arch", architecture_table), ("ablation", ablation_table), ("sensitivity", sensitivity_table)):
        (out / f"{name}.tex").write_text("\n".join([*table(), r"\bottomrule", r"\end{tabular}"]) + "\n", newline="\n")

    rows = architectures().values()
    alpha, gain, share = ([r[k] for r in rows] for k in ("alpha", "gain", "share"))
    knn_share = [s[0] for s in share]
    for label, a, b in (("gain, alpha", gain, alpha), ("kNN share, alpha", knn_share, alpha), ("kNN share, gain", knn_share, gain)):
        print("Spearman {}: rho {:.2f}, p {:.3f}".format(label, *spearmanr(a, b)))
    for i, name in enumerate(("kNN", "ridge")):
        print(f"leading share {name}: {min(s[i] for s in share):.2f} to {max(s[i] for s in share):.2f}")
    per_video = read("analysis", MAIN[0])["per_video"].values()
    patches, skipped = (sum(v[k] for v in per_video) for k in ("patches", "skipped"))
    print(f"object patches: {skipped} of {patches + skipped} without a frame-0 label")
    evidence = np.array([e for v in per_video for e in v["own_object_evidence"]])
    print(f"own-object evidence over {len(evidence)} objects: kNN {evidence[:, 0].mean():.2f}, ridge {evidence[:, 1].mean():.2f}")
    s = scores("davis17_val", MAIN[0])
    print("sensitivity:", ", ".join(f"{k} {s[k] - s['mirra']:+.2f}" for k in s if k.startswith(("lambda", "gamma", "update"))))
    print("SAM 2.1, kNN default +ref.:", *(f"{d} {scores(d, MAIN[1])['knn_default_ref']:.2f}" for d in ("segtrackv2", "ytvos19")))
