import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load, patch_labels, videos
from mirra import Backbone, find_neighbours, gram, knn, mirra, ridge, to_masks, window_mask


def anisotropy(f, generator):
    X = f.float().flatten(0, 1)
    i, j = (torch.randint(0, len(X), (20000,), generator=generator).cuda() for _ in range(2))
    return (X[i] * X[j]).sum(1).mean().item()


def attribution(f, labels, h, w, k=10, radius=36, temp=0.1, lam=1e-3):
    X0, Y = f[0].float(), labels[0].T
    G, B = gram(X0, Y)
    nu, V = (m.flip(-1) for m in torch.linalg.eigh(G))
    inverse = 1 / (nu + lam * nu.sum() / len(nu))
    Z0, VB, near, y0 = X0 @ V, V.T @ B, window_mask(h, w, radius), Y.argmax(1)
    weight = (Y / Y.sum(0).clamp_min(1) ** 0.25).sum(1)
    votes_of = ridge(G, X0.T * weight * (len(Y) / weight.sum()))
    shares, evidence, objects, skipped = [], [], [], 0
    for t in range(5, len(f), 5):
        y = labels[t].argmax(0)
        q = y.nonzero().squeeze(1)
        if not len(q):
            continue
        X, y = f[t][q].float(), y[q]
        Z = X @ V
        cos, index = (X @ X0.T).masked_fill(~near[q], -2).topk(k, dim=1)
        vote = torch.exp((cos - 1) / temp) * (cos > -1.5)
        vote = vote / vote.sum(1, keepdim=True)
        phi_knn = (Z * (Z0[index] * vote[..., None]).sum(1)).abs()
        phi_ridge = (Z * VB[:, y].T * inverse).abs()
        seen = phi_ridge.sum(1) > 0
        skipped += (~seen).sum().item()
        shares.append(torch.stack([(phi[:, 0] / phi.sum(1))[seen] for phi in (phi_knn, phi_ridge)], 1))
        ridge_vote, ridge_index = (X @ votes_of).topk(k, dim=1)
        ridge_vote = ridge_vote.clamp_min(0)
        own = [(v * (y0[i] == y[:, None])).sum(1) / v.sum(1).clamp_min(1e-12)
               for v, i in ((vote, index), (ridge_vote, ridge_index))]
        evidence.append(torch.stack(own, 1))
        objects.append(y)
    shares, evidence, objects = torch.cat(shares), torch.cat(evidence), torch.cat(objects)
    mean = X0.T @ weight
    return {"leading_share": shares.mean(0).tolist(), "patches": len(shares), "skipped": skipped,
            "cos_v1_mean": (V[:, 0] @ mean / mean.norm()).abs().item(),
            "own_object_evidence": [evidence[objects == o].mean(0).tolist() for o in objects.unique()]}


def maps(f, labels, h, w, t, obj):
    X0, X, Y = f[0].float(), f[t].float(), labels[0].T
    G, B = gram(X0, Y)
    v1, W = torch.linalg.eigh(G)[1][:, -1], ridge(G, B)
    member = Y[:, obj] > 0
    prototype = torch.nn.functional.normalize(X0[member].mean(0), dim=0)
    cosine = X @ prototype
    out = {"cosine": cosine, "rest": cosine - X @ v1 * (v1 @ prototype),
           "ridge": X @ W[:, obj] / (X0[member] @ W[:, obj]).mean()}
    return {k: v.view(h, w).cpu().numpy() for k, v in out.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
    parser.add_argument("--short", type=int, default=960)
    parser.add_argument("--videos", nargs="+")
    parser.add_argument("--out", default="outputs/analysis.json")
    parser.add_argument("--maps", nargs=3, metavar=("VIDEO", "FRAME", "OBJECT"))
    parser.add_argument("--masks", nargs=2, metavar=("VIDEO", "FRAME"))
    args = parser.parse_args()
    backbone, generator = Backbone(args.backbone, args.short), torch.Generator().manual_seed(0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def features(video):
        frames, truth = load("davis17_val", video)
        f, h, w = backbone(frames)
        return f, [patch_labels(m, int(truth[0].max()) + 1, h, w) for m in truth], h, w

    with torch.no_grad():
        if args.maps:
            video, t, obj = args.maps[0], int(args.maps[1]), int(args.maps[2])
            np.savez_compressed(out, **maps(*features(video), t, obj))
        elif args.masks:
            video, t = args.masks[0], int(args.masks[1])
            f, labels, h, w = features(video)
            frames, neighbours = load("davis17_val", video)[0][t:t + 1], find_neighbours(f, h, w)
            runs = {method.__name__: method(f, labels[0], neighbours)[t:t + 1] for method in (knn, mirra)}
            np.savez_compressed(out, **{name: to_masks(p, frames, h, w)[0] for name, p in runs.items()})
        else:
            alpha, per_video = [], {}
            for i, video in enumerate(args.videos or videos("davis17_val")):
                f, labels, h, w = features(video)
                if i < 8:
                    alpha.append(anisotropy(f, generator))
                per_video[video] = attribution(f, labels, h, w)
                print(video, per_video[video]["leading_share"], flush=True)
            out.write_text(json.dumps({"backbone": args.backbone, "short": args.short, "anisotropy": float(np.mean(alpha)),
                                       "per_video": per_video}, indent=1))
