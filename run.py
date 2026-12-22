import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from data import evaluate, load, patch_labels, summary, videos
from mirra import Backbone, find_neighbours, knn, mirra, to_masks

parser = argparse.ArgumentParser()
parser.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
parser.add_argument("--short", type=int, default=960)
parser.add_argument("--dataset", default="davis17_val")
parser.add_argument("--groups", nargs="+", default=["knn", "mirra"])
parser.add_argument("--videos", nargs="+")
parser.add_argument("--out", default="outputs/run.json")
args = parser.parse_args()

groups = json.loads(Path("configs.json").read_text())
runs = {name: (group, config) for group in args.groups for name, config in groups[group].items()}
backbone = Backbone(args.backbone, args.short)
names = args.videos or videos(args.dataset)
scores = {name: {} for name in runs}

with ThreadPoolExecutor(8) as pool, torch.no_grad():
    upcoming = [pool.submit(load, args.dataset, v) for v in names[:2]]
    for i, video in enumerate(names):
        frames, truth = upcoming.pop(0).result()
        if i + 2 < len(names):
            upcoming.append(pool.submit(load, args.dataset, names[i + 2]))
        f, h, w = backbone(frames)
        p0 = patch_labels(truth[0], int(truth[0].max()) + 1, h, w)
        graphs, posteriors, jobs = {}, {}, {}
        for name, (group, config) in runs.items():
            graph = config.get("neighbours", {})
            if str(graph) not in graphs:
                graphs[str(graph)] = find_neighbours(f, h, w, **graph)
            key = str((group == "knn", graph, config.get("mirra")))
            if key not in posteriors:
                method = knn if group == "knn" else mirra
                posteriors[key] = method(f, p0, graphs[str(graph)], graph.get("n_last", 15), **config.get("mirra", {}))
            masks = to_masks(posteriors[key], frames, h, w, config.get("refined", True))
            jobs[name] = pool.submit(evaluate, masks, truth)
        for name, job in jobs.items():
            scores[name][video] = job.result()
        print(f"[{i + 1}/{len(names)}] {video}", *(f"{n}={summary({0: scores[n][video]})['J&F']:.1f}" for n in runs), flush=True)

result = {"backbone": args.backbone, "short": args.short, "dataset": args.dataset,
          "runs": {name: {"summary": summary(s), "per_video": s} for name, s in scores.items()}}
for name, run in result["runs"].items():
    print(f"{name:16s}", *(f"{k} {v:.2f}" for k, v in run["summary"].items()))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(result, indent=1))
