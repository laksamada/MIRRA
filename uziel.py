import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from data import ROOT, SPLITS, evaluate, load, summary, videos
from mirra import Backbone

parser = argparse.ArgumentParser()
parser.add_argument("--code", type=Path, required=True)
parser.add_argument("--backbone", default="vit_base_patch16_dinov3.lvd1689m")
parser.add_argument("--short", type=int, default=960)
parser.add_argument("--videos", nargs="+")
parser.add_argument("--out", default="outputs/uziel.json")
args = parser.parse_args()

sys.path.insert(0, str(args.code.resolve()))
import helper
import main_seg
import models_new

backbone = Backbone(args.backbone, args.short, normalise=False)
C = backbone.model.num_features if backbone.is_vit else backbone.model.feature_info.channels()[-1]
work = tempfile.mkdtemp()
settings = argparse.Namespace(
    loc=10.0, time=0.33, reverse=0, high_res=0, large_model=0, n_features=C, add_dim=64, max_iters=100, rll_tol=1e-5,
    num_models=10, std=1.0, n_h=19, n_w=39, vis=False, xy_scale=2.5, time_to_send=0.33, dotxy_value=None, up_scale=1,
    train_mode="val", path=str(ROOT / SPLITS["davis17_val"][0]), path_feat="", mean=False, save_path=work + os.sep,
    save_folder="masks", color_palette=np.load(args.code / "palette.npy"))
current = {}
kmeans = models_new.k_means_pp_init


def features(*_):
    f, h, w = backbone(current["frames"])
    return np.ascontiguousarray(f.float().transpose(1, 2).cpu().numpy())


main_seg.gt_model_list = None
main_seg.load_features_scene = features
models_new.k_means_pp_init = lambda X, K, num_feat=None, num_models=10: kmeans(X, K, num_feat=C, num_models=num_models)

scores = {}
for video in args.videos or videos("davis17_val"):
    current["frames"], truth = load("davis17_val", video)
    helper.set_seed(123)
    settings.scene_name, settings.dotxy_value = video, None
    main_seg.segment_video(settings)
    masks = np.stack([np.array(Image.open(Path(work, "masks", video, f"{t:05d}.png"))) for t in range(len(truth))])
    scores[video] = evaluate(masks, truth)
    print(video, summary({video: scores[video]}), flush=True)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps({"backbone": args.backbone, "short": args.short, "dataset": "davis17_val",
                                      "summary": summary(scores), "per_video": scores}, indent=1))
