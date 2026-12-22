# MIRRA

Training-free video object segmentation with an incremental ridge appearance memory.

Given the mask of the first frame, MIRRA segments the same objects in the rest of the video with a frozen image backbone. kNN label propagation keeps track of where each object is, and a ridge regression model solved in closed form from a Gram-matrix memory keeps track of what it looks like. Nothing is trained.

Paper: [MIRRA: Training-Free Video Object Segmentation via Incremental Ridge Appearance Memory](paper/13525128_Mochamad_Fachri_Alfaridzi_MIRRA_Training-Free_Video_Object_Segmentation_via_Incremental_Ridge_Appearance_Memory.pdf)

![pipeline](paper/figures/pipeline.png)

| J&F, kNN → MIRRA | DAVIS-17 val | SegTrack-v2 | YouTube-VOS 2019 (100 videos) |
|---|---|---|---|
| DINOv3 ViT-B | 76.66 → **81.88** | 83.81 → **87.29** | 80.49 → **80.98** |
| SAM 2.1 Hiera-B+ | 74.69 → **76.83** | 81.02 → 80.97 | 76.58 → **76.81** |
| ConvNeXt-S | 46.98 → **64.51** | 51.01 → **63.68** | 58.30 → **68.43** |

## Files

| File | Content |
|---|---|
| `mirra.py` | backbone features, kNN propagation, ridge memory, fusion, refinement |
| `data.py` | loading and J&F evaluation |
| `run.py`, `configs.json` | experiments: `knn`, `mirra`, `ablation`, `sensitivity` |
| `analysis.py` | anisotropy, eigen-direction attribution, masks of single frames |
| `uziel.py` | baseline of Uziel et al. on the same features |
| `convert.py` | SegTrack-v2 and YouTube-VOS to the DAVIS layout |
| `tables.py`, `figures.py` | paper tables, numbers in the text, figures, written to `outputs/` |
| `results/` | per-video scores behind every number in the paper |

## Setup

Python 3.11 and an NVIDIA GPU (MIRRA with ViT-B peaks at 4.1 GB).

```
pip install -r requirements.txt
```

Backbones are downloaded by `timm`. The DINOv3 and SAM 2.1 weights keep their own licences.

Datasets are not included. Put them under `data/`, or set `MIRRA_DATA` to another folder.

```
data/davis/DAVIS                DAVIS 2017 trainval, 480p
data/segtrackv2/davis_fmt       python convert.py segtrackv2 SegTrackv2 --out data/segtrackv2/davis_fmt
data/ytvos19_test100            python convert.py ytvos19 test.zip test_gt.zip --out data/ytvos19_test100
```

## Reproduce

Tables, figures and statistics from the stored results, without a GPU (`xai`, `objects` and `qualitative` also need DAVIS):

```
python tables.py
python figures.py
```

One experiment again:

```
python run.py --groups knn mirra
python run.py --groups mirra --videos dogs-jump india
python run.py --backbone convnext_small.dinov3_lvd1689m --groups knn mirra ablation
python run.py --dataset segtrackv2
python analysis.py
```

DINOv2 uses `--short 840`, every other backbone 960. The backbone names are in the files of `results/`.

The baseline needs the [official code](https://github.com/BGU-CS-VIL/Training-Free-VOS):

```
python uziel.py --code ../Training-Free-VOS
```

YouTube-VOS here means the first 100 test videos with an object in frame 0, annotated every fifth frame. Only objects visible in the first frame are scored, so the numbers are not comparable with the official server.
