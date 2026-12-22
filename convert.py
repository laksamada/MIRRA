import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def writer(out, video):
    folders = [out / kind / "480p" / video for kind in ("JPEGImages", "Annotations")]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def segtrackv2(source, out):
    names = sorted(p.name for p in (source / "JPEGImages").iterdir() if p.is_dir())
    for video in names:
        images, labels = writer(out, video)
        truth = source / "GroundTruth" / video
        objects = sorted((d for d in truth.iterdir() if d.is_dir()), key=lambda d: int(d.name)) or [truth]
        frames = sorted(p for p in (source / "JPEGImages" / video).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
        for t, path in enumerate(frames):
            frame = Image.open(path).convert("RGB")
            label = np.zeros(frame.size[::-1], np.uint8)
            for k, folder in enumerate(objects, 1):
                for mask in folder.glob(f"{path.stem}.*"):
                    label[np.array(Image.open(mask).convert("L")) > 127] = k
            frame.save(images / f"{t:05d}.jpg", quality=95)
            Image.fromarray(label).save(labels / f"{t:05d}.png")
    return names


def ytvos19(frames_zip, truth_zip, out, count=100):
    def index(archive, kind):
        members = {}
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) >= 3 and parts[-3] == kind and parts[-1]:
                members.setdefault(parts[-2], {})[Path(parts[-1]).stem] = name
        return members

    frames, truth = zipfile.ZipFile(frames_zip), zipfile.ZipFile(truth_zip)
    image_index, label_index = index(frames, "JPEGImages"), index(truth, "Annotations")
    names = []
    for video in sorted(image_index.keys() & label_index.keys()):
        stems = sorted(image_index[video].keys() & label_index[video].keys())
        read = lambda s: np.array(Image.open(io.BytesIO(truth.read(label_index[video][s]))))
        ids = [i for i in np.unique(read(stems[0])) if i not in (0, 255)] if len(stems) >= 3 else []
        if not ids:
            continue
        lookup = np.zeros(256, np.uint8)
        lookup[ids], lookup[255] = np.arange(1, len(ids) + 1), 255
        images, labels = writer(out, video)
        for s in stems:
            (images / f"{s}.jpg").write_bytes(frames.read(image_index[video][s]))
            Image.fromarray(lookup[read(s)]).save(labels / f"{s}.png")
        names.append(video)
        if len(names) == count:
            break
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["segtrackv2", "ytvos19"])
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = globals()[args.dataset](*args.sources, args.out)
    split = args.out / "ImageSets/2017/all.txt"
    split.parent.mkdir(parents=True, exist_ok=True)
    split.write_text("\n".join(names) + "\n")
    print(len(names), "videos")
