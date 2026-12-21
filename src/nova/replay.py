"""Rebuild the published coordinate system and sampling order from official PCD files."""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .preprocess import clean_transform, index_digest, run
from .protocol import classes_for


BUNDLES = {
    "asn": ("3257f9be8cd727123088459ff183b5b241b3ca4e367febdf9e3413156a4856b7", 1312),
    "real3d": ("33b4d7840c0240e8af0326a8aa68faf6e74a3b4ce18474f1936454d4804ae1f7", 1206),
}


def _manifest(bundle, dataset, data, assets):
    digest, ntest = BUNDLES[dataset]
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != digest:
        raise ValueError("wrong or damaged replay bundle")
    classes = classes_for(dataset)
    samples = []
    with zipfile.ZipFile(bundle) as z:
        records = json.loads(z.read("records.json"))
        if records["version"] != 1 or records["dataset"] != dataset:
            raise ValueError("replay version or dataset mismatch")
        for i, item in enumerate(records["samples"]):
            c, split, stem = (item[k] for k in ("class_name", "split", "stem"))
            if c not in classes or split not in {"train", "test"} or Path(stem).name != stem:
                raise ValueError("invalid replay row")
            pose = assets / f"{i}.json"
            fps = assets / f"{i}.npy"
            pose.write_text(json.dumps(clean_transform(item["pose"])))
            index = np.frombuffer(z.read(f"fps/{i}.bin"), dtype="<u4")
            if index.shape != (16384,) or index_digest(index) != item["fps_sha256"]:
                raise ValueError(f"{c}/{stem}: sampling order changed")
            np.save(fps, index.astype(np.int64), allow_pickle=False)
            row = {
                k: item[k]
                for k in (
                    "class_name",
                    "split",
                    "stem",
                    "source_xyz_sha256",
                    "processed_xyz_sha256",
                    "fps_sha256",
                )
            }
            row.update(
                source=f"{c}/{split}/{stem}.pcd",
                transform=pose.name,
                fps_indices=fps.name,
                object_label=0,
            )
            if split == "test":
                real = dataset == "real3d"
                gt = Path(c) / ("gt" if real else "GT") / (stem + ".txt")
                row["point_mask_sha256"] = item["point_mask_sha256"]
                if (data / gt).is_file():
                    row.update(
                        gt_xyz_labels=gt.as_posix(),
                        gt_delimiter=None if real else ",",
                        gt_mapping=dataset + "_raw",
                        gt_subset=item["gt_subset"],
                        object_label=1,
                    )
            samples.append(row)
    expected = {
        f"{c}/{split}/{p.name}"
        for c in classes
        for split in ("train", "test")
        for p in (data / c / split).glob("*.pcd")
    }
    if len(samples) != len(classes) * 4 + ntest or {r["source"] for r in samples} != expected:
        raise ValueError("official file list mismatch; check dataset root and split")
    manifest = assets / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}))
    return manifest


def replay(dataset, data_root, bundle, output):
    with tempfile.TemporaryDirectory() as tmp:
        assets = Path(tmp)
        manifest = _manifest(Path(bundle), dataset, Path(data_root), assets)
        run(manifest, data_root, output, classes_for(dataset), assets_root=assets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=BUNDLES)
    for name in ("data-root", "bundle", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    replay(**vars(args))


if __name__ == "__main__":
    main()
