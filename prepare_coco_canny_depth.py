import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import pipeline


def load_captions(captions_json_path: Path):
    with open(captions_json_path, "r") as f:
        data = json.load(f)

    captions_by_image = {}
    for ann in data["annotations"]:
        image_id = int(ann["image_id"])
        captions_by_image.setdefault(image_id, []).append(ann["caption"])

    return captions_by_image


def make_records(coco_root: Path, split: str, captions_by_image, max_images=None, seed=123):
    img_dir = coco_root / f"{split}2017"

    records = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        image_id = int(img_path.stem)
        captions = captions_by_image.get(image_id, [])

        if len(captions) == 0:
            continue

        records.append(
            {
                "image_id": image_id,
                "path": str(img_path),
                "captions": captions,
            }
        )

    random.seed(seed)
    random.shuffle(records)

    if max_images is not None:
        records = records[:max_images]

    return records


def make_canny(img_pil: Image.Image, size: int, low=100, high=200):
    img = img_pil.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return Image.fromarray(edges)


def normalize_depth_pil(depth_pil: Image.Image, size: int):
    depth = depth_pil.convert("L").resize((size, size), Image.BICUBIC)
    arr = np.array(depth).astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def chunks(xs, batch_size):
    for i in range(0, len(xs), batch_size):
        yield xs[i : i + batch_size]


def sample_already_done(output_dir: Path, image_id: int):
    sample_dir = output_dir / str(image_id)
    return (
        (sample_dir / "image.png").exists()
        and (sample_dir / "canny.png").exists()
        and (sample_dir / "depth.png").exists()
        and (sample_dir / "metadata.json").exists()
    )


def build_cache_batched(records, output_dir: Path, depth_estimator, resolution: int, batch_size: int, manifest_name: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    remaining = []

    for rec in records:
        image_id = rec["image_id"]
        sample_dir = output_dir / str(image_id)
        metadata_out = sample_dir / "metadata.json"

        if sample_already_done(output_dir, image_id):
            manifest.append(str(metadata_out))
        else:
            remaining.append(rec)

    print("already cached in this shard:", len(manifest))
    print("remaining in this shard:", len(remaining))

    remaining_batches = list(chunks(remaining, batch_size))

    for batch_records in tqdm(remaining_batches, desc="preprocessing COCO batches"):
        imgs = []
        valid_records = []

        for rec in batch_records:
            image_id = rec["image_id"]
            sample_dir = output_dir / str(image_id)
            sample_dir.mkdir(parents=True, exist_ok=True)

            image_out = sample_dir / "image.png"
            canny_out = sample_dir / "canny.png"

            try:
                img = Image.open(rec["path"]).convert("RGB")
                img = img.resize((resolution, resolution), Image.BICUBIC)

                canny = make_canny(img, resolution)

                img.save(image_out)
                canny.save(canny_out)

                imgs.append(img)
                valid_records.append(rec)

            except Exception as e:
                print("failed loading/canny:", image_id, e)
                continue

        if len(imgs) == 0:
            continue

        try:
            depth_outputs = depth_estimator(
                imgs,
                batch_size=batch_size,
            )
        except RuntimeError as e:
            print("batched depth failed, falling back one-by-one:", e)
            torch.cuda.empty_cache()
            depth_outputs = []
            for img in imgs:
                depth_outputs.append(depth_estimator(img))

        for rec, depth_out_obj in zip(valid_records, depth_outputs):
            image_id = rec["image_id"]
            sample_dir = output_dir / str(image_id)

            depth_out = sample_dir / "depth.png"
            metadata_out = sample_dir / "metadata.json"

            try:
                depth_raw = depth_out_obj["depth"]
                depth = normalize_depth_pil(depth_raw, resolution)
                depth.save(depth_out)

                caption = random.choice(rec["captions"])

                metadata = {
                    "image_id": image_id,
                    "caption": caption,
                    "all_captions": rec["captions"],
                    "image": str(sample_dir / "image.png"),
                    "canny": str(sample_dir / "canny.png"),
                    "depth": str(depth_out),
                }

                with open(metadata_out, "w") as f:
                    json.dump(metadata, f, indent=2)

                manifest.append(str(metadata_out))

            except Exception as e:
                print("failed saving depth/metadata:", image_id, e)
                continue

        manifest_path = output_dir / manifest_name
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    manifest_path = output_dir / manifest_name
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--coco_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["train", "val"], default="train")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--depth_model", type=str, default="Intel/dpt-hybrid-midas")
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)

    args = parser.parse_args()

    coco_root = Path(args.coco_root)
    output_dir = Path(args.output_dir)

    captions_path = coco_root / "annotations" / f"captions_{args.split}2017.json"
    captions_by_image = load_captions(captions_path)

    records = make_records(
        coco_root=coco_root,
        split=args.split,
        captions_by_image=captions_by_image,
        max_images=args.max_images,
        seed=args.seed,
    )

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError("--shard_id must be in [0, num_shards)")

    total_records_before_shard = len(records)
    records = records[args.shard_id :: args.num_shards]

    print("split:", args.split)
    print("total records before shard:", total_records_before_shard)
    print("num_shards:", args.num_shards)
    print("shard_id:", args.shard_id)
    print("records in this shard:", len(records))
    print("batch_size:", args.batch_size)
    print("loading depth estimator...")

    device_id = 0 if torch.cuda.is_available() else -1
    depth_estimator = pipeline(
        "depth-estimation",
        model=args.depth_model,
        device=device_id,
    )

    if args.num_shards == 1:
        manifest_name = "manifest.json"
    else:
        manifest_name = f"manifest_shard_{args.shard_id}_of_{args.num_shards}.json"

    manifest_path = build_cache_batched(
        records=records,
        output_dir=output_dir,
        depth_estimator=depth_estimator,
        resolution=args.resolution,
        batch_size=args.batch_size,
        manifest_name=manifest_name,
    )

    print("saved manifest:", manifest_path)


if __name__ == "__main__":
    main()
