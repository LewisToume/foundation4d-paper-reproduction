"""Plan or fetch a bounded subset from Waymo's official Perception bucket via gcloud."""

import argparse
import subprocess
from pathlib import Path

BUCKET = "gs://waymo_open_dataset_v_1_4_3/individual_files"


def objects(folder, count):
    listing = subprocess.check_output(["gcloud", "storage", "ls", "--long", f"{BUCKET}/{folder}/*.tfrecord"], text=True)
    objects = []
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[-1].startswith("gs://") and fields[0].isdigit():
            objects.append((fields[-1], int(fields[0])))
    if len(objects) < count:
        raise SystemExit(f"Expected {count} {folder} segments, found {len(objects)}")
    return sorted(objects)[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/waymo-raw"))
    parser.add_argument("--train-clips", type=int, default=1)
    parser.add_argument("--val-clips", type=int, default=1)
    parser.add_argument("--max-gib", type=float, default=4)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if min(args.train_clips, args.val_clips, args.max_gib) <= 0:
        parser.error("Require positive clip counts and size budget")
    plan = []
    for folder, count in (("training", args.train_clips), ("validation", args.val_clips)):
        for uri, size in objects(folder, count):
            destination = args.output / folder / uri.rsplit("/", 1)[-1]
            plan.append((uri, size, destination))
            print(f"{size / 2**30:.2f} GiB  {uri}")
    size = sum(row[1] for row in plan) / 2**30
    print(f"Total raw size: {size:.2f} GiB", flush=True)
    if size > args.max_gib:
        raise SystemExit(f"Plan exceeds --max-gib {args.max_gib}")
    if args.plan_only:
        return
    for uri, size, destination in plan:
        if destination.is_file() and destination.stat().st_size == size:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial")
        subprocess.run(["gcloud", "storage", "cp", uri, str(temporary)], check=True)
        if temporary.stat().st_size != size:
            raise OSError(f"Incomplete download: {uri}")
        temporary.replace(destination)


if __name__ == "__main__":
    main()
