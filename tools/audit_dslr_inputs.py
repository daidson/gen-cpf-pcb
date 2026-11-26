"""Read-only audit of local CVL archives, full-image labels and legacy crops."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import zipfile

from PIL import Image


def box(cx: float, cy: float, w: float, h: float, angle: float,
        width: int, height: int) -> list[float]:
    ex = abs(w * math.cos(angle)) / 2 + abs(h * math.sin(angle)) / 2
    ey = abs(w * math.sin(angle)) / 2 + abs(h * math.cos(angle)) / 2
    return [max(0, cx - ex), max(0, cy - ey), min(width, cx + ex), min(height, cy + ey)]


def normalize(corners: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = corners
    return [(x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height]


def iou(a: list[float], b: list[float]) -> float:
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--source-repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    angles, overlaps, captures, boards = [], [], [], set()
    archives = sorted((args.data_root/'PCB_DSLR_FULL').glob('*.zip'))
    for archive in archives:
        with zipfile.ZipFile(archive) as bundle:
            for member in sorted(bundle.namelist()):
                match = re.search(r'(pcb\d+)/(rec\d+)-annot\.txt$', member)
                if not match:
                    continue
                board_id, recording = match.groups()
                boards.add(board_id)
                image_member = member.removesuffix('-annot.txt') + '.jpg'
                # Pillow reads JPEG headers only. No extraction or pixel decoding.
                with bundle.open(image_member) as image_file, Image.open(image_file) as image:
                    width, height = image.size
                raw = bundle.read(member).decode(errors='replace')
                radians_labels, degrees_labels = [], []
                for line in raw.splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        cx, cy, w, h, angle = map(float, parts[:5])
                    except ValueError:
                        continue
                    angles.append(angle)
                    rad = box(cx, cy, w, h, angle, width, height)
                    deg = box(cx, cy, w, h, math.radians(angle), width, height)
                    overlaps.append(iou(rad, deg))
                    radians_labels.append(normalize(rad, width, height))
                    degrees_labels.append(normalize(deg, width, height))
                label_path = args.data_root/'PCB_DSLR_FULL_YOLO/labels'/f'{board_id}_{recording}.txt'
                disk = [list(map(float, line.split()[1:])) for line in label_path.read_text().splitlines() if line.strip()]
                def max_error(expected: list[list[float]]) -> float | None:
                    if len(expected) != len(disk):
                        return None
                    return max((abs(x-y) for a, b in zip(expected, disk) for x, y in zip(a, b)), default=0.0)
                captures.append({'id':f'{board_id}_{recording}', 'image_size':[width, height],
                                 'radians_max_error':max_error(radians_labels),
                                 'degrees_max_error':max_error(degrees_labels)})
    crop_labels = sorted((args.data_root/'PCB_DSLR_CROPS_512/orig_distribution/labels').glob('*.txt'))
    crop_counts, crop_classes = [], set()
    for label in crop_labels:
        lines = [line for line in label.read_text().splitlines() if line.strip()]
        crop_counts.append(len(lines))
        crop_classes.update(int(line.split()[0]) for line in lines)
    image_paths = list((args.data_root/'PCB_DSLR_FULL_YOLO/images').iterdir())
    diagnostic = args.source_repo/'results/gate_d/prediction_diagnostics.csv'
    with diagnostic.open() as stream:
        teacher = next(row for row in csv.DictReader(stream) if row['generation']=='gen0' and row['scope']=='all')
    script = args.source_repo/'scripts/prepare_pcb_dslr_full.py'
    report = {
        'method':'CPU read-only; ZIP annotations and JPEG headers; no extraction or inference',
        'source_script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
        'archives':len(archives), 'boards':len(boards), 'captures':len(captures), 'boxes':len(angles),
        'max_absolute_angle':max(map(abs, angles)),
        'fraction_absolute_angle_above_2pi':sum(abs(a)>2*math.pi for a in angles)/len(angles),
        'radians_matching_captures_tolerance_2e_6':sum(r['radians_max_error'] is not None and r['radians_max_error']<=2e-6 for r in captures),
        'degrees_matching_captures_tolerance_2e_6':sum(r['degrees_max_error'] is not None and r['degrees_max_error']<=2e-6 for r in captures),
        'degrees_vs_radians_aabb_iou_median':statistics.median(overlaps),
        'degrees_vs_radians_aabb_iou_below_075_fraction':sum(v<0.75 for v in overlaps)/len(overlaps),
        'full_image_entries':len(image_paths),
        'broken_image_symlinks':sum(p.is_symlink() and not p.exists() for p in image_paths),
        'legacy_crops':{'label_files':len(crop_labels), 'nonempty':sum(n>0 for n in crop_counts),
                        'boxes':sum(crop_counts), 'class_ids':sorted(crop_classes)},
        'archived_teacher_diagnostics':teacher,
        'not_recomputed':['crop matching against corrected full-image boxes', '21.1% grid coverage',
                          'historical publication impact', 'GMM simulation or sklearn parity'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='archived_teacher_diagnostics'},indent=2))


if __name__ == '__main__':
    main()
