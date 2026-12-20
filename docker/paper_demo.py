"""Reproduce the OpenCV-detector rows of the EVOLIN paper (IROS 2023).

For every annotated sequence found in the data folder:
  1. ground-truth lines are extracted from the CVAT annotations.xml in the same
     way as the authors' extract_lines.py (shipped with the dataset);
  2. LSD, EDLines and FLD are run on every RGB frame with the same OpenCV calls
     as the authors' detector containers
     (prime-slam/line-detection-association-dockers, detectors/{LSD,EDLines,FLD});
  3. the repository's own evaluation functions compute
       - vectorized precision / recall / F-score at 5 px (Table III, EDLines, FLD),
       - vectorized sAP / oAP at 5 and 10 px (Table II, LSD),
       - heatmap precision / recall / F-score (Table V, EDLines, FLD; optional);
  4. the numbers are printed next to the paper's.

Pass criterion (fixed before the first run): every Table III value of EDLines and
FLD on the evaluated sequences is within EVOLIN_TOL (default 2.0) percentage
points of the paper. Tables II and V are reported with the same tolerance but do
not decide the result line.
"""

import argparse
import json
import os
import resource
import sys
import tempfile
import time
import xml.etree.ElementTree as ET  # nosec B405
from pathlib import Path

import cv2
import numpy as np
from skimage import io

import evolin.metrics.detection.vectorized as vectorized_pkg
from evolin.metrics.detection.vectorized.constants import EVALUATION_RESOLUTION

# evaluation/.../vectorized/evaluate.py and evaluation/common/geometry/project_lines.py
# import EVALUATION_RESOLUTION from the package, which (at upstream HEAD 38e1b7f) only
# defines it in its `constants` submodule: expose the same value (128) on the package.
if not hasattr(vectorized_pkg, "EVALUATION_RESOLUTION"):
    vectorized_pkg.EVALUATION_RESOLUTION = EVALUATION_RESOLUTION

from evaluation.detection.classification.heatmap.evaluate import (  # noqa: E402
    calculate_heatmap_metrics,
)
from evaluation.detection.classification.vectorized.evaluate import (  # noqa: E402
    calculate_vectorized_metrics,
)

# Paper values (arXiv 2303.05162v2), in percent.
# Table III: (P5, R5, F5) for structural (ds) and orthogonal (d_perp) distance.
TABLE3 = {
    "EDLines": {
        "lr_kt2": {"structural": (12.1, 56.2, 19.9), "orthogonal": (19.2, 89.0, 31.6)},
        "of_kt2": {"structural": (14.7, 50.8, 22.8), "orthogonal": (24.0, 82.5, 37.1)},
        "fr1_desk": {"structural": (4.2, 50.9, 7.8), "orthogonal": (7.7, 93.2, 14.3)},
        "fr3_cabinet": {
            "structural": (12.9, 68.0, 21.7),
            "orthogonal": (18.0, 94.5, 30.2),
        },
    },
    "FLD": {
        "lr_kt2": {"structural": (10.5, 45.6, 17.0), "orthogonal": (18.9, 82.3, 30.7)},
        "of_kt2": {"structural": (13.1, 45.7, 20.4), "orthogonal": (22.7, 79.1, 35.3)},
        "fr1_desk": {"structural": (4.0, 42.9, 7.3), "orthogonal": (8.3, 89.9, 15.2)},
        "fr3_cabinet": {
            "structural": (13.4, 54.6, 21.5),
            "orthogonal": (21.9, 89.2, 35.2),
        },
    },
}
TABLE3_FPS = {
    "EDLines": {"lr_kt2": 387, "of_kt2": 325, "fr1_desk": 213, "fr3_cabinet": 679},
    "FLD": {"lr_kt2": 346, "of_kt2": 284, "fr1_desk": 180, "fr3_cabinet": 668},
}
# Table II, LSD: (sAP5, sAP10, oAP5, oAP10) and FPS.
TABLE2_LSD = {
    "lr_kt2": ((17.3, 23.1, 44.8, 46.3), 111),
    "of_kt2": ((12.8, 19.9, 41.6, 43.7), 112),
    "fr1_desk": ((8.3, 16.7, 31.5, 35.6), 61),
    "fr3_cabinet": ((30.9, 39.8, 60.0, 61.6), 139),
}
# Table V: heatmap (P, R, F).
TABLE5 = {
    "EDLines": {
        "lr_kt2": (52.5, 86.4, 65.3),
        "of_kt2": (61.6, 78.2, 68.9),
        "fr1_desk": (26.5, 91.6, 41.1),
        "fr3_cabinet": (57.9, 93.5, 71.5),
    },
    "FLD": {
        "lr_kt2": (53.6, 79.3, 64.0),
        "of_kt2": (60.9, 72.6, 66.2),
        "fr1_desk": (28.1, 86.4, 42.4),
        "fr3_cabinet": (66.1, 87.6, 75.3),
    },
}


def raise_open_file_limit(wanted: int = 8192) -> None:
    """evaluation.common.utils.create_image_sizes_batch keeps every image of a
    sequence open at once (fr3_cabinet: 1147 > the usual soft limit of 1024)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def find_sequence(data_dir: Path, seq: str):
    for candidate in (data_dir / seq / seq, data_dir / seq):
        if (candidate / "annotations.xml").is_file() and (candidate / "rgb").is_dir():
            return candidate
    return None


def extract_gt(annotations: Path, n_frames: int, out_dir: Path, keep_outside: bool):
    """Same parsing as the authors' extract_lines.py; frames >= n_frames
    (annotated but without an RGB image) are dropped."""
    lines = {i: [] for i in range(n_frames)}
    skipped_outside = 0
    multi_point = 0
    for track in ET.parse(annotations).getroot().iter("track"):  # nosec B314
        for polyline in track.iter("polyline"):
            frame = int(polyline.get("frame"))
            if frame >= n_frames:
                continue
            if polyline.get("outside") == "1" and not keep_outside:
                skipped_outside += 1
                continue
            points = polyline.get("points").split(";")
            if len(points) != 2:
                # fr1_desk has one 3-point polyline (track 145, frame 66) whose first
                # two points coincide; extract_lines.py would raise here. Keep its ends.
                multi_point += 1
            start, end = points[0], points[-1]
            x1, y1 = map(float, start.split(","))
            x2, y2 = map(float, end.split(","))
            lines[frame].append([x1, y1, x2, y2])
    out_dir.mkdir(parents=True, exist_ok=True)
    digits = len(str(n_frames)) + 1
    for frame, frame_lines in lines.items():
        np.savetxt(
            out_dir / f"{str(frame).zfill(digits)}.csv", frame_lines, delimiter=","
        )
    return sum(len(v) for v in lines.values()), skipped_outside, multi_point


def build_detector(name: str):
    if name == "LSD":
        return cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    if name == "EDLines":
        return cv2.ximgproc.createEdgeDrawing()
    if name == "FLD":
        return cv2.ximgproc.createFastLineDetector()
    raise ValueError(name)


def detect(name: str, model, gray: np.ndarray):
    """Returns (lines Nx4, scores or None), as the authors' adapters do."""
    if name == "LSD":
        lines, _, _, scores = model.detect(gray)
        return lines.flatten().reshape(-1, 4), scores.flatten()
    if name == "EDLines":
        model.detectEdges(gray)
        raw = model.detectLines()
    else:
        raw = model.detect(gray)
    if raw is None:
        return np.zeros((0, 4)), None
    return np.array(raw.squeeze()).reshape(-1, 4), None


def run_detector(name: str, images, out_dir: Path):
    model = build_detector(name)
    lines_dir = out_dir / "lines"
    scores_dir = out_dir / "scores"
    lines_dir.mkdir(parents=True, exist_ok=True)
    elapsed = 0.0
    n_lines = 0
    for path in images:
        image = io.imread(path)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        start = time.perf_counter()
        lines, scores = detect(name, model, gray)
        elapsed += time.perf_counter() - start
        n_lines += len(lines)
        np.savetxt(lines_dir / f"{path.stem}.csv", lines, delimiter=",")
        if scores is not None:
            scores_dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(scores_dir / f"{path.stem}.csv", scores, delimiter=",")
    return len(images) / elapsed, n_lines


def pick(metrics, name, distance=None, threshold=None, scored=False):
    for info in metrics:
        if info.name != name:
            continue
        extra = info.additional_information or []
        dist = [a for a in extra if hasattr(a, "distance")]
        has_score = any(hasattr(a, "score_threshold") for a in extra)
        if has_score != scored:
            continue
        if distance is not None:
            if not dist or dist[0].distance != distance:
                continue
            if threshold is not None and float(dist[0].distance_threshold) != threshold:
                continue
        return 100.0 * float(info.value)
    raise KeyError((name, distance, threshold))


def check(rows, ours, paper, label, tol):
    ok = abs(ours - paper) <= tol
    rows.append((label, paper, ours, ours - paper, ok))
    return ok


def print_rows(title, rows):
    print(f"\n[demo] {title}")
    print(f"[demo] {'metric':48s} {'paper':>7s} {'ours':>7s} {'diff':>7s}")
    for label, paper, ours, diff, ok in rows:
        print(
            f"[demo] {label:48s} {paper:7.1f} {ours:7.1f} {diff:+7.1f}  {'ok' if ok else 'OUT'}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    raise_open_file_limit()

    seqs = os.environ.get("EVOLIN_SEQS", "lr_kt2 fr3_cabinet").split()
    tol = float(os.environ.get("EVOLIN_TOL", "2.0"))
    do_heatmap = os.environ.get("EVOLIN_HEATMAP", "1") == "1"
    keep_outside = os.environ.get("EVOLIN_KEEP_OUTSIDE", "1") == "1"
    out_root = Path(
        os.environ.get("EVOLIN_OUT") or tempfile.mkdtemp(prefix="evolin_demo_")
    )
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[demo] outputs in {out_root}; tolerance {tol} pp; sequences {seqs}")

    table3_rows, table2_rows, table5_rows, fps_rows = [], [], [], []
    table3_ok, other_ok, evaluated = True, True, []
    summary = {}
    for seq in seqs:
        seq_dir = find_sequence(args.data, seq)
        if seq_dir is None:
            print(f"[demo] {seq}: not found under {args.data}, skipped")
            continue
        evaluated.append(seq)
        images = sorted((seq_dir / "rgb").iterdir())
        gt_dir = out_root / seq / "gt_lines"
        n_gt, n_outside, n_multi = extract_gt(
            seq_dir / "annotations.xml", len(images), gt_dir, keep_outside
        )
        print(
            f"[demo] {seq}: {len(images)} frames, {n_gt} ground-truth lines "
            f"({n_outside} 'outside' polylines dropped, {n_multi} polylines with "
            f"more than 2 points reduced to their end points)"
        )
        summary[seq] = {"frames": len(images), "gt_lines": n_gt}

        for det in ("EDLines", "FLD", "LSD"):
            det_dir = out_root / seq / det
            fps, n_lines = run_detector(det, images, det_dir)
            print(
                f"[demo] {seq} {det}: {n_lines} lines, {fps:.0f} FPS (detection only)"
            )
            paper_fps = TABLE3_FPS.get(det, {}).get(seq) or TABLE2_LSD[seq][1]
            fps_rows.append((f"{seq} {det} FPS", paper_fps, fps, fps - paper_fps, True))
            t0 = time.perf_counter()
            if det == "LSD":
                thresholds = det_dir / "score_thresholds.txt"
                np.savetxt(thresholds, [0.0, 1.0])
                metrics = calculate_vectorized_metrics(
                    images_path=seq_dir / "rgb",
                    pred_lines_batch_path=det_dir / "lines",
                    gt_lines_batch_path=gt_dir,
                    distance_thresholds=np.array([5.0, 10.0]),
                    scores_batch_path=det_dir / "scores",
                    score_thresholds_path=thresholds,
                )
                values = [
                    pick(metrics, "average_precision", "structural", 5.0),
                    pick(metrics, "average_precision", "structural", 10.0),
                    pick(metrics, "average_precision", "orthogonal", 5.0),
                    pick(metrics, "average_precision", "orthogonal", 10.0),
                ]
                summary[seq][det] = dict(
                    zip(["sAP5", "sAP10", "oAP5", "oAP10"], values)
                )
                for label, ours, paper in zip(
                    ["sAP5", "sAP10", "oAP5", "oAP10"], values, TABLE2_LSD[seq][0]
                ):
                    other_ok &= check(
                        table2_rows, ours, paper, f"{seq} LSD {label}", tol
                    )
            else:
                metrics = calculate_vectorized_metrics(
                    images_path=seq_dir / "rgb",
                    pred_lines_batch_path=det_dir / "lines",
                    gt_lines_batch_path=gt_dir,
                    distance_thresholds=np.array([5.0]),
                )
                summary[seq][det] = {}
                for dist, short in (("structural", "ds"), ("orthogonal", "dperp")):
                    paper = TABLE3[det][seq][dist]
                    for k, metric in enumerate(("precision", "recall", "fscore")):
                        ours = pick(metrics, metric, dist, 5.0)
                        summary[seq][det][f"{short}_{metric}5"] = ours
                        table3_ok &= check(
                            table3_rows,
                            ours,
                            paper[k],
                            f"{seq} {det} {short} {metric}@5",
                            tol,
                        )
                if do_heatmap:
                    hm = calculate_heatmap_metrics(
                        images_path=seq_dir / "rgb",
                        pred_lines_batch_path=det_dir / "lines",
                        gt_lines_batch_path=gt_dir,
                    )
                    for k, metric in enumerate(("precision", "recall", "fscore")):
                        ours = pick(hm, metric)
                        summary[seq][det][f"heatmap_{metric}"] = ours
                        other_ok &= check(
                            table5_rows,
                            ours,
                            TABLE5[det][seq][k],
                            f"{seq} {det} heatmap {metric}",
                            tol,
                        )
            print(f"[demo] {seq} {det}: metrics in {time.perf_counter() - t0:.0f} s")

    with open(out_root / "summary.json", "w") as out:
        json.dump(summary, out, indent=1)

    if not evaluated:
        print("[demo] RESULT: FAIL (no sequence found; run docker/fetch_data.py first)")
        return 1
    print_rows("Table III (EDLines, FLD): vectorized P/R/F at 5 px [%]", table3_rows)
    print_rows(
        "Table II (LSD): vectorized average precision [%] (secondary)", table2_rows
    )
    if table5_rows:
        print_rows("Table V (EDLines, FLD): heatmap P/R/F [%] (secondary)", table5_rows)
    print(
        "\n[demo] FPS (detection only, --cpus limited; paper: i5-11300H, not compared)"
    )
    for label, paper, ours, _, _ in fps_rows:
        print(f"[demo] {label:48s} {paper:7.0f} {ours:7.0f}")

    n3 = sum(r[4] for r in table3_rows)
    n_other = sum(r[4] for r in table2_rows + table5_rows)
    n_other_all = len(table2_rows) + len(table5_rows)
    max3 = max(abs(r[3]) for r in table3_rows)
    detail = (
        f"Table III {n3}/{len(table3_rows)} values within {tol} pp (max |diff| {max3:.1f}); "
        f"secondary Tables II+V {n_other}/{n_other_all}; sequences {' '.join(evaluated)}"
    )
    print(f"\n[demo] RESULT: {'PASS' if table3_ok else 'FAIL'} ({detail})")
    return 0 if table3_ok else 1


if __name__ == "__main__":
    sys.exit(main())
