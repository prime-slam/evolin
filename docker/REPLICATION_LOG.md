---
venue: IROS
year: 2023
repo: prime-slam__evolin
url: https://github.com/prime-slam/evolin
commit: 38e1b7f
paper: "EVOLIN Benchmark: Evaluation of Line Detection and Association"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/paper_demo.py, docker/fetch_data.py
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: downloaded EVOLIN annotated sequences from the authors' public Yandex Disk (lr_kt2 430 MB, of_kt2 303 MB, fr1_desk 345 MB, fr3_cabinet 507 MB zips)
demo: pytest (74 tests), then OpenCV LSD/EDLines/FLD on every annotated frame and the repo's evaluation functions for Tables III, II and V, compared with the paper
run_command: "docker build -t osrr/prime-slam__evolin:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/prime-slam__evolin:demo python3 /evolin/docker/fetch_data.py /data lr_kt2 fr3_cabinet && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/prime-slam__evolin:demo bash /evolin/docker/run_demo.sh /data"
result: partial
result_detail: "pytest 74 passed; Table III EDLines/FLD P/R/F@5 px on all 4 annotated sequences: 48/48 values equal to the paper at 0.1 pp precision; Table II LSD sAP/oAP 16/16 within 0.1 pp; Table V heatmap P/R/F on fr3_cabinet 6/6 identical (other sequences' heatmap not run)"
fixes: evaluation/.../vectorized/evaluate.py imports EVALUATION_RESOLUTION from a package that no longer exports it (attribute set from constants module in the demo); create_image_sizes_batch keeps all images open (raised RLIMIT_NOFILE for fr3_cabinet's 1147 frames); lr_kt2 annotations have a frame 881 with no image (dropped); one 3-point polyline in fr1_desk (end points kept); Debian bullseye-security 404 (dropped apt, download in Python); era pins numpy 1.24.1, scipy 1.10.0, scikit-image 0.19.3, opencv-contrib-headless 4.7.0.68
image_size: 559 MB
build_minutes: 1
work_minutes: 120
date: "2026-12-20"
---

## Summary

EVOLIN is a benchmark (metrics library + evaluation scripts + line-annotated ICL-NUIM / TUM RGB-D
frames) for line detection and association. The repository contains the metrics only; the
detectors are in a second repository (prime-slam/line-detection-association-dockers) and the
annotations on a public Yandex Disk folder. I containerised the metrics, reproduced the three
OpenCV detectors exactly as the authors' detector containers call them (same OpenCV version), and
ran the repository's own evaluation functions on **every frame of all four annotated sequences**.
Table III (EDLines and FLD, vectorized precision / recall / F-score at 5 px, structural and
orthogonal distance) is reproduced **exactly** (48/48 values identical at the paper's 0.1 %
precision), Table II for LSD (sAP5/sAP10/oAP5/oAP10) to within 0.1 pp on 16/16 values, and
Table V (EDLines and FLD heatmap precision / recall / F-score) on fr3_cabinet exactly (6/6; the other sequences' heatmap metrics were not run, about 15 min per detector and sequence on 3 CPUs). The 74 unit tests pass. The other 14 of the 17 detectors,
the association benchmark (LBD/DLD/WLD/LineTR/SOLD2) and the pose-error and repeatability metrics
(need the authors' custom g2opy) were not run.

## Repository

- `evolin/metrics/detection/vectorized/` - structural / orthogonal distances, bipartite TP
  matching, P/R/F, PR curve, AP, repeatability; lines scaled to 128x128 (`constants.py`).
- `evolin/metrics/detection/heatmap/` - pixel heatmap P/R/F and AP (joblib-parallel).
- `evolin/metrics/association/` - association classification, pose error and AUC.
- `evaluation/` - CLI wrappers (CSV folders in, JSON out), with small `example/` folders.
- `tests/` - 74 pytest unit tests on synthetic lines (`tests/data/*.csv`).
- `requirements.txt` unpinned (black, joblib, numpy, pillow, pre-commit, pytest, scikit-image,
  scipy, tqdm); CI uses Python 3.9. `g2o` is imported only in
  `evaluation/common/geometry/relative_pose.py` (pose error, repeatability's relative pose).
- No Dockerfile, no ROS, no GPU code, no neural networks.

## Steps

1. **Paper and target.** arXiv 2303.05162v2 (converted with `pdftotext`). The repo's
   own content are the metrics; the paper's numbers (Tables II-VII) are metric values for 17
   detectors and 5 associators. 14 detectors are neural networks with separate weights and
   containers; LSD, EDLines and FLD are taken from OpenCV ("Implementations of the following
   algorithms were taken from OpenCV: LSD, EDLines, and FLD", Sec. V-A). Target chosen: the
   OpenCV-detector rows.
2. **Pass criterion, written before the first data run** (first line of this log's draft):
   Table III, EDLines and FLD on lr_kt2 and fr3_cabinet, structural and orthogonal P5/R5/F5,
   all 24 values within 2.0 pp of the paper. Secondary (reported, same tolerance, does not
   decide the result): Table II LSD sAP5/sAP10/oAP5/oAP10 and Table V EDLines/FLD heatmap P/R/F.
   After the pass, of_kt2 and fr1_desk were added (same criterion, 48 values); the criterion
   itself was not changed.
3. **Data.** The Yandex Disk public folder from `README.md` (https://disk.yandex.com/d/DLAOGP6FI_27hQ)
   is listable through the public Yandex API: `README.md`, `extract_lines.py`,
   `extract_associations.py` and one zip per sequence with `rgb/`, `depth/`, `annotations.xml`
   (CVAT video 1.1), poses and calibration. Downloaded all four (1.6 GB of zips, 1.7 GB unpacked).
   `docker/fetch_data.py` does this in Python.
4. **Detector settings.** Read the authors' detector containers
   (prime-slam/line-detection-association-dockers @ bff42ea, 2023-04-28,
   `detectors/{LSD,EDLines,FLD}/adapter.py`): images read with `skimage.io.imread`,
   `cv2.cvtColor(RGB2GRAY)`, then `cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)` (scores = NFA
   output), `cv2.ximgproc.createEdgeDrawing()` + `detectEdges`/`detectLines`, and
   `cv2.ximgproc.createFastLineDetector()`, all default parameters; EDLines/FLD pin
   `opencv-contrib-python==4.7.0.68` (LSD uses `opencv-python==4.6.0.66`). `docker/paper_demo.py`
   reproduces these calls with `opencv-contrib-python-headless==4.7.0.68` for all three.
5. **Ground truth.** `paper_demo.py:extract_gt` parses `annotations.xml` like the authors'
   `extract_lines.py` (every `<polyline>` of every `<track>`, including keyframes marked
   `outside="1"`: 113 in fr3_cabinet, 399 in lr_kt2, 761 in fr1_desk; `EVOLIN_KEEP_OUTSIDE=0`
   drops them, not used for the results). Two data quirks:
   lr_kt2 annotations go to frame 881 but there are only 881 images (0000-0880) and 880 poses, so
   frame 881 is dropped (the upstream script would write 882 GT files and
   `vectorized/evaluate.py` would then index past the image list); fr1_desk has one polyline with
   3 points (track 145, frame 66, `601.23,480.00;601.23,480.00;640.00,468.01`) on which
   `extract_lines.py` raises `ValueError: too many values to unpack`; its two end points are kept.
6. **Dockerfile.** First `python:3.9-slim-bullseye` with `apt-get install curl unzip`: failed,
   `E: Failed to fetch http://deb.debian.org/debian-security/pool/updates/main/c/curl/... 404 Not Found`.
   Dropped apt entirely (download and unzip in Python, `zipfile` with a path check) and moved to
   `python:3.9-slim-bookworm`. Pins of early 2023: numpy 1.24.1, scipy 1.10.0, scikit-image 0.19.3,
   Pillow 9.4.0, joblib 1.2.0, tqdm 4.64.1, pytest 7.2.1. Non-root `USER evolin`; build 1 min,
   no compilation (so the 3-job limit was not exercised); every container run with `--cpus=3` and
   `-e NVIDIA_VISIBLE_DEVICES=void`.
7. **Unit tests** (our run log): `74 passed, 1 warning in 8.08s`.
8. **First data run** crashed at import:
   `ImportError: cannot import name 'EVALUATION_RESOLUTION' from 'evolin.metrics.detection.vectorized'`.
   At HEAD the constant lives in `evolin/metrics/detection/vectorized/constants.py` and the package
   `__init__.py` no longer re-exports it, but `evaluation/detection/classification/vectorized/evaluate.py:35`
   and `evaluation/common/geometry/project_lines.py:22` still import it from the package, so the
   upstream vectorized evaluation CLI is broken at HEAD. `paper_demo.py` sets the attribute (same
   value, 128) on the package before importing the evaluation modules; no upstream file edited.
9. The heatmap metrics turned out slow (about 14 min per detector on lr_kt2 with 3 CPUs; joblib
   spawns `os.cpu_count()` workers). I stopped that run after 11 min (my own container) and ran the vectorized tables first with `EVOLIN_HEATMAP=0`.
10. **fr3_cabinet** then crashed with `OSError: [Errno 24] Too many open files`:
    `evaluation/common/utils.py:create_image_sizes_batch` opens every image of the sequence with
    PIL before closing them (1147 > soft limit 1024). `paper_demo.py` raises `RLIMIT_NOFILE` to 8192
    (within the hard limit) at start-up.
11. **Run 1** (lr_kt2 + fr3_cabinet): PASS, 24/24 Table III values identical,
    Table II 8/8 identical; 1.5 min wall time.
12. **Run 2** (all four sequences, after the fr1_desk polyline fix): PASS,
    48/48 Table III identical, Table II 16/16 within 0.1 pp; lr_kt2 and fr3_cabinet values equal to
    run 1 (deterministic). 4.1 min.
13. **Run 3** (default settings incl. heatmap, fr3_cabinet only):
    PASS, Table III 12/12 and Table II 4/4 identical again, Table V heatmap P/R/F 6/6 identical; heatmap metrics took 297 s (EDLines) and 258 s (FLD); 10 min wall time.
14. **Run 4, sensitivity** (`EVOLIN_KEEP_OUTSIDE=0`, lr_kt2 +
    fr3_cabinet, vectorized): dropping the 399 / 113 `outside="1"` polylines raises every Table III
    recall by 0.4-0.8 pp (e.g. lr_kt2 EDLines d⊥ recall 89.8 vs paper 89.0), so the paper's numbers
    were computed with them kept, as `extract_lines.py` does. Not used for the result.

## Result

Run 2 (excerpt of the output):

```
[demo] lr_kt2: 881 frames, 41099 ground-truth lines (0 'outside' polylines dropped, 0 polylines with more than 2 points reduced to their end points)
[demo] of_kt2: 881 frames, 68388 ground-truth lines (...)
[demo] fr1_desk: 613 frames, 31458 ground-truth lines (0 'outside' polylines dropped, 1 polylines with more than 2 points reduced to their end points)
[demo] fr3_cabinet: 1147 frames, 14703 ground-truth lines (...)
[demo] lr_kt2 EDLines ds precision@5                       12.1    12.1    +0.0  ok
[demo] lr_kt2 EDLines dperp recall@5                       89.0    89.0    +0.0  ok
[demo] fr1_desk FLD dperp fscore@5                         15.2    15.2    +0.0  ok
[demo] fr3_cabinet FLD dperp fscore@5                      35.2    35.2    -0.0  ok
[demo] of_kt2 LSD oAP5                                     41.6    41.5    -0.1  ok
[demo] fr1_desk LSD sAP10                                  16.7    16.8    +0.1  ok
[demo] RESULT: PASS (Table III 48/48 values within 2.0 pp (max |diff| 0.0); secondary Tables II+V 16/16; sequences lr_kt2 of_kt2 fr1_desk fr3_cabinet)
```

Paper vs ours (percent; paper = arXiv 2303.05162v2; ours = run 2, Table V from run 3):

| Table | Detector | Sequence | Metrics | Paper | Ours |
| --- | --- | --- | --- | --- | --- |
| III | EDLines | lr_kt2 | ds P/R/F5; d⊥ P/R/F5 | 12.1 56.2 19.9; 19.2 89.0 31.6 | 12.1 56.2 19.9; 19.2 89.0 31.6 |
| III | EDLines | of_kt2 | same | 14.7 50.8 22.8; 24.0 82.5 37.1 | 14.7 50.8 22.8; 24.0 82.5 37.1 |
| III | EDLines | fr1_desk | same | 4.2 50.9 7.8; 7.7 93.2 14.3 | 4.2 50.9 7.8; 7.7 93.2 14.3 |
| III | EDLines | fr3_cabinet | same | 12.9 68.0 21.7; 18.0 94.5 30.2 | 12.9 68.0 21.7; 18.0 94.5 30.2 |
| III | FLD | lr_kt2 | same | 10.5 45.6 17.0; 18.9 82.3 30.7 | 10.5 45.6 17.0; 18.9 82.3 30.7 |
| III | FLD | of_kt2 | same | 13.1 45.7 20.4; 22.7 79.1 35.3 | 13.1 45.7 20.4; 22.7 79.1 35.3 |
| III | FLD | fr1_desk | same | 4.0 42.9 7.3; 8.3 89.9 15.2 | 4.0 42.9 7.3; 8.3 89.9 15.2 |
| III | FLD | fr3_cabinet | same | 13.4 54.6 21.5; 21.9 89.2 35.2 | 13.4 54.6 21.5; 21.9 89.2 35.2 |
| II | LSD | lr_kt2 | sAP5 sAP10 oAP5 oAP10 | 17.3 23.1 44.8 46.3 | 17.3 23.1 44.8 46.3 |
| II | LSD | of_kt2 | same | 12.8 19.9 41.6 43.7 | 12.8 19.9 41.5 43.7 |
| II | LSD | fr1_desk | same | 8.3 16.7 31.5 35.6 | 8.3 16.8 31.5 35.6 |
| II | LSD | fr3_cabinet | same | 30.9 39.8 60.0 61.6 | 30.9 39.8 60.0 61.6 |
| V | EDLines | fr3_cabinet | heatmap P R F | 57.9 93.5 71.5 | 57.9 93.5 71.5 |
| V | FLD | fr3_cabinet | heatmap P R F | 66.1 87.6 75.3 | 66.1 87.6 75.3 |

Detection speed (FPS, detection call only, 3 CPUs, not part of the criterion; paper hardware
i5-11300H): EDLines 475/397/258/753, FLD 479/390/235/956, LSD 136/140/73/181 on
lr_kt2/of_kt2/fr1_desk/fr3_cabinet (paper: 387/325/213/679, 346/284/180/668, 111/112/61/139).
Same ordering between sequences and detectors.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/prime-slam__evolin.git
cd prime-slam__evolin
docker build -t osrr/prime-slam__evolin:demo .
# unit tests only
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/prime-slam__evolin:demo
# data (writes to <data>; the container user is uid 1000, so make <data> writable for it,
# or run fetch_data.py on the host with any Python 3.9+)
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data \
  osrr/prime-slam__evolin:demo python3 /evolin/docker/fetch_data.py /data lr_kt2 of_kt2 fr1_desk fr3_cabinet
# Tables III and II on all four sequences (about 4 min)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e EVOLIN_HEATMAP=0 \
  -e "EVOLIN_SEQS=lr_kt2 of_kt2 fr1_desk fr3_cabinet" -v <data>:/data:ro \
  osrr/prime-slam__evolin:demo bash /evolin/docker/run_demo.sh /data
# default: lr_kt2 + fr3_cabinet including the slow Table V heatmap metrics (about 40 min on 3 CPUs;
# fr3_cabinet alone: add -e EVOLIN_SEQS=fr3_cabinet, 10 min)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro \
  osrr/prime-slam__evolin:demo bash /evolin/docker/run_demo.sh /data
```

Add `-e EVOLIN_OUT=/out -v <out>:/out` to keep the detector outputs, GT CSVs and `summary.json`.

## Limitations / notes

- Only the three OpenCV detectors were run. The other 14 (neural: AFM, F-Clip, HAWP, HT-LCNN,
  L-CNN, LETR, LSDNet, M-LSD, TP-LSD, ULSD, SOLD2; classical but outside OpenCV: ELSED, FSG,
  LSWMS) live in the separate dockers repository, the neural ones with their own weights; their
  rows of Tables II-V were not checked. Since the metric code and GT extraction reproduce the OpenCV rows
  exactly, their numbers depend only on those detector outputs.
- Not run: association metrics (Table VII; needs associator outputs, LBD etc.), repeatability
  (Table VI) and pose error (both need the authors' custom `g2opy` branch `lines_opt`, which I did
  not build), and Table IV heatmap AP for LSD (the score thresholds the authors used to trace the
  heatmap PR curve are not published).
- The upstream evaluation CLI `evaluation/detection/classification/vectorized/evaluate.py` does not
  import at HEAD 38e1b7f (EVALUATION_RESOLUTION, step 8), and `create_image_sizes_batch` exceeds the
  default open-file limit on fr3_cabinet (step 10). Both are worked around in `docker/paper_demo.py`
  without editing upstream files; they would be worth an upstream fix.
- `extract_lines.py` (shipped with the data, not in the repo) keeps CVAT keyframes marked
  `outside="1"` (the track has ended there) as GT lines; the paper's numbers are reproduced only
  with that behaviour kept, so I kept it (run 4: dropping them raises Table III recall by 0.4-0.8 pp,
  exact match lost, criterion still met). Whether these should count as GT is a question for the
  authors.
- `evaluation/common/utils.py:is_nonzero_length` uses `logical_and` over x and y, so it also drops
  exactly horizontal or vertical predicted segments, not only zero-length ones. This is part of the
  authors' pipeline and is kept (the paper's numbers depend on it); not tested further.
- The LSD container of the authors used `opencv-python==4.6.0.66`; I used 4.7.0.68 contrib for all
  three. Table II matches within 0.1 pp, so the LSD code did not change between the two.
- FPS values depend on the CPU and are not compared.

## Reviewer note (2026-12-20)

Checked: the logs of runs 1, 2 and 3 print `[demo] RESULT: PASS` with max |diff| 0.0 (Table III 24/24, 48/48 and 12/12); run 4 gives max |diff| 0.8 pp, as described. The import bug is real: `evolin/metrics/detection/vectorized/__init__.py` only star-imports the metric modules, so `from evolin.metrics.detection.vectorized import EVALUATION_RESOLUTION` (`evaluation/common/geometry/project_lines.py:22`, `evaluation/detection/classification/vectorized/evaluate.py:35`) fails; the constant is defined in `constants.py:21`.

Downgraded from `success` to `partial`: the values that were run match the paper exactly, but only 3 of the 17 detectors (LSD, EDLines, FLD) were evaluated, Table V only on fr3_cabinet, and Table IV (LSD heatmap AP), Table VI (repeatability), Table VII (association) and the pose-error experiments were not run.
