# EVOLIN benchmark (IROS 2023) - headless replication image.
#
# The image contains the evolin metrics library and evaluation scripts, the
# repository's unit tests, and the three OpenCV line detectors the paper runs
# (LSD, EDLines, FLD) with the same calls and the same OpenCV version as the
# authors' detector containers (prime-slam/line-detection-association-dockers).
#
# Build:
#   docker build -t osrr/prime-slam__evolin:demo .
#
# Unit tests only (no data needed):
#   docker run --rm osrr/prime-slam__evolin:demo
#
# Paper demo (Tables II, III and V for the OpenCV detectors): download the
# authors' annotated sequences once (about 0.9 GB for lr_kt2 + fr3_cabinet):
#   docker run --rm -v <data>:/data \
#     osrr/prime-slam__evolin:demo python3 /evolin/docker/fetch_data.py /data lr_kt2 fr3_cabinet
# then run the detectors and the evolin metrics on every frame:
#   docker run --rm -v <data>:/data:ro \
#     osrr/prime-slam__evolin:demo bash /evolin/docker/run_demo.sh /data
# The last line is "[demo] RESULT: PASS|FAIL" (Table III, every value within
# EVOLIN_TOL percentage points of the paper, default 2.0).
#
# Environment: EVOLIN_SEQS (default "lr_kt2 fr3_cabinet"), EVOLIN_TOL (2.0),
# EVOLIN_HEATMAP (1 = also Table V heatmap metrics), EVOLIN_OUT (output folder,
# default: a new temporary folder).

FROM python:3.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=3 \
    OPENCV_NUM_THREADS=3

# Versions of early 2023 (the paper's era; requirements.txt is unpinned).
# opencv-contrib 4.7.0.68 is the version of the authors' EDLines/FLD
# containers; the headless wheel has the same ximgproc/LSD code without libGL.
RUN python3 -m pip install --no-cache-dir \
        numpy==1.24.1 \
        scipy==1.10.0 \
        scikit-image==0.19.3 \
        Pillow==9.4.0 \
        joblib==1.2.0 \
        tqdm==4.64.1 \
        pytest==7.2.1 \
        opencv-contrib-python-headless==4.7.0.68

WORKDIR /evolin
COPY . /evolin
ENV PYTHONPATH=/evolin

RUN useradd --create-home --uid 1000 evolin
USER evolin

CMD ["bash", "/evolin/docker/run_demo.sh"]
