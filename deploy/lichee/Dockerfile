FROM debian:trixie-slim
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_AUTOINSTALL=false
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libgomp1 python3 python3-venv python3-opencv python3-matplotlib \
      python3-numpy python3-pil python3-psutil python3-requests python3-scipy python3-yaml \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --only-binary=:all: --extra-index-url https://pypi.riseproject.dev/simple/ \
       'torch==2.14.0+cpu' 'torchvision==0.29.1' 'lap==0.5.13' 'ultralytics-thop==2.2.3' \
       'fastapi==0.162.0' 'uvicorn==0.54.0' \
    && /opt/venv/bin/pip install --no-deps 'ultralytics==8.4.188' \
    && /opt/venv/bin/python -c "import cv2, torch, torchvision, lap, ultralytics, fastapi; assert 'FFMPEG:                      YES' in cv2.getBuildInformation() or cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG)"
RUN apt-get update && apt-get install -y --no-install-recommends python3-tk python3-pil.imagetk \
    && rm -rf /var/lib/apt/lists/* \
    && /opt/venv/bin/python -c "import tkinter; from PIL import ImageTk"
WORKDIR /app
COPY src ./src
COPY scripts/run_lichee.py ./scripts/run_lichee.py
ENTRYPOINT ["python", "-m", "scripts.run_lichee"]
