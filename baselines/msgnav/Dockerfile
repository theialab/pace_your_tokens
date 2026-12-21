# MSGNav's runtime: Python 3.9, torch 2.0.1 on CUDA 11.8, headless habitat-sim 0.2.5.
# The image carries dependencies; `runner.py` mounts the MSGNav source,
# the HM3D scene tree and the run directory. Build from the repository root:
#
#     docker build -t pacednav/msgnav baselines/msgnav
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/conda/bin:$PATH \
    HABITAT_SIM_HEADLESS=1 \
    MESA_GL_VERSION_OVERRIDE=3.3 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git libgl1 libegl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda && rm /tmp/miniforge.sh

RUN conda install -y python=3.9 && conda clean -afy
RUN pip install --no-cache-dir torch==2.0.1 torchvision==0.15.2 \
        --index-url https://download.pytorch.org/whl/cu118
RUN conda install -y -c conda-forge -c aihabitat habitat-sim=0.2.5 headless faiss-cpu=1.7.4 \
    && conda install -y \
        https://anaconda.org/pytorch3d/pytorch3d/0.7.4/download/linux-64/pytorch3d-0.7.4-py39_cu118_pyt201.tar.bz2 \
    && conda clean -afy
RUN pip install --no-cache-dir omegaconf==2.3.0 open-clip-torch==2.26.1 ultralytics==8.2.31 \
        supervision==0.21.0 opencv-python-headless==4.10.0.84 scikit-learn==1.4 \
        scikit-image==0.22 open3d==0.18.0 hipart==1.0.4 openai==1.35.3 httpx==0.27.2 \
        numpy==1.24.3 scipy==1.11.4 ollama numpy-quaternion matplotlib \
    && pip install --no-cache-dir git+https://github.com/ultralytics/CLIP.git
# Conda's numba 0.60 imports numpy._core, which numpy 1.24 lacks.
RUN pip install --no-cache-dir numba==0.58.1
# The installs above leave numpy 1.23.5 (egg), 2.0.2 and 1.24.3 layered in site-packages, and
# 2.0.2's numpy/_core directory breaks extensions built against numpy 2. Reinstall one numpy.
RUN SITE=/opt/conda/lib/python3.9/site-packages \
    && rm -rf $SITE/numpy $SITE/numpy-*.dist-info $SITE/numpy-*.egg \
    && pip install --no-cache-dir --no-deps numpy==1.24.3

# habitat-sim's headless renderer links libOpenGL and reaches the GPU through the driver's EGL,
# which the NVIDIA runtime mounts only for the graphics capability.
RUN apt-get update && apt-get install -y --no-install-recommends libopengl0 \
    && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

WORKDIR /opt/msgnav
