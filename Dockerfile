FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
    libegl1 \
    libgl1 \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libxfixes3 \
    libpng16-16 \
    libjpeg8 \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    python3-pip \
    python3-dev \
    libgl1-mesa-dri \
    libx11-6 \
    libxrender1 \
    libsm6 \
    libice6 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m  pip install --no-cache-dir \
    nlopt==2.10.0 \
    numpy==2.2.6 \
    open3d==0.19.0 \
    opencv-python==4.13.0.92 \ 
    numba==0.63.1

RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir --upgrade open3d==0.19.0

COPY . .

ENTRYPOINT ["python3", "main.py"]
