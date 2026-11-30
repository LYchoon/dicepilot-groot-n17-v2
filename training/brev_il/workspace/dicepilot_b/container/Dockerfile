FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 ffmpeg libgl1 libglib2.0-0 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN ln -sf /usr/bin/python3.12 /usr/local/bin/python3

RUN apt-get update && apt-get install -y --no-install-recommends libpython3.12 && rm -rf /var/lib/apt/lists/*
ENV LD_LIBRARY_PATH=/work/env/torchcodec:/work/env/torch/lib
