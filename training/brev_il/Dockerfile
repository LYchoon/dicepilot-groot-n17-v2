FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive MAX_JOBS=2 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y python3.12 python3.12-venv python3-dev ffmpeg libgl1 libglib2.0-0 libgomp1 git ninja-build build-essential && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
COPY migration/environment_versions.json /tmp/environment_versions.json
RUN python -c "import json; d=json.load(open('/tmp/environment_versions.json')); skip={'torch','torchvision','gr00t','flash_attn','deepspeed'}; open('/tmp/requirements.txt','w').write('\n'.join(k+'=='+v for k,v in d.items() if k not in skip))" && pip install -r /tmp/requirements.txt
RUN pip install flash-attn==2.8.3 --no-build-isolation
ENV PYTHONPATH=/work/code:/work/code/omega_src
ENV LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torchcodec:/opt/venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/lib64
WORKDIR /work/code
