# Containerfile (OCI / Podman convention).
#
# Builds an image with whisperX + pyannote pre-installed, ready to run
# `transcript-from-video` and `transcript-to-md` on host audio/video files.
#
# Base choice: nvcr.io/nvidia/cuda over docker.io to use NVIDIA's own
# registry (more authoritative than the Docker Hub mirror), and ubi9
# over ubuntu so the stack is Red Hat-aligned. CUDA tag is 12.8.1
# (the latest patch of the 12.8.x line) to match PyTorch's
# `torch==X.Y.Z+cu128` wheel — the version pip installs from PyPI
# today. Going to CUDA 13 base would mismatch with the wheel's
# bundled libs; revisit once PyTorch publishes `+cu13x`.
# UBI10 is not yet an option: NVIDIA only publishes ubi10 tags for
# CUDA 13.2.x, not for the 12.x line.
#
# Build (with podman):
#     podman build -t transcript-video -f Containerfile .
#
# Run (GPU, NVIDIA CDI):
#     podman run --rm \
#         --device nvidia.com/gpu=all \
#         --security-opt=label=disable \
#         -e HF_TOKEN="$HF_TOKEN" \
#         -v "$(pwd):/data:Z" \
#         -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
#         transcript-video \
#         meeting.mp4 --md --tag openshift
#
# Run (CPU only): no GPU passthrough; the default --device auto falls back
# to CPU by itself, and a --cpus quota sets the default thread count.
#     podman run --rm \
#         -e HF_TOKEN="$HF_TOKEN" \
#         -v "$(pwd):/data:Z" \
#         -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
#         transcript-video \
#         meeting.mp4 --md
#
# The default working directory inside the container is /data, so paths
# in the command line are relative to the host directory mounted there.
# The HuggingFace cache is shared with the host so the diarization model
# is downloaded only once across runs.

FROM nvcr.io/nvidia/cuda:12.8.1-cudnn-runtime-ubi9

# Tooling: Python 3.14 (a direct package in the UBI9 AppStream repo)
# plus xz (needed to extract the static ffmpeg .tar.xz). The CUDA UBI9
# base already ships curl-minimal (provides /usr/bin/curl) and tar, so
# we don't request them here — doing so would trigger a curl /
# curl-minimal conflict.
#
# UBI9 does NOT include ffmpeg by default — it's omitted from RHEL/UBI
# for licensing reasons. We pull a static GPL build from John Van
# Sickle's canonical mirror; single binary, no system deps.
RUN dnf install -y --setopt=install_weak_deps=False \
        python3.14 \
        python3.14-devel \
        xz && \
    dnf clean all && \
    rm -rf /var/cache/dnf

# Make `python` and `python3` resolve to 3.14 so uv/pip helpers work
# without explicit version selection.
RUN ln -sf /usr/bin/python3.14 /usr/local/bin/python3 && \
    ln -sf /usr/bin/python3.14 /usr/local/bin/python

# Static ffmpeg build (johnvansickle.com is the canonical mirror linked
# from the official ffmpeg site).
RUN curl -fsSL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz \
        -o /tmp/ffmpeg.tar.xz && \
    mkdir -p /tmp/ffmpeg && \
    tar -xJf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1 && \
    install -m 0755 /tmp/ffmpeg/ffmpeg /usr/local/bin/ffmpeg && \
    install -m 0755 /tmp/ffmpeg/ffprobe /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg /tmp/ffmpeg.tar.xz

# uv is the primary package manager for this project (pip still works
# as a fallback). Installed under /usr/local/bin so it's on $PATH for
# any user.
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

WORKDIR /opt/transcript-video

# Install dependencies first (layer cache) — copy only what the build
# needs, not the whole tree, so source-only edits don't invalidate the
# slow whisperX + torch install.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# On Python 3.14 the install needs the whisperX torch override in
# pyproject.toml's [tool.uv] table, which uv reads from the current
# directory: keep this RUN in WORKDIR /opt/transcript-video.
RUN uv venv --python 3.14 /opt/transcript-video/.venv && \
    . /opt/transcript-video/.venv/bin/activate && \
    uv pip install -e ".[cuda]"

ENV PATH="/opt/transcript-video/.venv/bin:${PATH}"

# Sensible defaults for the runtime UX:
# - /data is where the user's audio/video lives (bind-mount target).
# - The HF cache is shared with the host so model downloads persist.
WORKDIR /data
VOLUME ["/data", "/root/.cache/huggingface"]

# The image's purpose is the transcription pipeline. `--help` is a safe
# no-op when no arguments are provided.
ENTRYPOINT ["transcript-from-video"]
CMD ["--help"]
