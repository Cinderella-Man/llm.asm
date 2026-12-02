# Build and check image for the P106 (Pascal, sm_61) port of llm.asm.
#
# Everything that builds or checks the port runs in this image on an x86-64 Linux host with Docker; nothing here needs
# a GPU. CUDA 12.9 is the last toolkit with Pascal: its nvdisasm, cuobjdump and ptxas are used only as oracles (to read
# and check sm_61 machine code), never to build the engine. qemu-user runs the engine's CPU code with the P106 rig's
# CPU features (no AVX, AVX2, FMA, F16C, BMI1, BMI2) to catch any instruction the rig's Celeron lacks.
FROM nvidia/cuda:12.9.2-devel-ubuntu24.04

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      nasm binutils make python3 python3-numpy qemu-user git ca-certificates file xxd curl \
 && rm -rf /var/lib/apt/lists/*

# The CPU the P106 rig has (Kaby Lake Celeron 3865U): use as  qemu-x86_64 -cpu "$RIG_CPU" ./binary
ENV RIG_CPU="Skylake-Client-v1,-avx,-avx2,-fma,-f16c,-bmi1,-bmi2,-avx512f,-hle,-rtm,-mpx"

WORKDIR /src
