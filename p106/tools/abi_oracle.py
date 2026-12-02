#!/usr/bin/env python3
"""Ask a C compiler and NVIDIA's published headers for the driver ABI values the engine hard-codes.

Every constant in 00-engine/kernels/sm86/dense/nvrm_consts.inc that describes the driver's user ABI (ioctl numbers,
class ids, control command ids, struct sizes and field offsets) is mapped below to the C expression that defines it in
open-gpu-kernel-modules. The script writes one C program, compiles it against a given tree of those headers and runs
it, so each value comes from NVIDIA's own definitions, not from reading them by eye.

  abi_oracle.py values  <ogkm-tree> <out.tsv>        one tree's values (name, value)
  abi_oracle.py compare <consts.inc[,override.inc]> <a.tsv> <b.tsv> [label_a label_b]
                                                       Markdown table: the engine's constants against tree a and b

The Pascal rows (classes and the USERD layout the P106 port needs) have no engine constant; they show what each tree
defines. Run it in the p106 build image (gcc comes with the CUDA devel image).
"""
import os
import re
import subprocess
import sys
import tempfile

IOWR = lambda nr, size: f"((3u<<30)|((unsigned)({size})<<16)|(0x46u<<8)|(unsigned)({nr}))"

# engine constant -> C expression. Order is the table's order.
ITEMS = [
    ("# ioctl request numbers", None),
    ("IOCTL_NV_CARD_INFO", IOWR("NV_ESC_CARD_INFO", "sizeof(nv_ioctl_card_info_t)*64")),
    ("IOCTL_NV_REGISTER_FD", IOWR("NV_ESC_REGISTER_FD", "sizeof(nv_ioctl_register_fd_t)")),
    ("IOCTL_NV_RM_FREE", IOWR("NV_ESC_RM_FREE", "sizeof(NVOS00_PARAMETERS)")),
    ("IOCTL_NV_RM_CONTROL", IOWR("NV_ESC_RM_CONTROL", "sizeof(NVOS54_PARAMETERS)")),
    ("IOCTL_NV_RM_ALLOC", IOWR("NV_ESC_RM_ALLOC", "sizeof(NVOS21_PARAMETERS)")),
    ("IOCTL_NV_RM_MAP_MEMORY", IOWR("NV_ESC_RM_MAP_MEMORY", "sizeof(nv_ioctl_nvos33_parameters_with_fd)")),
    ("IOCTL_NV_RM_MAP_MEMORY_DMA", IOWR("NV_ESC_RM_MAP_MEMORY_DMA", "sizeof(NVOS46_PARAMETERS)")),
    ("IOCTL_UVM_INITIALIZE", "UVM_INITIALIZE"),
    ("IOCTL_UVM_MM_INITIALIZE", "UVM_MM_INITIALIZE"),
    ("IOCTL_UVM_REGISTER_GPU", "UVM_REGISTER_GPU"),
    ("IOCTL_UVM_REGISTER_GPU_VASPACE", "UVM_REGISTER_GPU_VASPACE"),
    ("IOCTL_UVM_REGISTER_CHANNEL", "UVM_REGISTER_CHANNEL"),
    ("IOCTL_UVM_CREATE_EXTERNAL_RANGE", "UVM_CREATE_EXTERNAL_RANGE"),
    ("IOCTL_UVM_MAP_EXTERNAL_ALLOCATION", "UVM_MAP_EXTERNAL_ALLOCATION"),
    ("IOCTL_UVM_FREE", "UVM_FREE"),
    ("# class ids", None),
    ("NV01_ROOT_CLIENT", "NV01_ROOT_CLIENT"),
    ("NV01_DEVICE_0", "NV01_DEVICE_0"),
    ("NV20_SUBDEVICE_0", "NV20_SUBDEVICE_0"),
    ("NV01_MEMORY_VIRTUAL", "NV01_MEMORY_VIRTUAL"),
    ("NV01_MEMORY_LOCAL_USER", "NV01_MEMORY_LOCAL_USER"),
    ("NV01_MEMORY_SYSTEM", "NV01_MEMORY_SYSTEM"),
    ("FERMI_VASPACE_A", "FERMI_VASPACE_A"),
    ("FERMI_CONTEXT_SHARE_A", "FERMI_CONTEXT_SHARE_A"),
    ("KEPLER_CHANNEL_GROUP_A", "KEPLER_CHANNEL_GROUP_A"),
    ("TURING_USERMODE_A", "TURING_USERMODE_A"),
    ("AMPERE_CHANNEL_GPFIFO_A", "AMPERE_CHANNEL_GPFIFO_A"),
    ("AMPERE_COMPUTE_B", "AMPERE_COMPUTE_B"),
    ("AMPERE_DMA_COPY_B", "AMPERE_DMA_COPY_B"),
    ("PASCAL_CHANNEL_GPFIFO_A", "PASCAL_CHANNEL_GPFIFO_A"),
    ("(Pascal) PASCAL_COMPUTE_A", "PASCAL_COMPUTE_A"),
    ("PASCAL_COMPUTE_B", "PASCAL_COMPUTE_B"),
    ("(Pascal) PASCAL_DMA_COPY_A", "PASCAL_DMA_COPY_A"),
    ("PASCAL_DMA_COPY_B", "PASCAL_DMA_COPY_B"),
    ("(Volta) VOLTA_USERMODE_A", "VOLTA_USERMODE_A"),
    ("# control commands", None),
    ("NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2", "NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2"),
    ("NV2080_CTRL_CMD_GPU_GET_GID_INFO", "NV2080_CTRL_CMD_GPU_GET_GID_INFO"),
    ("NV2080_CTRL_CMD_PERF_BOOST", "NV2080_CTRL_CMD_PERF_BOOST"),
    ("NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE", "NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE"),
    ("NVA06C_CTRL_CMD_GPFIFO_SCHEDULE", "NVA06C_CTRL_CMD_GPFIFO_SCHEDULE"),
    ("NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN", "NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN"),
    ("NVA06F_CTRL_CMD_GPFIFO_SCHEDULE", "NVA06F_CTRL_CMD_GPFIFO_SCHEDULE"),
    ("NV2080_CTRL_CMD_GPU_GET_ENGINES_V2", "NV2080_CTRL_CMD_GPU_GET_ENGINES_V2"),
    ("NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2", "NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2"),
    ("# structs", None),
]

def fields(prefix, typ, pairs, size=None):
    if size:
        ITEMS.append((size, f"sizeof({typ})"))
    for name, field in pairs:
        ITEMS.append((f"{prefix}_{name}", f"__builtin_offsetof({typ}, {field})"))

fields("CARDINFO", "nv_ioctl_card_info_t", [("VALID", "valid"), ("PCI_DOMAIN", "pci_info.domain"),
       ("PCI_BUS", "pci_info.bus"), ("GPU_ID", "gpu_id"), ("FB_SIZE", "fb_size"), ("MINOR", "minor_number")],
       "CARDINFO_SIZE")
fields("NVOS21", "NVOS21_PARAMETERS", [("HROOT", "hRoot"), ("HPARENT", "hObjectParent"), ("HNEW", "hObjectNew"),
       ("HCLASS", "hClass"), ("PPARMS", "pAllocParms"), ("PARMSSIZE", "paramsSize"), ("STATUS", "status")],
       "NVOS21_SIZE")
fields("NVOS54", "NVOS54_PARAMETERS", [("HCLIENT", "hClient"), ("HOBJECT", "hObject"), ("CMD", "cmd"),
       ("FLAGS", "flags"), ("PARAMS", "params"), ("PARAMSSIZE", "paramsSize"), ("STATUS", "status")], "NVOS54_SIZE")
fields("NVOS33", "nv_ioctl_nvos33_parameters_with_fd", [("HCLIENT", "params.hClient"), ("HDEVICE", "params.hDevice"),
       ("HMEMORY", "params.hMemory"), ("OFFSET", "params.offset"), ("LENGTH", "params.length"),
       ("PLINEAR", "params.pLinearAddress"), ("STATUS", "params.status"), ("FLAGS", "params.flags"), ("FD", "fd")],
       "NVOS33FD_SIZE")
fields("NVOS46", "NVOS46_PARAMETERS", [("HCLIENT", "hClient"), ("HDEVICE", "hDevice"), ("HDMA", "hDma"),
       ("HMEMORY", "hMemory"), ("OFFSET", "offset"), ("LENGTH", "length"), ("FLAGS", "flags"),
       ("DMAOFFSET", "dmaOffset"), ("STATUS", "status")], "NVOS46_SIZE")
fields("NV0080", "NV0080_ALLOC_PARAMETERS", [("DEVICE_ID", "deviceId"), ("HCLIENT_SHARE", "hClientShare"),
       ("VA_MODE", "vaMode")], "NV0080_SIZE")
fields("NV2080", "NV2080_ALLOC_PARAMETERS", [], "NV2080_SIZE")
fields("NVMEMVIRT", "NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS", [("OFFSET", "offset"), ("LIMIT", "limit"),
       ("HVASPACE", "hVASpace")], "NVMEMVIRT_SIZE")
fields("NVVASPACE", "NV_VASPACE_ALLOCATION_PARAMETERS", [("INDEX", "index"), ("FLAGS", "flags"),
       ("VASIZE", "vaSize"), ("VABASE", "vaBase")], "NVVASPACE_SIZE")
fields("NVMEMALLOC", "NV_MEMORY_ALLOCATION_PARAMS", [("OWNER", "owner"), ("TYPE", "type"), ("FLAGS", "flags"),
       ("ATTR", "attr"), ("ATTR2", "attr2"), ("FORMAT", "format"), ("MEMSIZE", "size"), ("ALIGN", "alignment"),
       ("OFFSET", "offset"), ("LIMIT", "limit")], "NVMEMALLOC_SIZE")
fields("NVCHGRP", "NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS", [("ENGINETYPE", "engineType")], "NVCHGRP_SIZE")
fields("NVCTXSHARE", "NV_CTXSHARE_ALLOCATION_PARAMETERS", [("HVASPACE", "hVASpace"), ("FLAGS", "flags")],
       "NVCTXSHARE_SIZE")
fields("NVCHAN", "NV_CHANNEL_ALLOC_PARAMS", [("HOBJ_ERR", "hObjectError"), ("HOBJ_BUF", "hObjectBuffer"),
       ("GPFIFO_OFF", "gpFifoOffset"), ("GPFIFO_ENT", "gpFifoEntries"), ("FLAGS", "flags"),
       ("HCTXSHARE", "hContextShare"), ("HVASPACE", "hVASpace"), ("HUSERD_MEM", "hUserdMemory"),
       ("USERD_OFF", "userdOffset"), ("ENGINETYPE", "engineType")], "NVCHAN_SIZE")
fields("CTRL_IDINFO", "NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS", [("GPUID", "gpuId"),
       ("DEVINST", "deviceInstance")], "CTRL_IDINFO_SIZE")
fields("CTRL_GID", "NV2080_CTRL_GPU_GET_GID_INFO_PARAMS", [("INDEX", "index"), ("FLAGS", "flags"),
       ("LENGTH", "length"), ("DATA", "data")], "CTRL_GID_SIZE")
fields("CTRL_BOOST", "NV2080_CTRL_PERF_BOOST_PARAMS", [("FLAGS", "flags"), ("DURATION", "duration")],
       "CTRL_BOOST_SIZE")
ITEMS.append(("CTRL_SCHED_ACTUAL_SIZE", "sizeof(NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS)"))
ITEMS.append(("CTRL_TOKEN_SIZE", "sizeof(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS)"))
ITEMS.append(("USERD_GPGET", "__builtin_offsetof(Nvc56fControl, GPGet)"))
ITEMS.append(("USERD_GPPUT", "__builtin_offsetof(Nvc56fControl, GPPut)"))
ITEMS.append(("USERD_C06F_GPGET", "__builtin_offsetof(Nvc06fControl, GPGet)"))
ITEMS.append(("USERD_C06F_GPPUT", "__builtin_offsetof(Nvc06fControl, GPPut)"))
ITEMS += [
    ("# UVM parameter structs", None),
    ("UVM_INIT_SIZE", "sizeof(UVM_INITIALIZE_PARAMS)"),
    ("UVM_INIT_FLAGS", "__builtin_offsetof(UVM_INITIALIZE_PARAMS, flags)"),
    ("UVM_INIT_STATUS", "__builtin_offsetof(UVM_INITIALIZE_PARAMS, rmStatus)"),
    ("UVM_MM_INIT_SIZE", "sizeof(UVM_MM_INITIALIZE_PARAMS)"),
    ("UVM_MM_INIT_FD", "__builtin_offsetof(UVM_MM_INITIALIZE_PARAMS, uvmFd)"),
    ("UVM_MM_INIT_STATUS", "__builtin_offsetof(UVM_MM_INITIALIZE_PARAMS, rmStatus)"),
    ("UVM_REGGPU_SIZE", "sizeof(UVM_REGISTER_GPU_PARAMS)"),
    ("UVM_REGGPU_UUID", "__builtin_offsetof(UVM_REGISTER_GPU_PARAMS, gpu_uuid)"),
    ("UVM_REGGPU_RMFD", "__builtin_offsetof(UVM_REGISTER_GPU_PARAMS, rmCtrlFd)"),
    ("UVM_REGGPU_STATUS", "__builtin_offsetof(UVM_REGISTER_GPU_PARAMS, rmStatus)"),
    ("UVM_REGVA_SIZE", "sizeof(UVM_REGISTER_GPU_VASPACE_PARAMS)"),
    ("UVM_REGVA_UUID", "__builtin_offsetof(UVM_REGISTER_GPU_VASPACE_PARAMS, gpuUuid)"),
    ("UVM_REGVA_RMFD", "__builtin_offsetof(UVM_REGISTER_GPU_VASPACE_PARAMS, rmCtrlFd)"),
    ("UVM_REGVA_HCLIENT", "__builtin_offsetof(UVM_REGISTER_GPU_VASPACE_PARAMS, hClient)"),
    ("UVM_REGVA_HVASPACE", "__builtin_offsetof(UVM_REGISTER_GPU_VASPACE_PARAMS, hVaSpace)"),
    ("UVM_REGVA_STATUS", "__builtin_offsetof(UVM_REGISTER_GPU_VASPACE_PARAMS, rmStatus)"),
    ("UVM_REGCH_SIZE", "sizeof(UVM_REGISTER_CHANNEL_PARAMS)"),
    ("UVM_REGCH_UUID", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, gpuUuid)"),
    ("UVM_REGCH_RMFD", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, rmCtrlFd)"),
    ("UVM_REGCH_HCLIENT", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, hClient)"),
    ("UVM_REGCH_HCHAN", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, hChannel)"),
    ("UVM_REGCH_BASE", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, base)"),
    ("UVM_REGCH_LENGTH", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, length)"),
    ("UVM_REGCH_STATUS", "__builtin_offsetof(UVM_REGISTER_CHANNEL_PARAMS, rmStatus)"),
    ("UVM_EXTRANGE_SIZE", "sizeof(UVM_CREATE_EXTERNAL_RANGE_PARAMS)"),
    ("UVM_EXTRANGE_BASE", "__builtin_offsetof(UVM_CREATE_EXTERNAL_RANGE_PARAMS, base)"),
    ("UVM_EXTRANGE_LENGTH", "__builtin_offsetof(UVM_CREATE_EXTERNAL_RANGE_PARAMS, length)"),
    ("UVM_EXTRANGE_STATUS", "__builtin_offsetof(UVM_CREATE_EXTERNAL_RANGE_PARAMS, rmStatus)"),
    ("UVM_MAPEXT_SIZE", "sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS)"),
    ("UVM_MAPEXT_BASE", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, base)"),
    ("UVM_MAPEXT_LENGTH", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, length)"),
    ("UVM_MAPEXT_OFFSET", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, offset)"),
    ("UVM_MAPEXT_ATTRS", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, perGpuAttributes)"),
    ("UVM_MAPEXT_ATTR_MTYPE", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, perGpuAttributes[0].gpuMappingType)"),
    ("UVM_MAPEXT_ATTR_CNT", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, gpuAttributesCount)"),
    ("UVM_MAPEXT_RMFD", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, rmCtrlFd)"),
    ("UVM_MAPEXT_HCLIENT", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, hClient)"),
    ("UVM_MAPEXT_HMEMORY", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, hMemory)"),
    ("UVM_MAPEXT_STATUS", "__builtin_offsetof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, rmStatus)"),
]

HEADERS = """
#include <stdio.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv-ioctl-numbers.h"
#include "nv_escape.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "nvos.h"
#include "class/cl0000.h"
#include "class/cl0070.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl003e.h"
#include "class/cl0040.h"
#include "class/cl90f1.h"
#include "class/cl9067.h"
#include "class/cla06c.h"
#include "class/clc06f.h"
#include "class/clc0b5.h"
#include "class/clc1b5.h"
#include "class/clc0c0.h"
#include "class/clc1c0.h"
#include "class/clc361.h"
#include "class/clc461.h"
#include "class/clc56f.h"
#include "class/clc7b5.h"
#include "class/clc7c0.h"
#include "alloc/alloc_channel.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080perf.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrla06f/ctrla06fgpfifo.h"
#include "ctrl/ctrlc36f.h"
#include "uvm_ioctl.h"
#include "uvm_linux_ioctl.h"
"""


def values(tree, out):
    flags = ["-w", "-include", os.path.join(tree, "src/common/sdk/nvidia/inc/cpuopsys.h")]
    for d in ["src/common/sdk/nvidia/inc", "kernel-open/common/inc", "kernel-open/nvidia-uvm",
              "src/nvidia/arch/nvalloc/unix/include", "src/common/inc"]:
        flags.append("-I" + os.path.join(tree, d))
    body = ["int main(void) {"]
    for name, expr in ITEMS:
        if expr is None:
            continue
        body.append(f'  printf("%s\\t%llu\\n", "{name}", (unsigned long long)({expr}));')
    body.append("  return 0;\n}")
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "abi.c"), os.path.join(tmp, "abi")
        with open(src, "w") as f:
            f.write(HEADERS + "\n".join(body) + "\n")
        subprocess.run(["gcc", *flags, "-o", exe, src], check=True)
        text = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    with open(out, "w") as f:
        f.write(text)


def load(path):
    return dict(line.split("\t") for line in open(path).read().splitlines())


def compare(consts_path, a_path, b_path, labels=("610.43.02", "580.178.04")):
    consts = {}
    for path in consts_path.split(","):          # later files override earlier ones, as %undef/%define do
        for line in open(path):
            m = re.match(r"%define\s+(\w+)\s+(0x[0-9a-fA-F]+|\d+)", line)
            if m:
                consts[m[1]] = int(m[2], 0)
    a, b = load(a_path), load(b_path)
    rows = [f"| Constant | Engine (`nvrm_consts.inc`) | {labels[0]} | {labels[1]} | Engine = {labels[0]} | {labels[0]} = {labels[1]} |",
            "|---|---:|---:|---:|---|---|"]
    mism_engine, mism_tree = [], []
    for name, expr in ITEMS:
        if expr is None:
            rows.append(f"| **{name[2:]}** | | | | | |")
            continue
        va, vb = int(a[name]), int(b[name])
        ve = consts.get(name)
        layout = expr.startswith(("sizeof", "__builtin_offsetof"))
        fmt = str if layout else (lambda v: f"0x{v:x}")
        ok_e = "—" if ve is None else ("yes" if ve == va else "**NO**")
        ok_t = "yes" if va == vb else "**NO**"
        if ve is not None and ve != va:
            mism_engine.append(name)
        if va != vb:
            mism_tree.append(name)
        rows.append(f"| `{name}` | {'' if ve is None else fmt(ve)} | {fmt(va)} | {fmt(vb)} | {ok_e} | {ok_t} |")
    rows.append("")
    rows.append(f"Engine constants that differ from {labels[0]}: {', '.join(mism_engine) or 'none'}.")
    rows.append(f"Values that differ between {labels[0]} and {labels[1]}: {', '.join(mism_tree) or 'none'}.")
    print("\n".join(rows))
    return 0 if not mism_engine else 1


if __name__ == "__main__":
    if sys.argv[1] == "values":
        values(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3], sys.argv[4], *([sys.argv[5:7]] if len(sys.argv) > 6 else [])))
