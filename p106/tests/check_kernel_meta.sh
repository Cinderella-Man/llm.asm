#!/usr/bin/env bash
# Every kernel's launch needs, read from Miner Llama's sm_61 cubins by p106/tools/sm61/kernel_meta.py, against
# cuobjdump's (-res-usage, -elf) and nvdisasm's barrier instructions. In the build image:
#   CUBINS=<folder of the carved sm_61 cubins (p106/docs/sm61_import.md)> p106/tests/check_kernel_meta.sh
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
CUBINS=${CUBINS:?set CUBINS to the folder of carved sm_61 cubins}
python3 -I p106/tools/sm61/kernel_meta.py check "$CUBINS"/*.cubin
