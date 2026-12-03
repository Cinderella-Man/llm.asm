// split_oracle.cpp - llama.cpp's layer split (src/llama-model.cpp, load_tensors, Miner Llama pascal-p106-v5), the
// reference for 00-engine/kernels/sm61/gp10x_split.asm. The split-point and assignment lines are llama.cpp's own (MIT);
// only the device lookup is replaced by the device index. Reads records from stdin: n_cards, n_layer, n_gpu_layers
// (u32 each), then n_cards float32 split values; writes n_layer + 1 int32 cards (-1 = the host) per record.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    uint32_t hdr[3];
    while (fread(hdr, 4, 3, stdin) == 3) {
        const size_t n = hdr[0];
        const int n_layer_all = (int) hdr[1], n_gpu_layers = (int) hdr[2];
        std::vector<float> tensor_split(n);
        if (fread(tensor_split.data(), 4, n, stdin) != n) return 2;
        std::vector<float> splits(n);
        std::copy(tensor_split.begin(), tensor_split.end(), splits.begin());
        float split_sum = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            split_sum += splits[i];
            splits[i] = split_sum;
        }
        for (size_t i = 0; i < n; ++i) {
            splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n;
        }
        const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
        const int act_gpu_layers = std::min(n_gpu_layers, n_layer_all + 1);
        for (int il = 0; il <= n_layer_all; ++il) {
            int32_t dev;
            if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
                dev = -1;
            } else {
                const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n, float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
                dev = layer_gpu < (int) n ? layer_gpu : (int) n - 1;   // llama.cpp would throw (devices.at); x < 1 never gets here
            }
            fwrite(&dev, 4, 1, stdout);
        }
    }
    return 0;
}
