#pragma once
#include "network.hpp"
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace yut::coach {

// The portable file stores PyTorch matrices in output-major order. The sparse
// evaluator needs input-major rows. Never deserialize the padded Net directly.
inline void read_model(const std::string& path, Net& net) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "alpha-yut needs IEEE 754 binary32 floats");
    constexpr size_t parameters = INPUTS * H1 + H1 + H1 * H2 + H2 + H2 + 1;
    std::ifstream input(path, std::ios::binary);
    if (!input) throw invalid_argument("Cannot open model " + path + ". Check --model.");
    vector<uint8_t> bytes(32 + parameters * 4);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
        input.peek() != std::char_traits<char>::eof())
        throw invalid_argument("Invalid model length");

    // Explicitly decode little-endian values even on a big-endian host.
    auto u32 = [&](size_t i) {
        return uint32_t(bytes[i]) | (uint32_t(bytes[i + 1]) << 8) | (uint32_t(bytes[i + 2]) << 16) |
               (uint32_t(bytes[i + 3]) << 24);
    };
    if (std::memcmp(bytes.data(), "ALPHAYUT", 8) || u32(8) != 1 || u32(12) != INPUTS ||
        u32(16) != H1 || u32(20) != H2)
        throw invalid_argument("Unsupported model header or layer dimensions");

    size_t cursor = 32; // bytes 24..31 are the training game count
    auto number = [&] {
        const uint32_t bits = u32(cursor);
        cursor += 4;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        if (!std::isfinite(f)) throw invalid_argument("Nonfinite model parameter");
        return f;
    };
    for (int j = 0; j < H1; ++j)
        for (int i = 0; i < INPUTS; ++i) net.w1[i][j] = number();
    for (auto& v : net.b1) v = number();
    for (int j = 0; j < H2; ++j)
        for (int i = 0; i < H1; ++i) net.w2[i][j] = number();
    for (auto& v : net.b2) v = number();
    for (auto& v : net.w3) v = number();
    net.b3 = number();
}
} // namespace yut::coach
