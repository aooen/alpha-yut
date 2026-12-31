#pragma once
#include "rules.hpp"
#include <cmath>

namespace yut {
// A positional yardstick, also used in the two transparent hand-coded bots.
// Unplayed corners have a shortcut premium only if the piece stops there.
constexpr int progress(int pos) {
    constexpr int p[] = {10, 11, 12, 13, 14, 15, 16, 18, 19, 21};
    return pos <= 20 ? pos : p[pos - 21];
}
constexpr int corner(int pos) { return pos == 5 ? 4 : pos == 10 || pos == CENTER ? 5 : 0; }

constexpr auto attack_table() {
    array<array<uint8_t, 31>, 31> out{};
    for (int s = 0; s < DONE; ++s) {
        for (int r = (s == HOME); r < 6; ++r) {
            int to = square(paths[s][r]);
            if (to != DONE) out[s][to] |= (1 << r);
        }
    }
    return out;
}
inline constexpr auto attacks = attack_table();

inline void group_masks(const Side& a, const Side& b, int& single, int& pair, int& triple) {
    // List the rolls that let a take at least one group of size >= 1, 2, 3.
    // Public origin squares alone are insufficient for a backward move.
    single = pair = triple = 0;
    for (int i = 0; i < 4;) {
        int dest = b[i], n = 1;
        while (++i < 4 && b[i] == dest) ++n;
        if (!dest || dest == DONE) continue;
        int mask = 0, prev = -1;
        for (int src : a) {
            if (src == prev || src == DONE) continue;
            prev = src;
            int f = attacks[square(src)][square(dest)] & ~1;
            mask |= f | int(src != HOME && square(paths[src][0]) == square(dest));
        }
        single |= mask;
        if (n >= 2) pair |= mask;
        if (n >= 3) triple |= mask;
    }
}

constexpr int SIDE = 176, INPUTS = 384, H1 = 96, H2 = 32;
struct Features {
    // Sparse binary input. No dependence on the order of the four horses.
    array<uint16_t, INPUTS> ids;
    int n = 0;
    void set(int i) { ids[n++] = uint16_t(i); }
    void unary(int base, int x, int max) {
        for (int i = 0; i < std::min(x, max); ++i) set(base + i);
    }
    void encode_side(const Side& a, const Side& b, int base) {
        int groups = 0, largest = 1, distance = 0;
        for (int i = 0; i < 4;) {
            int c = a[i], s = square(c), size = 1;
            while (++i < 4 && a[i] == c) ++size;
            unary(base + 4 * s, size, 4);
            if (c > DONE) set(base + 124 + (c - 31));
            if (s == HOME)
                distance += 21 * size;
            else if (s != DONE) {
                ++groups;
                largest = std::max(largest, size);
                distance += 21 - progress(s) - corner(s);
            }
        }
        unary(base + 135, groups, 4);
        int masks[3];
        group_masks(a, b, masks[0], masks[1], masks[2]);
        for (int j = 0; j < 3; ++j) {
            for (int bits = masks[j], r = 0; bits; bits >>= 1, ++r)
                if (bits & 1) set(base + 139 + 6 * j + r);
        }
        unary(base + 157, largest - 1, 3);
        unary(base + 160, (distance + 2) / 5, 16);
    }
    explicit Features(const Game& g) {
        encode_side(g.sides[g.turn], g.sides[g.turn ^ 1], 0);
        encode_side(g.sides[g.turn ^ 1], g.sides[g.turn], SIDE);
        for (int r = 0; r < 6; ++r) unary(352 + 4 * r, g.hand[r], 4);
        unary(376, g.held(), 6);
        if (g.rolling) set(382);
        if (g.turn) set(383);
    }
    void dense(uint8_t* row) const {
        std::fill_n(row, INPUTS, 0);
        for (int k = 0; k < n; ++k) row[ids[k]] = 1;
    }
};

// Transposed PyTorch weights. Batch size 1 in the game tree benefits from
// adding just the active input rows and keeping the small MLP in L1/L2.
struct Net {
    alignas(64) float w1[INPUTS][H1], b1[H1];
    alignas(64) float w2[H1][H2], b2[H2];
    alignas(64) float w3[H2], b3;

    float forward(const Features& x) const {
        alignas(64) float a[H1], b[H2];
        std::copy_n(b1, H1, a);
        for (int k = 0; k < x.n; ++k) {
            const auto& row = w1[x.ids[k]];
            for (int i = 0; i < H1; ++i) a[i] += row[i];
        }
        std::copy_n(b2, H2, b);
        for (int i = 0; i < H1; ++i) {
            const float v = std::max(a[i], 0.f);
            for (int j = 0; j < H2; ++j) b[j] += v * w2[i][j];
        }
        float z = b3;
        for (int j = 0; j < H2; ++j) z += w3[j] * std::max(b[j], 0.f);
        return 1.f / (1.f + std::exp(-z));
    }
    float value(const Game& g) const {
        if (g.winner >= 0) return g.winner == g.turn ? 1.f : 0.f;
        return forward(Features(g));
    }
};
} // namespace yut
