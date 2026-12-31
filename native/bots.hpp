#pragma once
#include "network.hpp"

namespace yut {
// Separate deterministic streams for the two seats' throws and bot choices.
// Bounded sampling rejects the incomplete interval before taking a modulus.
struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int below(int n) {
        uint64_t k = uint64_t(n);
        uint64_t x = next();
        while (x < (uint64_t(0) - k) % k) x = next();
        return int(x % k);
    }
    int roll() { return bucket_index(below(denom)); }
    double unit() { return double(next() >> 11) * 0x1.0p-53; }
};
inline uint64_t seed_for(uint64_t seed, uint64_t game) {
    return Random(seed + 0x9e3779b97f4a7c15ULL * game).next();
}

// Rival can pick any of its groups on the next single throw. Overlapping
// attacks count only once for each target and roll.
inline double danger(const Side& enemy, int target) {
    int hits = 0;
    for (int src : enemy) {
        if (src == DONE) continue;
        hits |= attacks[square(src)][target] & ~1;
        if (src && square(paths[src][0]) == target) hits |= 1;
    }
    int sum = 0;
    for (int r = 0; r < 6; ++r)
        if (hits & (1 << r)) sum += weights[r];
    return double(sum) / denom;
}
inline double exposure(const Side& me, const Side& enemy) {
    double cost = 0;
    for (int i = 0; i < 4;) {
        int c = me[i], n = 1;
        while (++i < 4 && me[i] == c) ++n;
        if (!c || c == DONE) continue;
        int p = square(c);
        cost += danger(enemy, p) * (6 + n * (progress(p) + corner(p)));
    }
    return cost;
}
inline double heuristic(const Game& g, Move m, bool risk) {
    const auto& me = g.sides[g.turn];
    const int src = m.src;
    const int n = src == HOME ? 1 : count_at(me, src);
    const int dst = square(paths[code_at(me, src)][m.r]);
    const int joined = dst == DONE ? 0 : count_at(me, dst);
    Game child = g;
    const int caught = child.play(m);
    if (child.winner >= 0) return 1e6;
    double score = n * (progress(dst) - progress(src) + corner(dst));
    if (caught) score += 25 + caught * (6 + progress(dst));
    if (dst == DONE) score += 12 * n;
    if (joined) score += 5 + 2 * joined;
    if (risk) score -= exposure(child.sides[g.turn], child.sides[g.turn ^ 1]);
    return score;
}
enum class Bot { RANDOM, GREEDY, RISK, MODEL };
inline Move baseline(const Game& g, const Legal& list, Bot bot, Random& rng) {
    if (bot == Bot::RANDOM) return list[rng.below(list.n)];
    double best = -1e9;
    Move pick = list[0];
    int ties = 0;
    for (auto m : list) {
        double value = heuristic(g, m, bot == Bot::RISK);
        if (value > best + 1e-9) {
            best = value;
            ties = 1;
            pick = m;
        } else if (std::abs(value - best) <= 1e-9 && !rng.below(++ties))
            pick = m;
    }
    return pick;
}
} // namespace yut
