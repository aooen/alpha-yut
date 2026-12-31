#pragma once
#include "bots.hpp"
#include <tuple>
#include <unordered_map>

namespace yut {
struct Key {
    uint64_t pieces;
    uint32_t info;
    bool operator==(const Key& b) const { return pieces == b.pieces && info == b.info; }
    std::size_t operator()(const Key& a) const {
        return std::hash<uint64_t>{}(a.pieces ^ (a.info * 0x9e3779b97f4a7c15ULL));
    }
};

struct Search {
    const Net& net;
    int depth, bonus;
    uint64_t leaves = 0, hits = 0;
    std::unordered_map<Key, double, Key> memo;

    Search(const Net& model, int turns, int extra) : net(model), depth(turns), bonus(extra) {
        if (turns < 0 || turns > 2 || extra < 0 || extra > 3)
            throw invalid_argument("depth 0..2, bonus 0..3");
    }
    double leaf(const Game& g) {
        ++leaves;
        return std::clamp(double(net.value(g)), 1e-7, 1.0 - 1e-7);
    }
    // V is always relative to the player to act. Flip only at a turn change.
    double child_value(const Game& child, int parent, int d, int b) {
        if (child.winner >= 0) return double(child.winner == parent);
        if (child.turn == parent) return visit(child, d, b, false);
        return 1.0 - visit(child, d - 1, b, true);
    }
    double action(const Game& g, Move m, int d, int b) {
        Game child = g;
        child.play(m);
        return child_value(child, g.turn, d, b);
    }
    double visit(const Game& g, int d, int b, bool fresh) {
        if (g.winner >= 0) return double(g.turn == g.winner);
        // Depth counts turns. Only the first roll of a new turn is free.
        // All combinations of held moves are considered up to four tokens.
        if (d <= 0 || (g.rolling && !fresh && b == 0) || g.held() > 4) return leaf(g);
        Key key{};
        const bool save = g.held() > 1 || d > 1 || b >= 2;
        if (save) {
            for (auto& side : g.sides)
                for (int c : side) key.pieces = (key.pieces << 6) | c;
            key.info = (((((d * 4 + b) * 2 + fresh) * 2 + g.rolling) * 2) + g.turn);
            for (int count : g.hand) key.info = (key.info << 3) | count;
            auto it = memo.find(key);
            if (it != memo.end()) {
                ++hits;
                return it->second;
            }
        }
        double value = 0;
        if (g.rolling) {
            for (int r = 0; r < 6; ++r) {
                Game next = g;
                next.roll_index(r);
                value += weights[r] * child_value(next, g.turn, d, b - int(!fresh));
            }
            value /= denom;
        } else {
            for (Move m : g.legal()) {
                value = std::max(value, action(g, m, d, b));
                if (value == 1.0) break;
            }
        }
        if (save) memo.emplace(key, value);
        return value;
    }
    Move choose(const Game& g, const Legal& list) {
        double best = -1;
        Move pick = list[0];
        for (auto m : list) {
            double q = action(g, m, depth, bonus);
            if (q > best) {
                best = q;
                pick = m;
            }
            if (q == 1) break;
        }
        return pick;
    }
};
} // namespace yut
