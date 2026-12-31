#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace yut {
using std::array;
using std::invalid_argument;
using std::vector;
using Side = array<uint8_t, 4>;

// The first stick is marked. Rolls only use their step values at the public API.
constexpr array<int, 6> steps = {-1, 1, 2, 3, 4, 5};
constexpr array<int, 6> weights = {24, 72, 216, 216, 81, 16};
constexpr int denom = 625;
inline int index_of(int roll) {
    if (roll == -1) return 0;
    if (roll >= 1 && roll <= 5) return roll;
    throw invalid_argument("roll must be one of -1, 1, 2, 3, 4, 5");
}
inline int bucket_index(int k) {
    if (k < 0 || k >= denom) throw invalid_argument("bucket must be in 0..624");
    for (int r = 0; r < 6; ++r)
        if ((k -= weights[r]) < 0) return r;
    throw std::logic_error("invalid distribution");
}

// 0..30 use the public board IDs. Extra codes distinguish histories that give
// a different predecessor on a future backdo. Occupancy always uses square().
enum : int {
    HOME = 0,
    EXIT = 20,
    A1 = 21,
    A2,
    CENTER,
    B1,
    B2,
    C1,
    C2,
    D1,
    D2,
    DONE,
    CENTER_C = 31,
    D1_A,
    D2_A,
    EXIT_D,
    EXIT_D_A,
    FIFTEEN_B,
    EXIT_B = 41,
    NCODES = 42
};
constexpr int square(int c) {
    if (c <= DONE) return c;
    if (c >= FIFTEEN_B) return 15 + (c - FIFTEEN_B);
    return c == CENTER_C ? CENTER : c == D1_A ? D1 : c == D2_A ? D2 : EXIT;
}

constexpr int forward(int c, bool first) {
    if (c == DONE || square(c) == EXIT) return DONE;
    if (c == 5 && first) return A1;
    if (c == 10 && first) return C1;
    if (c == CENTER) return first ? D1_A : B1;
    if (c == CENTER_C) return D1;
    if (c == C2) return CENTER_C;
    if (c == B2) return FIFTEEN_B;
    if (c == D2) return EXIT_D;
    if (c == D2_A) return EXIT_D_A;
    return c + 1;
}
constexpr int backward(int c) {
    switch (c) {
    case 1:
        return EXIT;
    case A1:
        return 5;
    case B1:
        return CENTER;
    case C1:
        return 10;
    case CENTER_C:
        return C2;
    case D1:
        return CENTER_C;
    case D1_A:
        return CENTER;
    case EXIT_D:
        return D2;
    case EXIT_D_A:
        return D2_A;
    case FIFTEEN_B:
        return B2;
    default:
        return c - 1;
    }
}
constexpr auto make_paths() {
    array<array<uint8_t, 6>, NCODES> paths{};
    for (int c = 0; c < NCODES; ++c) {
        paths[c][0] = c > 0 && c != DONE ? backward(c) : c;
        int p = c;
        for (int r = 1; r <= 5; ++r) {
            p = forward(p, r == 1);
            paths[c][r] = p;
        }
    }
    return paths;
}
inline constexpr auto paths = make_paths();
inline int advance(int c, int roll) {
    int r = index_of(roll);
    if (c < 0 || c >= NCODES || c == DONE || (!c && !r))
        throw invalid_argument("cannot move this piece");
    return paths[c][r];
}

struct Move {
    int src, r; // physical square and roll index
    bool operator==(const Move& m) const { return src == m.src && r == m.r; }
};
struct Legal {
    array<Move, 24> moves;
    int n = 0;
    const Move* begin() const { return moves.data(); }
    const Move* end() const { return moves.data() + n; }
    Move operator[](int i) const { return moves[i]; }
};

inline int count_at(const Side& s, int pos) {
    int n = 0;
    for (auto c : s) n += square(c) == pos;
    return n;
}
inline bool on_board(const Side& s) {
    for (auto c : s)
        if (c && c != DONE) return true;
    return false;
}
inline int code_at(const Side& s, int pos) {
    for (auto c : s)
        if (square(c) == pos) return c;
    return -1;
}
inline void sort_side(Side& s) {
    // Fixed sorting network for four pieces in the self-play loop.
    auto order = [](uint8_t& a, uint8_t& b) {
        if (a > b) std::swap(a, b);
    };
    order(s[0], s[1]);
    order(s[2], s[3]);
    order(s[0], s[2]);
    order(s[1], s[3]);
    order(s[1], s[2]);
}

struct Game {
    array<Side, 2> sides{};
    array<int, 6> hand{};
    int turn = 0, winner = -1;
    bool rolling = true;

    int held() const {
        int n = 0;
        for (int x : hand) n += x;
        return n;
    }
    Legal legal() const {
        Legal list;
        if (rolling || winner >= 0) return list;
        int prev = -1;
        for (int c : sides[turn]) {
            if (c == prev || c == DONE) continue;
            prev = c;
            for (int r = (c == HOME); r < 6; ++r)
                if (hand[r]) list.moves[list.n++] = {square(c), r};
        }
        return list;
    }
    void pass() {
        hand.fill(0);
        turn ^= 1;
        rolling = true;
    }
    void settle() {
        if (rolling || winner >= 0) return;
        if (held() == 0 || (held() == hand[0] && !on_board(sides[turn]))) pass();
    }
    void roll_index(int r) {
        // A fresh backdo with no piece on the board forfeits the entire turn.
        if (!r && !on_board(sides[turn])) {
            pass();
            return;
        }
        ++hand[r];
        rolling = r >= 4;
    }
    int play(Move m) {
        // Caller must choose an element of legal(). Public wrappers check this.
        Side& me = sides[turn];
        Side& other = sides[turn ^ 1];
        int code = code_at(me, m.src);
        int dst = paths[code][m.r], pos = square(dst);
        --hand[m.r];
        for (auto& c : me) {
            if (c != code) continue;
            c = dst;
            if (code == HOME) break;
        }
        int caught = 0;
        if (pos != DONE) {
            // A merged group keeps the incoming group's route.
            for (auto& c : me)
                if (square(c) == pos) c = dst;
            for (auto& c : other)
                if (square(c) == pos) {
                    c = HOME;
                    ++caught;
                }
            if (caught) sort_side(other);
        } else if (count_at(me, DONE) == 4) {
            winner = turn;
            hand.fill(0);
            rolling = false;
            return 0;
        }
        sort_side(me);
        rolling = caught > 0;
        settle();
        return caught;
    }
};

inline Game make_game(const array<array<int, 4>, 2>& pieces, int turn, const vector<int>& rolls,
                      bool rolling) {
    if (turn != 0 && turn != 1) throw invalid_argument("turn must be 0 or 1");
    Game g;
    g.turn = turn;
    g.rolling = rolling;
    array<int, 31> taken{};
    taken.fill(-1);
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 4; ++i) {
            int c = pieces[t][i];
            if (c < 0 || c >= NCODES) throw invalid_argument("invalid piece code");
            int p = square(c);
            if (p != HOME && p != DONE) {
                int tag = t * NCODES + c;
                if (taken[p] != -1 && taken[p] != tag)
                    throw invalid_argument("opponents or conflicting routes share a square");
                taken[p] = tag;
            }
            g.sides[t][i] = c;
        }
        sort_side(g.sides[t]);
        if (count_at(g.sides[t], DONE) == 4) {
            if (g.winner >= 0) throw invalid_argument("both sides cannot have won");
            g.winner = t;
        }
    }
    for (int roll : rolls) ++g.hand[index_of(roll)];
    if (g.winner >= 0) {
        if (g.held()) throw invalid_argument("finished game cannot have moves");
        g.rolling = false;
    } else if (!rolling && !g.held()) {
        throw invalid_argument("missing moves for a decision");
    }
    g.settle();
    return g;
}
} // namespace yut
