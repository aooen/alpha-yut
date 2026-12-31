#pragma once
#include "search.hpp"
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>

namespace yut {
// Seed each game independently. Workers only write to their own result slot.
template <class Func> void parallel_games(int games, int threads, Func fn) {
    if (threads < 1 || threads > 128) throw invalid_argument("threads must be 1..128");
    std::atomic<int> next{0};
    std::mutex lock;
    std::exception_ptr error;
    auto job = [&] {
        try {
            for (;;) {
                int index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= games) break;
                fn(index);
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            next = games;
            error = std::current_exception();
        }
    };
    vector<std::thread> workers;
    try {
        for (int i = 1; i < std::min(games, threads); ++i) workers.emplace_back(job);
    } catch (...) {
        next = games;
        for (auto& t : workers) t.join();
        throw;
    }
    job();
    for (auto& t : workers) t.join();
    if (error) std::rethrow_exception(error);
}

struct Agent {
    Bot bot;
    const Net* net;
    int depth, bonus;
    Move choose(const Game& g, Random& rng) const {
        Legal list = g.legal();
        if (!list.n) throw std::logic_error("decision without legal moves");
        if (list.n == 1) return list[0];
        if (bot != Bot::MODEL) return baseline(g, list, bot, rng);
        return Search(*net, depth, bonus).choose(g, list);
    }
};

inline float seat0(const Net& net, const Game& g) {
    float v = net.value(g);
    return g.turn == 0 ? v : 1.f - v;
}

// A conditional mean-zero control variate for evaluating fixed positions.
// It affects neither the players' choices nor the sampled winner. Accumulate
// from side 0's perspective, including forced passes on a fresh backdo.
inline double throw_adjustment(const Net& net, const Game& g, int actual) {
    double average = 0, sampled = 0;
    for (int r = 0; r < 6; ++r) {
        Game next = g;
        next.roll_index(r);
        double prediction = seat0(net, next);
        average += weights[r] * prediction;
        if (actual == r) sampled = prediction;
    }
    return average / denom - sampled;
}

struct Probe {
    // Pick the turn before the game. Never condition on the future result.
    int turn, depth, bonus;
    int player = -1;
    double raw = -1, searched = -1;
};
struct Result {
    int won = 0, turns = 0, moves = 0, captures = 0;
    array<int, 6> throws{};
};
inline Result match(const Agent& a, const Agent& b, uint64_t seed, int seat, Game g = Game(),
                    Probe* probe = nullptr, double* adjustment = nullptr) {
    // Swapped pair gets the same stream per seat, not per agent.
    Random dice[2] = {Random(seed_for(seed, 0)), Random(seed_for(seed, 1))};
    Random picks[2] = {Random(seed_for(seed, 2)), Random(seed_for(seed, 3))};
    Result out;
    while (g.winner < 0) {
        int t = g.turn;
        if (probe && probe->player < 0 && out.turns == probe->turn) {
            probe->player = t;
            probe->raw = a.net->value(g);
            Search search(*a.net, probe->depth, probe->bonus);
            probe->searched = search.visit(g, probe->depth, probe->bonus, true);
        }
        if (g.rolling) {
            int r = dice[t].roll();
            if (adjustment) *adjustment += throw_adjustment(*a.net, g, r);
            ++out.throws[r];
            g.roll_index(r);
        } else {
            Move m = (t == seat ? a : b).choose(g, picks[t]);
            out.captures += g.play(m);
            ++out.moves;
        }
        if (t != g.turn || g.winner >= 0) ++out.turns;
        if (out.turns > 5000 || out.moves > 10000)
            throw std::runtime_error("unexpectedly long game (no result discarded)");
    }
    out.won = g.winner == seat;
    return out;
}

struct Sample {
    Game state;
    float target;
};
struct Transition {
    Game state;
    float prediction; // all intermediate calculations from seat 0's view
    float expected;
    bool explored;
};

inline void selfplay(vector<Sample>& samples, const Net& net, uint64_t seed, float epsilon,
                     float lambda, bool expected_rolls) {
    Random rng(seed);
    Game g;
    vector<Transition> trajectory;
    trajectory.reserve(144);
    float v = seat0(net, g);
    while (g.winner < 0) {
        if (trajectory.size() > 20000) throw std::runtime_error("self-play did not finish");
        Transition tr{g, v, 0.f, false};
        if (g.rolling) {
            const int r = rng.roll();
            if (expected_rolls) {
                double mean = 0;
                for (int k = 0; k < 6; ++k) {
                    Game child = g;
                    child.roll_index(k);
                    float estimate = seat0(net, child);
                    if (k == r) v = estimate;
                    mean += weights[k] * estimate;
                }
                tr.expected = float(mean / denom);
                g.roll_index(r);
            } else {
                g.roll_index(r);
                v = tr.expected = seat0(net, g);
            }
        } else {
            auto list = g.legal();
            if (!list.n) throw std::logic_error("unexpected empty hand");
            int pick = 0;
            array<float, 24> estimates;
            for (int i = 0; i < list.n; ++i) {
                Game child = g;
                child.play(list[i]);
                estimates[i] = seat0(net, child);
                if (g.turn == 0 ? estimates[i] > estimates[pick] : estimates[i] < estimates[pick])
                    pick = i;
            }
            tr.expected = estimates[pick];
            if (list.n > 1 && rng.unit() < epsilon) {
                int random = rng.below(list.n);
                tr.explored = pick != random;
                pick = random;
            }
            g.play(list[pick]);
            v = estimates[pick];
        }
        trajectory.push_back(tr);
    }
    // Forward-view TD(lambda), with the trace cut on exploratory actions.
    // For exact chance backups use E[V(child)] + lambda*(G - V(sampled)).
    // With sampled backups this reduces to (1-lambda)*V(child) + lambda*G.
    float target = float(g.winner == 0);
    float prediction = target;
    samples.reserve(trajectory.size());
    for (auto it = trajectory.rbegin(); it != trajectory.rend(); ++it) {
        target = it->expected + (it->explored ? 0.f : lambda) * (target - prediction);
        target = std::clamp(target, 0.f, 1.f);
        prediction = it->prediction;
        samples.push_back({it->state, it->state.turn == 0 ? target : 1.f - target});
    }
}
} // namespace yut
