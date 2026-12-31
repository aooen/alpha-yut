#pragma once
#include "simulation.hpp"
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace yut {
namespace py = pybind11;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

inline std::unique_ptr<Net> read_net(const vector<FloatArray>& arrays) {
    if (arrays.size() != 6) throw invalid_argument("expected six weight arrays");
    auto net = std::make_unique<Net>();
    auto matrix = [&](int i, int rows, int cols, auto& dest) {
        const auto& a = arrays[i];
        if (a.ndim() != 2 || a.shape(0) != rows || a.shape(1) != cols)
            throw invalid_argument("wrong matrix dimensions");
        for (int j = 0; j < rows; ++j)
            for (int k = 0; k < cols; ++k) dest[k][j] = *a.data(j, k);
    };
    auto bias = [&](int i, int n, float* dest) {
        const auto& a = arrays[i];
        if (a.size() != n) throw invalid_argument("wrong weight count");
        std::copy_n(a.data(), n, dest);
    };
    for (const auto& a : arrays) {
        if (!std::all_of(a.data(), a.data() + a.size(), [](float f) { return std::isfinite(f); }))
            throw invalid_argument("nonfinite model weights");
    }
    matrix(0, H1, INPUTS, net->w1);
    bias(1, H1, net->b1);
    matrix(2, H2, H1, net->w2);
    bias(3, H2, net->b2);
    bias(4, H2, net->w3);
    bias(5, 1, &net->b3);
    return net;
}

inline Bot parse_bot(const std::string& name) {
    if (name == "random") return Bot::RANDOM;
    if (name == "greedy") return Bot::GREEDY;
    if (name == "risk") return Bot::RISK;
    if (name == "model") return Bot::MODEL;
    throw invalid_argument("unknown bot " + name);
}

inline void bind_ai(py::module_& m) {
    m.attr("dims") = py::make_tuple(INPUTS, H1, H2);
    m.def("encode", [](const Game& g) {
        py::array_t<uint8_t> out(INPUTS);
        Features(g).dense(out.mutable_data());
        return out;
    });
    m.def("danger", [](const Game& g, int player, int target) {
        if ((player != 0 && player != 1) || target < 1 || target >= DONE)
            throw invalid_argument("invalid player or target");
        return danger(g.sides[player ^ 1], target);
    });
    py::class_<Net>(m, "Net")
        .def(py::init(&read_net))
        .def("value", &Net::value)
        .def("analyze", [](const Net& net, const Game& g, int depth, int bonus) {
            Search search(net, depth, bonus);
            vector<std::tuple<int, int, double>> options;
            double v = -1;
            {
                py::gil_scoped_release release;
                for (auto move : g.legal()) {
                    double q = search.action(g, move, depth, bonus);
                    options.emplace_back(move.src, steps[move.r], q);
                    v = std::max(v, q);
                }
                if (options.empty()) v = search.visit(g, depth, bonus, true);
            }
            return py::make_tuple(v, options, search.leaves, search.hits);
        });
    m.def("choose", [](const Game& g, const std::string& name, uint64_t seed) {
        Random rng(seed);
        auto bot = parse_bot(name);
        if (bot == Bot::MODEL || !g.legal().n) throw invalid_argument("expected baseline decision");
        Move m = baseline(g, g.legal(), bot, rng);
        return std::make_pair(m.src, steps[m.r]);
    });
    m.def("matches",
          [](const Net* a, std::string a_name, int da, int ba, const Net* b, std::string b_name,
             int db, int bb, int games, uint64_t seed, int threads, const Game* initial) {
              Agent first{parse_bot(a_name), a, da, ba}, second{parse_bot(b_name), b, db, bb};
              for (auto agent : {first, second}) {
                  if (agent.bot == Bot::MODEL) {
                      if (!agent.net) throw invalid_argument("missing network");
                      Search check(*agent.net, agent.depth, agent.bonus);
                  }
              }
              if (games < 1 || games > 10000000) throw invalid_argument("invalid game count");
              py::array_t<int> out({games, 10});
              int* rows = out.mutable_data();
              {
                  py::gil_scoped_release release;
                  parallel_games(games, threads, [&](int i) {
                      auto result = match(first, second, seed_for(seed, initial ? i : i / 2),
                                          initial ? 0 : i % 2, initial ? *initial : Game());
                      auto row = rows + 10 * i;
                      row[0] = result.won;
                      row[1] = result.turns;
                      row[2] = result.moves;
                      row[3] = result.captures;
                      std::copy_n(result.throws.data(), 6, row + 4);
                  });
              }
              return out;
          });
    m.def("rollouts", [](const Net& net, const Game& initial, int games, uint64_t seed, int threads,
                         int depth, int bonus) {
        if (games < 2 || games > 10000000) throw invalid_argument("invalid rollout count");
        Search check(net, depth, bonus);
        Agent bot{Bot::MODEL, &net, depth, bonus};
        py::array_t<double> out({games, 2});
        auto rows = out.mutable_data();
        {
            py::gil_scoped_release release;
            parallel_games(games, threads, [&](int i) {
                double adjustment = 0;
                auto result = match(bot, bot, seed_for(seed, i), 0, initial, nullptr, &adjustment);
                rows[2 * i] = result.won;
                rows[2 * i + 1] = result.won + adjustment;
            });
        }
        return out;
    });
    m.def("calibration", [](const Net& net, int games, uint64_t seed, int threads, int depth,
                            int bonus, int sim_depth, int sim_bonus) {
        if (games < 1 || games > 10000000) throw invalid_argument("invalid game count");
        Search check(net, depth, bonus), sim(net, sim_depth, sim_bonus);
        Agent bot{Bot::MODEL, &net, sim_depth, sim_bonus};
        py::array_t<double> out({games, 4});
        auto rows = out.mutable_data();
        {
            py::gil_scoped_release release;
            parallel_games(games, threads, [&](int i) {
                auto sub = seed_for(seed, i);
                int turn = 1 + Random(seed_for(sub, 4)).below(40);
                Probe probe{turn, depth, bonus};
                auto result = match(bot, bot, sub, 0, Game(), &probe);
                auto row = rows + 4 * i;
                row[0] = turn;
                row[1] = probe.raw;
                row[2] = probe.searched;
                row[3] = probe.player < 0 ? -1 : (probe.player ? 1 - result.won : result.won);
            });
        }
        return out;
    });
    m.def("selfplay", [](const Net& net, int games, uint64_t seed, int threads, float epsilon,
                         float lambda, bool expected) {
        if (games < 1 || games > 32768 || epsilon < 0 || epsilon > 1 || lambda < 0 || lambda > 1)
            throw invalid_argument("invalid self-play settings");
        vector<vector<Sample>> runs(games);
        {
            py::gil_scoped_release release;
            parallel_games(games, threads, [&](int i) {
                selfplay(runs[i], net, seed_for(seed, i), epsilon, lambda, expected);
            });
        }
        vector<int> offsets(games + 1);
        for (int i = 0; i < games; ++i) offsets[i + 1] = offsets[i] + int(runs[i].size());
        int n = offsets.back();
        py::array_t<uint8_t> x({n, INPUTS});
        py::array_t<float> y(n);
        auto inputs = x.mutable_data();
        auto targets = y.mutable_data();
        {
            py::gil_scoped_release release;
            parallel_games(games, threads, [&](int i) {
                int k = offsets[i];
                for (auto& sample : runs[i]) {
                    Features(sample.state).dense(inputs + size_t(k) * INPUTS);
                    targets[k++] = sample.target;
                }
            });
        }
        return py::make_tuple(x, y);
    });
}
} // namespace yut
