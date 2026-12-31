#include "bindings.hpp"
#include "rules.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace yut;

PYBIND11_MODULE(_core, m) {
    bind_ai(m);
    m.attr("steps") = steps;
    m.attr("weights") = weights;
    m.attr("squares") = [] {
        vector<int> result;
        for (int c = 0; c < NCODES; ++c) result.push_back(square(c));
        return result;
    }();
    m.def("bucket", [](int i) { return steps[bucket_index(i)]; });
    m.def("advance", &advance);
    m.def("make_game", &make_game);
    py::class_<Game>(m, "Game")
        .def_readonly("turn", &Game::turn)
        .def_readonly("winner", &Game::winner)
        .def_readonly("rolling", &Game::rolling)
        .def_readonly("sides", &Game::sides)
        .def_property_readonly("rolls",
                               [](const Game& g) {
                                   vector<int> result;
                                   for (int r = 0; r < 6; ++r)
                                       result.insert(result.end(), g.hand[r], steps[r]);
                                   return result;
                               })
        .def("legal",
             [](const Game& g) {
                 vector<std::pair<int, int>> out;
                 for (Move m : g.legal()) out.emplace_back(m.src, steps[m.r]);
                 return out;
             })
        .def("throw",
             [](Game g, int roll) {
                 if (!g.rolling || g.winner >= 0) throw invalid_argument("no throw due");
                 g.roll_index(index_of(roll));
                 return g;
             })
        .def("play", [](Game g, int src, int roll) {
            Move m{src, index_of(roll)};
            auto list = g.legal();
            if (std::find(list.begin(), list.end(), m) == list.end())
                throw invalid_argument("illegal move");
            g.play(m);
            return g;
        });
}
