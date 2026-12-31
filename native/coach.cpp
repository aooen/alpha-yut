#include "coach_model.hpp"
#include "coach_notation.hpp"
#include "search.hpp"
#include <iomanip>
#include <iostream>
#include <memory>

namespace yut::coach {
using std::cout;

const char* usage = R"(Usage
  alpha-yut coach [--me PIECES] [--opp PIECES] [--rolls ROLLS] [options]

Examples
  alpha-yut coach --me '01x2,05,CENTER@C2' --opp 'EXIT@D2,08x2' --rolls 'yut,gae'
  alpha-yut coach --rolls '4,-1' --json

Separate tokens with commas or spaces. Omitted pieces start at HOME.
Squares  HOME (0), 01..19, EXIT (20), A1 A2 CENTER B1 B2 C1 C2 D1 D2, DONE (30)
Routes   CENTER@A2, CENTER@C2, D1@A2, D2@A2, EXIT@19, EXIT@D2, EXIT@D2-A2,
         15@B2 through 19@B2, EXIT@19-B2
Rolls    back-do, do, gae, geol, yut, mo or -1, 1, 2, 3, 4, 5
Korean   대기 방 출 완주 / 빽도 도 개 걸 윷 모

Options
  --throw-due     An extra throw is still due before choosing a move
  --depth N       Turns to search, 0..2 (default 2)
  --bonus N       Extra throws per search path, 0..3 (default 2)
  --model PATH    Native weights (default artifacts/alpha-yut.bin)
  --json          Output machine-readable probabilities in [0,1]
  --help          Show this help

Run 'alpha-yut coach' without options for interactive input.
)";

struct Options {
    string me, opp, rolls, model = "artifacts/alpha-yut.bin";
    int depth = 2, bonus = 2;
    bool due = false, json = false;
};

Options parse(int argc, char** argv) {
    Options opt;
    if (string(argv[1]) != "coach") throw invalid_argument("Expected the 'coach' command");
    for (int i = 2; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--throw-due") {
            opt.due = true;
            continue;
        }
        if (arg == "--json") {
            opt.json = true;
            continue;
        }
        auto eq = arg.find('=');
        auto key = arg.substr(0, eq);
        if (eq == string::npos && (++i == argc || string(argv[i]).find("--") == 0))
            throw invalid_argument("Provide a value for " + key);
        string value = eq == string::npos ? argv[i] : arg.substr(eq + 1);
        if (key == "--me")
            opt.me = value;
        else if (key == "--opp")
            opt.opp = value;
        else if (key == "--rolls")
            opt.rolls = value;
        else if (key == "--depth")
            opt.depth = integer(value);
        else if (key == "--bonus")
            opt.bonus = integer(value);
        else if (key == "--model")
            opt.model = value;
        else
            throw invalid_argument("Unknown option " + key);
    }
    if (argc == 2) {
        auto prompt = [](const char* question, string& answer) {
            cout << question << std::flush;
            if (!std::getline(std::cin, answer)) throw invalid_argument("Unexpected end of input");
        };
        prompt("Your pieces (blank for all at HOME) > ", opt.me);
        prompt("Opponent pieces > ", opt.opp);
        prompt("Available rolls (blank before the throw) > ", opt.rolls);
    }
    return opt;
}

struct Choice {
    Move move;
    int code, moved, caught, joined;
    double probability;
};

struct Report {
    vector<Choice> choices;
    double value;
    Report(const Game& g, Search& search) {
        for (Move m : g.legal()) {
            const auto& me = g.sides[0];
            int c = paths[code_at(me, m.src)][m.r], dest = square(c);
            int moved = m.src == HOME ? 1 : count_at(me, m.src);
            int caught = dest == DONE ? 0 : count_at(g.sides[1], dest);
            int joined = dest == DONE ? 0 : count_at(me, dest);
            double p = search.action(g, m, search.depth, search.bonus);
            choices.push_back({m, c, moved, caught, joined, p});
        }
        std::stable_sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) {
            return a.probability > b.probability;
        });
        // Only a forced pass changes the side to move in an input position.
        value = choices.empty() ? search.visit(g, search.depth, search.bonus, true)
                                : choices.front().probability;
        if (g.turn) value = 1 - value;
    }
    bool optimal(const Choice& choice) const {
        return std::abs(choice.probability - value) < 1e-12;
    }
};

// All strings in the JSON report come from the fixed board vocabulary.
void json_choice(const Choice& c) {
    cout << "{\"src\":" << c.move.src << ",\"roll\":" << steps[c.move.r]
         << ",\"dest\":" << square(c.code) << ",\"via\":";
    if (*via(c.code))
        cout << '"' << via(c.code) << '"';
    else
        cout << "null";
    cout << ",\"destination\":\"" << label(c.code, true) << "\",\"moved\":" << c.moved
         << ",\"captured\":" << c.caught << ",\"joined\":" << c.joined
         << ",\"finished\":" << (c.code == DONE ? c.moved : 0)
         << ",\"probability\":" << c.probability << "}";
}

void json_report(const Game& g, const Report& report, const Search& search) {
    cout << std::setprecision(17) << std::boolalpha << "{\"me\":\"" << display(g.sides[0], true)
         << "\",\"opp\":\"" << display(g.sides[1], true) << "\",\"rolls\":[";
    bool comma = false;
    for (int r = 0; r < 6; ++r)
        for (int i = 0; i < g.hand[r]; ++i) {
            if (comma) cout << ',';
            cout << steps[r];
            comma = true;
        }
    cout << "],\"turn\":" << g.turn << ",\"needs_throw\":" << g.rolling
         << ",\"winner\":" << (g.winner < 0 ? "null" : to_string(g.winner))
         << ",\"probability\":" << report.value << ",\"best\":";
    if (report.choices.empty())
        cout << "null";
    else
        json_choice(report.choices.front());
    for (bool optimal_only : {false, true}) {
        cout << (optimal_only ? ",\"optimal\":[" : ",\"choices\":[");
        comma = false;
        for (const auto& c : report.choices) {
            if (optimal_only && !report.optimal(c)) continue;
            if (comma) cout << ',';
            json_choice(c);
            comma = true;
        }
        cout << ']';
    }
    cout << ",\"depth\":" << search.depth << ",\"bonus\":" << search.bonus
         << ",\"leaves\":" << search.leaves << ",\"cache_hits\":" << search.hits << "}\n";
}

void print_report(const Game& g, const Report& report) {
    cout << std::fixed << std::setprecision(2) << "You       " << display(g.sides[0], false)
         << "\nOpponent  " << display(g.sides[1], false) << '\n';
    if (report.choices.empty()) {
        if (g.winner >= 0)
            cout << (g.winner == 0 ? "You win.\n" : "Opponent wins.\n");
        else if (g.turn)
            cout << "No piece can use Back-Do. Turn passes to your opponent.\n";
        else
            cout << (g.held() ? "Take the extra throw before moving.\n"
                              : "Throw the sticks first.\n");
        cout << "Your win probability  " << 100 * report.value << "%\n";
        return;
    }
    cout << "Rolls    ";
    for (int r = 0; r < 6; ++r)
        for (int i = 0; i < g.hand[r]; ++i) cout << ' ' << roll_names[r];
    cout << "\n\n      Win chance   Move\n";
    for (const auto& c : report.choices) {
        cout << (report.optimal(c) ? "Best  " : "      ") << std::setw(6) << 100 * c.probability
             << "%      " << roll_names[c.move.r] << ' ' << label(c.move.src, false, false) << "x"
             << c.moved << " -> " << label(c.code, false);
        if (c.caught) cout << "  (capture " << c.caught << ", extra throw)";
        if (c.joined) cout << "  (stack with " << c.joined << ')';
        if (c.code == DONE) cout << "  (finish " << c.moved << ')';
        cout << '\n';
    }
}
} // namespace yut::coach

int main(int argc, char** argv) {
    using namespace yut;
    using namespace yut::coach;
    try {
        if (argc == 1 || std::any_of(argv + 1, argv + argc,
                                     [](const string& a) { return a == "-h" || a == "--help"; })) {
            cout << usage;
            return 0;
        }
        auto opt = parse(argc, argv);
        auto rolls = parse_rolls(opt.rolls);
        auto g = make_game({parse_side(opt.me), parse_side(opt.opp)}, 0, rolls,
                           opt.due || rolls.empty());
        auto net = std::make_unique<Net>();
        read_model(opt.model, *net);
        Search search(*net, opt.depth, opt.bonus);
        Report report(g, search);
        if (opt.json)
            json_report(g, report, search);
        else
            print_report(g, report);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "alpha-yut: " << e.what() << '\n';
        return 2;
    }
}
