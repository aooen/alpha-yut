#pragma once
#include "rules.hpp"
#include <charconv>
#include <sstream>
#include <string>

namespace yut::coach {
using std::string;
using std::to_string;

constexpr array<const char*, DONE + 1> names = {"대기", "01", "02", "03", "04", "05", "06",  "07",
                                                "08",   "09", "10", "11", "12", "13", "14",  "15",
                                                "16",   "17", "18", "19", "출", "A1", "A2",  "방",
                                                "B1",   "B2", "C1", "C2", "D1", "D2", "완주"};
constexpr array<const char*, 6> roll_names = {"Back-Do", "Do", "Gae", "Geol", "Yut", "Mo"};
constexpr array<const char*, 6> korean_rolls = {"빽도", "도", "개", "걸", "윷", "모"};

// Keep Korean UTF-8 bytes unchanged. Only English names need case folding.
inline string upper(string text) {
    for (auto& c : text)
        if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    return text;
}

inline const char* via(int c) {
    switch (c) {
    case CENTER:
    case D1_A:
    case D2_A:
        return "A2";
    case CENTER_C:
    case D1:
    case D2:
        return "C2";
    case 15:
        return "14";
    case EXIT:
        return "19";
    case EXIT_D:
        return "D2";
    case EXIT_D_A:
        return "D2-A2";
    case EXIT_B:
        return "19-B2";
    default:
        return c >= FIFTEEN_B ? "B2" : "";
    }
}

inline const char* name(int pos, bool korean) {
    if (!korean) {
        switch (pos) {
        case HOME:
            return "HOME";
        case CENTER:
            return "CENTER";
        case EXIT:
            return "EXIT";
        case DONE:
            return "DONE";
        }
    }
    return names[pos];
}

inline string label(int code, bool korean, bool route = true) {
    string s = "[" + string(name(square(code), korean)) + "]";
    if (route && *via(code)) s += "@" + string(via(code));
    return s;
}

inline string display(const Side& side, bool korean) {
    string out;
    for (int i = 0; i < 4;) {
        int code = side[i], n = 1;
        while (++i < 4 && side[i] == code) ++n;
        if (!out.empty()) out += " ";
        out += label(code, korean);
        if (n > 1) out += (korean ? "×" : "x") + to_string(n);
    }
    return out;
}

inline int integer(const string& s) {
    int value;
    auto last = s.data() + s.size();
    auto result = std::from_chars(s.data(), last, value);
    if (result.ec != std::errc{} || result.ptr != last)
        throw invalid_argument("Invalid integer '" + s + "'");
    return value;
}

inline int square_id(string s) {
    if (s.size() >= 2 &&
        ((s.front() == '[' && s.back() == ']') || (s.front() == '(' && s.back() == ')')))
        s = s.substr(1, s.size() - 2);
    for (int pos = 0; pos <= DONE; ++pos)
        if (s == names[pos] || s == name(pos, false)) return pos;
    if (!s.empty() && s.front() >= '0' && s.front() <= '9') {
        int pos = integer(s);
        if (pos >= 0 && pos <= DONE) return pos;
    }
    throw invalid_argument("Invalid square '" + s + "'");
}

inline int piece(const string& s) {
    const auto at = s.find('@');
    int pos = square_id(s.substr(0, at));
    if (at == string::npos) return pos;
    string entry = s.substr(at + 1);
    if (pos == EXIT && entry == "B2") return EXIT_B;
    for (int c = 0; c < NCODES; ++c)
        if (square(c) == pos && !entry.empty() && entry == via(c)) return c;
    throw invalid_argument("Invalid entry route '" + s + "'");
}

inline vector<string> tokens(string s) {
    // Normalize EXIT before interpreting x/X as a stack multiplier.
    s = upper(s);
    auto replace = [&](const string& from, const string& to) {
        for (size_t i = 0; (i = s.find(from, i)) != string::npos; i += to.size())
            s.replace(i, from.size(), to);
    };
    replace("EXIT", "출");
    replace("X", "*");
    replace("×", "*");
    replace("，", " ");
    replace(",", " ");
    std::istringstream words(s);
    vector<string> out;
    for (string word; words >> word;) {
        if (!out.empty() && (word.front() == '*' || out.back().back() == '*'))
            out.back() += word;
        else
            out.push_back(word);
    }
    return out;
}

inline array<int, 4> parse_side(const string& input) {
    array<int, 4> codes{};
    int used = 0;
    for (const string& tok : tokens(input)) {
        auto star = tok.find('*');
        int c = piece(tok.substr(0, star));
        int n = star == string::npos ? 1 : integer(tok.substr(star + 1));
        if (n < 1 || n > 4 - used) throw invalid_argument("Enter one to four pieces per side");
        while (n--) codes[used++] = c;
    }
    return codes;
}

inline vector<int> parse_rolls(const string& input) {
    vector<int> out;
    for (const auto& tok : tokens(input)) {
        int r = 0;
        while (r < 6 && tok != upper(roll_names[r]) && tok != korean_rolls[r] &&
               tok != to_string(steps[r]) && !(r == 0 && (tok == "BACKDO" || tok == "백도")))
            ++r;
        if (r == 6) throw invalid_argument("Invalid roll '" + tok + "'");
        out.push_back(steps[r]);
    }
    return out;
}
} // namespace yut::coach
