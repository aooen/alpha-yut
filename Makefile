CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -pedantic

.PHONY: coach
coach: build/alpha-yut

build/alpha-yut: native/coach.cpp native/coach_model.hpp native/coach_notation.hpp \
                 native/rules.hpp native/network.hpp native/bots.hpp native/search.hpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 native/coach.cpp $(LDFLAGS) -o $@
