CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC
SHARED_FLAG := -shared

LIB := src/diffplace/_libdiffplace.so
SRC := cpp/diffplace_core.cpp

.PHONY: all clean

all: $(LIB)

$(LIB): $(SRC)
	@mkdir -p $(dir $(LIB))
	$(CXX) $(CXXFLAGS) $(SHARED_FLAG) $(SRC) -o $(LIB)

clean:
	rm -f $(LIB)
