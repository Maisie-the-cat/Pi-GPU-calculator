CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -std=c11 -fopenmp
CPPFLAGS += -DHAVE_OPENCL
LDLIBS += -lOpenCL -lgmp -lm

all: pi_gpu

# Steam Deck (Zen 2) tuned build: make deck
deck: CFLAGS += -march=znver2
deck: pi_gpu

pi_gpu: pi_gpu.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

# CPU-only build (no OpenCL headers/library needed)
cpu: CPPFLAGS =
cpu: LDLIBS = -lgmp -lm
cpu: pi_gpu.c
	$(CC) $(CFLAGS) -o pi_gpu pi_gpu.c $(LDLIBS)

test: pi_gpu
	./tests/run_tests.sh ./pi_gpu

asan:
	$(CC) $(CPPFLAGS) -O1 -g -Wall -Wextra -std=c11 -fopenmp \
		-fsanitize=address,undefined -o pi_gpu_asan pi_gpu.c $(LDLIBS)
	./tests/run_tests.sh ./pi_gpu_asan

clean:
	rm -f pi_gpu pi_gpu_asan pi_*_digits.txt

.PHONY: all deck cpu test asan clean
