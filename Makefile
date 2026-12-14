CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -std=c11 -DBH_STATE -DLIMIT_SM=255 -DHBITS_HI=25 -DHBITS_HI2=26 -DMIX_LR=10
LDFLAGS ?= -lm

SRC = src/main.c src/coder.c src/predictor.c src/lstm.c src/filter.c

laya: $(SRC) src/coder.h src/predictor.h
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

clean:
	rm -f laya

test: laya
	./test/run_tests.sh

.PHONY: clean test
