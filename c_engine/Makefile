CC      ?= gcc
CFLAGS  ?= -O3 -Wall -Wextra -Werror -std=c11
LDFLAGS ?= -lm

TARGET_LIB  = libirrigation.so
TARGET_TEST = c_engine_test

.PHONY: all clean test

all: $(TARGET_LIB) $(TARGET_TEST)

$(TARGET_LIB): irrigation_kernels.c irrigation_kernels.h
	$(CC) $(CFLAGS) -fPIC -shared -o $@ irrigation_kernels.c $(LDFLAGS)

$(TARGET_TEST): test_c_engine.c irrigation_kernels.c irrigation_kernels.h
	$(CC) $(CFLAGS) -o $@ test_c_engine.c irrigation_kernels.c $(LDFLAGS)

test: $(TARGET_TEST)
	./$(TARGET_TEST)

clean:
	rm -f $(TARGET_LIB) $(TARGET_TEST)
