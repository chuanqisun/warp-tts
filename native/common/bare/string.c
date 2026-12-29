#include "string.h"
#include <stdint.h>

typedef unsigned char byte;

void *memcpy(void *restrict dest, const void *restrict src, size_t n) {
    return __builtin_memcpy(dest, src, n);
}

void *memmove(void *dest, const void *src, size_t n) {
    return __builtin_memmove(dest, src, n);
}

void *memset(void *dest, int c, size_t n) {
    return __builtin_memset(dest, c, n);
}

int memcmp(const void *a, const void *b, size_t n) {
    const byte *p = a, *q = b;
    for (size_t i = 0; i < n; i++) {
        if (p[i] != q[i]) return (int)p[i] - (int)q[i];
    }
    return 0;
}

void *memchr(const void *a, int c, size_t n) {
    const byte *p = a;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == (byte)c) return (void *)(p + i);
    }
    return NULL;
}

size_t strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

int strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { ++a; ++b; }
    return (int)(byte)*a - (int)(byte)*b;
}
