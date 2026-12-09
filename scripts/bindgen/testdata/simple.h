/* simple.h — bindgen golden fixture */
#ifndef SIMPLE_H
#define SIMPLE_H

// Point — 2D point
typedef struct Point {
    float x; // x component
    float y; // y component
} Point;

// Matrix — multi-declarator fields (raylib-style)
typedef struct Matrix {
    float m0, m4, m8, m12;  // row 0
    float m1, m5, m9, m13;
    float m2, m6, m10, m14;
    float m3, m7, m11, m15;
} Matrix;

typedef struct Rgba {
    unsigned char r;
    unsigned char g;
    unsigned char b;
    unsigned char a;
} Rgba;

// Alias after struct (emit order: struct before using)
typedef Point Origin;

enum Color {
    RED = 1,
    GREEN = 2,
    BLUE = 4
};

#define MAX_ITEMS 64
#define FLAG_ON 0x1
#define LIGHTGRAY CLITERAL(Rgba){ 200, 200, 200, 255 }

typedef void (*SimpleCallback)(int code, void* user);

/* Initialize the library */
extern int simple_init(const char* name, int flags);

extern void simple_shutdown(void);

extern Point simple_origin(void);

#endif /* SIMPLE_H */
