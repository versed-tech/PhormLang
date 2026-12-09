/* corners.h — bindgen corner-case fixture (pp, multi-decl, strip, types) */
#ifndef CORNERS_H
#define CORNERS_H

#include "corners_inc.h"

/* Function-like macros must be stripped, not emitted as consts */
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CLITERAL(type) (type)

/* Private object-like defines (leading _) are skipped */
#define _PRIVATE_MAX 99

/* Numeric object-like defines */
#define CORNER_FLAG 0x10
#define CORNER_PI 3.14f

/* Compound-literal defines: CLITERAL(Type){…} and bare (Type){…} */
typedef struct Rgba4 {
    unsigned char r;
    unsigned char g;
    unsigned char b;
    unsigned char a;
} Rgba4;

#define CORNER_GRAY CLITERAL(Rgba4){ 128, 128, 128, 255 }
#define CORNER_WHITE (Rgba4){ 255, 255, 255, 255 }

/* Arities and element kinds beyond the four-ints shape. An earlier matcher
 * hardcoded exactly four IntLits, so every one of these was silently dropped. */
typedef struct Vec3f { float x, y, z; } Vec3f;
typedef struct Pair2 { int lo, hi; } Pair2;

#define CORNER_UP (Vec3f){ 0.0f, 1.0f, 0.0f }          /* 3 elements, floats */
#define CORNER_SPAN (Pair2){ -5, 12 }                  /* 2 elements, negative */
#define CORNER_SHIFTED (Pair2){ 1 << 3, CORNER_FLAG }  /* expressions, not literals */

/* C99 DESIGNATED initializers. The designator names a FIELD, so this maps onto
 * the structs module's `.{ name: value }` form without needing field order --
 * which is the one thing the preprocessor cannot know. */
#define CORNER_NAMED (Rgba4){ .r = 10, .g = 20, .b = 30, .a = 40 }
#define CORNER_PARTIAL (Pair2){ .hi = 7 }              /* unmentioned fields zero-init */

/* MIXED positional and designated is legal C but has no clean mapping: the
 * positional half needs field order. Must be refused, not guessed. */
#define CORNER_MIXED (Pair2){ 1, .hi = 2 }

/* Multi-declarators + trailing comment on last name of the line */
typedef struct Mat2 {
    float a, b;  // first row
    float c, d;  // second row
} Mat2;

/* Pointer multi-declarators share base type; stars are per-name */
typedef struct PtrPair {
    int *left, *right;
} PtrPair;

/* Bitfield line stripped; neighboring fields kept */
typedef struct Flags {
    int value;
    int bits : 3;
    int more;
} Flags;

/* Unions stripped entirely */
typedef union Blob {
    int i;
    float f;
} Blob;

/* Alias after struct — emit order must put struct first */
typedef Mat2 Mat2Alias;

/* Enum: explicit + implicit values */
enum CornerMode {
    MODE_A = 1,
    MODE_B,
    MODE_C = 8
};

/* Typedef enum */
typedef enum CornerStatus {
    ST_OK = 0,
    ST_ERR = 1
} CornerStatus;

/* Width keywords: int code must not become type `code` */
/* void* → u8*; const char* stays char* after cv strip */
extern void corner_set(int code, void* user, const char* name);

/* ignore_attrs: custom calling-convention noise between storage and type */
MYAPI extern int corner_attr_fn(int x);

#ifdef FEATURE
extern int corner_feature_on(void);
#else
extern int corner_feature_off(void);
#endif

#if defined(FEATURE)
extern int corner_defined_on(void);
#endif

#if defined(MISSING_FEATURE)
extern int corner_defined_off(void);
#endif

#ifndef MISSING_FEATURE
extern int corner_ifndef_keep(void);
#endif

/* Deny/allow / prefix_strip targets (filtered by selftest options) */
extern void pub_draw(void);
extern void dbg_trace(void);
extern void lib_init(void);

#endif /* CORNERS_H */
