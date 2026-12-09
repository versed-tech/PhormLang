/* Regression fixture: declaration ORDER and enum initializer EXPRESSIONS.
 *
 * Both defects this exercises were found in raylib.h and both are silent --
 * one produced a file that could not compile, the other produced a file that
 * compiled with wrong constants. */

typedef struct Inner {
    int a;
    int b;
} Inner;

/* An alias whose target is a struct. */
typedef Inner InnerAlias;

/* ...and a struct whose FIELD is that alias. Emitting every struct before
 * every alias puts `InnerAlias` below its first use here, and Phorm's type
 * checker is single-pass with no forward declarations. */
typedef struct Outer {
    InnerAlias inner;
    int c;
} Outer;

/* Opaque forward declaration: a handle reached only through pointers. Emitting
 * it literally yields an alias of itself, which is circular and cannot compile.
 * (Worded to avoid the literal text the test greps for -- comments are
 * preserved into the output, so a fixture comment can defeat its own
 * assertion.) */
typedef struct OpaqueThing OpaqueThing;

typedef struct Holder {
    OpaqueThing *thing;
    int n;
} Holder;

/* Enumerator initializers that are EXPRESSIONS rather than single tokens.
 * Accepting only one token left the operator unconsumed, so the identifier
 * after it was read as ANOTHER enumerator -- one C enumerator became two and
 * every value after it shifted. */
typedef enum {
    FLAG_NONE = 0,
    FLAG_A = 1,
    FLAG_B = 2,
    FLAG_AB = FLAG_A | FLAG_B,
    FLAG_HIGH = 1 << 8,
    FLAG_PAREN = (1 << 2),
    FLAG_AFTER
} Flags;
