#pragma once

// ============================================================================
// Macro intrinsics — JIT-callable C entry points for the macro system
// ============================================================================
//
// The phorm_* shims declared here are the single implementations of the
// macro system's reflection / construction surface (`_decl_*`, `_type_*`,
// `compile_error`, `gensym`, etc.). Both the interpreter (via thin
// Interpreter::intrinsic_* wrappers) and the JIT (via
// the intrinsic_natives table) call into these.
//
// Layering : these touch compiler-side state (Node, TypeInfo, the comptime
// syntax arena and diagnostics) and so MUST live in transphorm, not platphorm.
// JIT-compiled MACRO code (compiler.phorm + ast.phorm) calls these at
// COMPILE time of the host program -- they're never reached at the host
// program's runtime (macros expand fully before user code runs). An
// eventual AOT'd user program links only platphorm and ignores this
// surface entirely ; only an AOT'd COMPILER would link it.
//
// Architecture mirrors the platphorm pattern :
//
//   * phorm_<name>(args...)            -- the C implementation
//   * Interpreter::intrinsic_<name>    -- thin ctx-reading wrapper
//   * add("<name>", &phorm_<name>)     -- JIT dispatch-table entry
//
// One body per intrinsic ; no duplication between the interpreter and
// the JIT path.

#include <cstdint>

extern "C" {

// ---- Compile-time decl reflection (_decl_*) -------------------------------
// Each takes a Syntax handle (int64) and may take an index (int64). The
// handle is unwrapped via `reflectDeclFromHandle` against the comptime
// SyntaxArena ; index-bearing accessors validate the index against the
// decl's payload (param count, field count, etc.) before extracting.

int64_t phorm_decl_kind(int64_t rawHandle);
int64_t phorm_decl_name(int64_t rawHandle);
int64_t phorm_decl_rename(int64_t rawHandle, const char* newName);
int64_t phorm_decl_param_count(int64_t rawHandle);
int64_t phorm_decl_param_name(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_param_type(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_body_stmt_count(int64_t rawHandle);
int64_t phorm_decl_body_stmt(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_body(int64_t rawHandle);
int64_t phorm_decl_return_type(int64_t rawHandle);
int64_t phorm_decl_field_count(int64_t rawHandle);
int64_t phorm_decl_field_name(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_field_type(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_variant_count(int64_t rawHandle);
int64_t phorm_decl_variant_name(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_variant_has_payload(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_variant_payload_type(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_type_param_count(int64_t rawHandle);
int64_t phorm_decl_type_param_name(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_value_param_count(int64_t rawHandle);
int64_t phorm_decl_value_param_name(int64_t rawHandle, int64_t idx);
int64_t phorm_decl_tag_type(int64_t rawHandle);

// ---- Compile-time type reflection (_type_*) ------------------------------
// Each takes a Syntax wrapping a TYPE_REF Node (the carrier `parse_type`
// returns and that user-space type-position macros pass around).

int64_t phorm_type_kind(int64_t rawHandle);
int64_t phorm_type_name(int64_t rawHandle);
int64_t phorm_type_field_count(int64_t rawHandle);
int64_t phorm_type_field_name(int64_t rawHandle, int64_t idx);
int64_t phorm_type_field_type(int64_t rawHandle, int64_t idx);

// ---- Compile-time diagnostics + identifier minting ------------------------

int64_t phorm_compile_error(const char* msg);
int64_t phorm_gensym(const char* prefix);

// ---- Syntax-literal construction (__syn_*_lit) ----------------------------
// Each lifts a runtime value into a Syntax-handle wrapping a LITERAL Node
// (registered in the comptime arena). Used by IRGen to lower string
// interpolation / parse_* fills / etc into the macro substrate.

int64_t phorm_syn_int_lit(int64_t v);
int64_t phorm_syn_str_lit(const char* cstr);
int64_t phorm_syn_float_lit(int64_t rawBits);
int64_t phorm_syn_bool_lit(int64_t v);
int64_t phorm_syn_list_lit(const int64_t* handles, int64_t n);
int64_t phorm_syn_str_list_lit(const char* const* cstrs, int64_t n);
// __syn_instantiate(templateHash, nFills, fillsBuf) -- clone the stored
// quote template, fill its placeholders against `fills`, register the
// result in the comptime arena, return the new Syntax handle. Throws if
// the template hash isn't registered (internal compiler error).
int64_t phorm_syn_instantiate(int64_t templateHash, int64_t nFills,
                              const int64_t* fillsBuf);

// ---- Comptime context query ------------------------------------------------

int64_t phorm_expected_type();
int64_t phorm_type_has_trait(int64_t rawHandle, const char* traitName);
// `#on_register`: the `index`th type the match binds, and giving one of them a trait.
int64_t phorm_on_register_type(int64_t index);
void phorm_type_add_trait(int64_t rawHandle, const char* traitName);
// is_valid(Syntax) -> bool : true iff handle is non-negative. The
// codebase-wide failure sentinel for Syntax-returning intrinsics is a
// negative handle (-1) ; this lets handlers short-circuit before
// passing a Syntax to name() / _decl_* / _type_* (which would emit
// "invalid Syntax handle (negative)" diagnostics on top of the
// upstream failure).
int64_t phorm_syntax_is_valid(int64_t rawHandle);

// ---- Re-enter the parser at comptime --------------------------------------
// Each returns the registered Syntax handle on success, -1 on failure
// (the parser's diagnostics are already on g_comptimeDiag).

int64_t phorm_parse_expr(const char* src);
int64_t phorm_parse_stmt(const char* src);
int64_t phorm_parse_type(const char* src);

// ---- Contract queries for a GENERATED plugin dispatch ----------------------
// The `Syntax`-taking siblings of the `module_has<Sig>` / `module_has_text<Sig>`
// comptime folds. Both answer exactly the same question through exactly the
// same implementation (CallableRegistry::describeModuleHas); the only
// difference is how the signature arrives.
//
// The folds take it as a literal TYPE ARGUMENT, which makes them unusable from
// a generator: a generator necessarily builds the signature as comptime text
// (`function_ptr(UiCore*, {w}.State*, Rect, bool) -> void`), and a fold needs a
// type it can see at the call site. These take a `Syntax` from `parse_type`, so
// a macro can check a contract it composed. Hand-written checks want the folds
// (they read better and constant-fold); generated ones want these.
//
// The signature arrives as TEXT ("function_ptr(int, foo.State*) -> void") and is
// parsed here. Text rather than a `Syntax`, because a Syntax local is legal only
// inside a comptime (Syntax-returning) function -- a generator's ordinary string
// helpers could not hold one, and a generator has text in hand anyway. Parsing
// inside removes the dance rather than pushing it onto every caller.
//
// `qualified` is "module.function".
int64_t phorm_module_has_sig(const char* signature, const char* qualified);
// "" on a match, else the composed diagnostic. ISymbol-backed, so the pointer
// is stable for the process lifetime and the caller need not copy it.
const char* phorm_module_has_sig_text(const char* signature, const char* qualified);

// `module_alias_module("mod.Type", "AliasName")` -- the DEFINING MODULE of a
// scoped type alias's target, or "" if the type does not resolve or declares no
// such alias. ISymbol-backed.
//
// The question a generator asks about an optional type-valued declaration:
// "`panestack.State` declares `using ChildType = pane.State;` -- which widget is
// that?" It answers presence and identity at once, and absence is "" rather than
// a diagnostic, because NOT declaring the alias is a legal widget (it adopts
// arbitrary children).
//
// Takes the type and the alias name SEPARATELY rather than one
// "mod.Type::Alias" string, because the parser's `scoped_alias_type` accepts a
// bare TYPE_IDENT -- `mod.Type::Alias` does not parse -- while `mod.Type` does.
const char* phorm_module_alias_module(const char* qualifiedType, const char* aliasName);

// `module_dir_path("spec")` -- the directory `#module_dir "spec"` imports from,
// resolved as the directive resolves it (search paths, then the working
// directory), or "" when none matches. ISymbol-backed.
const char* phorm_module_dir_path(const char* spec);

} // extern "C"
