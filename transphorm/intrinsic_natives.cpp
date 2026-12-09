#include <transphorm/intrinsic_natives.h>

#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch_blob.h>   // the preserving thunk (__preserve_thunk)
#include <platphorm/coroutine_runtime.h>
#include <platphorm/foreign_bind.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/runtime_io.h>
#include <platphorm/runtime_simd.h>
#include <platphorm/signal_runtime.h>
#include <platphorm/thread_runtime.h>

#include <transphorm/lsp_intrinsics.h>
#include <transphorm/macro_intrinsics.h>

#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>

#define PHORM_INTRINSIC(name, fn) IntrinsicNative{name, (void*)&fn, #fn, false}
// A native defined in the compiler (transphorm): the compiler as a library and comptime
// reflection. An AOT image links the runtime only, so it cannot reach one.
#define PHORM_COMPILER_INTRINSIC(name, fn) IntrinsicNative{name, (void*)&fn, #fn, true}

namespace {

const IntrinsicNative kIntrinsicNatives[] = {
    // Memory operations
    PHORM_INTRINSIC("memcpy",   phorm_memcpy),
    PHORM_INTRINSIC("memset",   phorm_memset),
    PHORM_INTRINSIC("memmove",  phorm_memmove),
    PHORM_INTRINSIC("memcmp",   phorm_memcmp),

    // SIMD intrinsics.
    PHORM_INTRINSIC("simd_xor_repeating_key",   phorm_simd_xor_repeating_key),
    PHORM_INTRINSIC("simd_memmem",              phorm_simd_memmem),
    PHORM_INTRINSIC("simd_classify",            phorm_simd_classify),
    PHORM_INTRINSIC("simd_classify_until",      phorm_simd_classify_until),
    PHORM_INTRINSIC("simd_parse_int_dec",       phorm_simd_parse_int_dec),
    PHORM_INTRINSIC("simd_caseinsensitive_eq",  phorm_simd_caseinsensitive_eq),
    PHORM_INTRINSIC("simd_validate_utf8",       phorm_simd_validate_utf8),
    PHORM_INTRINSIC("simd_validate_utf8_chunk", phorm_simd_validate_utf8_chunk),
    PHORM_INTRINSIC("simd_base64_encode",       phorm_simd_base64_encode),
    PHORM_INTRINSIC("simd_base64_decode",       phorm_simd_base64_decode),
    PHORM_INTRINSIC("simd_count_byte",          phorm_simd_count_byte),
    PHORM_INTRINSIC("simd_compress_bitmap",     phorm_simd_compress_bitmap),
    PHORM_INTRINSIC("simd_bsf",                 phorm_simd_bsf),
    // memchr / simd_memchr -- same kernel under both names.
    PHORM_INTRINSIC("memchr",                   phorm_memchr),
    PHORM_INTRINSIC("simd_memchr",              phorm_memchr),
    PHORM_INTRINSIC("alloc",    phorm_alloc),
    PHORM_INTRINSIC("malloc",   phorm_malloc),
    PHORM_INTRINSIC("realloc",  phorm_realloc),
    PHORM_INTRINSIC("free",     phorm_free),
    PHORM_INTRINSIC("dump_allocs",       phorm_dump_allocs),
    PHORM_INTRINSIC("alloc_total_count", phorm_alloc_cumulative_count),
    PHORM_INTRINSIC("alloc_live_count",  phorm_live_alloc_count),
    PHORM_INTRINSIC("alloc_total_bytes", phorm_alloc_cumulative_bytes),
    PHORM_INTRINSIC("alloc_live_bytes",  phorm_live_alloc_bytes),
    PHORM_INTRINSIC("alloc_peak_bytes",  phorm_alloc_peak_bytes),

    // Timer operations
    PHORM_INTRINSIC("timer_start",        phorm_timer_start),
    PHORM_INTRINSIC("timer_elapsed_us",   phorm_timer_elapsed_us),
    PHORM_INTRINSIC("timer_elapsed_ms",   phorm_timer_elapsed_ms),
    PHORM_INTRINSIC("timer_elapsed_s",    phorm_timer_elapsed_s),
    PHORM_INTRINSIC("sleep_ms",           phorm_sleep_ms),
    PHORM_INTRINSIC("actor_sleep_ms",     phorm_actor_sleep_ms),
    PHORM_INTRINSIC("__argc",             phorm_argc),   // os::args()
    PHORM_INTRINSIC("__argv",             phorm_argv),
    PHORM_INTRINSIC("on_signal",          phorm_on_signal),
    PHORM_INTRINSIC("_actor_profile_get", phorm_actor_profile_get),
    PHORM_INTRINSIC("_actor_profile_set", phorm_actor_profile_set),

    // No hash entries: hash() is an ordinary Phorm function in the `hash`
    // module, so it JIT-compiles and inlines like any other. Registering only
    // some of its types here leaves the rest (`umap<u64,V>`) uncompilable.

    // I/O (overloads distinguished by mangled name)
    // `const char*`: they only read the text (callable_registry's registerIoIntrinsics).
    PHORM_INTRINSIC("print@const char*",             phorm_print),
    PHORM_INTRINSIC("eprint@const char*",            phorm_eprint),
    PHORM_INTRINSIC("panic@const char*",             phorm_panic),
    PHORM_INTRINSIC("print@const char*@const char*", phorm_print2),

    // Error handlers
    PHORM_INTRINSIC("__enum_wrong_variant", phorm_enum_wrong_variant),

    // Environment (closure/coroutine parameter storage)
    PHORM_INTRINSIC("__env_alloc",    phorm_env_alloc),

    // Coroutine runtime
    PHORM_INTRINSIC("__coro_create",      phorm_coro_create),
    PHORM_INTRINSIC("__coro_resume",      phorm_coro_resume),
    PHORM_INTRINSIC("__coro_yield",       phorm_coro_yield),
    PHORM_INTRINSIC("__coro_status",      phorm_coro_status),
    PHORM_INTRINSIC("__coro_send",        phorm_coro_send),
    PHORM_INTRINSIC("__coro_recv",        phorm_coro_recv),
    PHORM_INTRINSIC("__coro_set_suspend", phorm_coro_set_suspend),

    // Closure runtime
    PHORM_INTRINSIC("__closure_create",    phorm_closure_create),
    PHORM_INTRINSIC("__destroy_closure",   phorm_destroy_closure),

    // Actor runtime
    PHORM_INTRINSIC("__actor_spawn",            phorm_actor_spawn),
    PHORM_INTRINSIC("__actor_send",             phorm_actor_send),
    PHORM_INTRINSIC("__actor_kill",             phorm_actor_kill),
    PHORM_INTRINSIC("__actor_self",             phorm_actor_self),
    PHORM_INTRINSIC("__actor_alive",            phorm_actor_alive),
    PHORM_INTRINSIC("__actor_wait",             phorm_actor_wait),
    PHORM_INTRINSIC("__actor_exit_reason",      phorm_actor_exit_reason),
    PHORM_INTRINSIC("__actor_preemption_count", phorm_actor_preemption_count),
    PHORM_INTRINSIC("__actor_monitor_install",  phorm_actor_monitor_install),
    PHORM_INTRINSIC("__actor_demonitor",        phorm_actor_demonitor),
    PHORM_INTRINSIC("__actor_receive",          phorm_actor_receive),
    PHORM_INTRINSIC("__actor_receive_tmo",      phorm_actor_receive_tmo),
    PHORM_INTRINSIC("__check_preempt",          phorm_actor_check_preempt),
    PHORM_INTRINSIC("__preempt_slow",           phorm_actor_preempt_cold),
#if defined(_WIN32)
    IntrinsicNative{"__preserve_thunk", (void*)kPhormPreserveThunkWin64, "kPhormPreserveThunkWin64", false},
    IntrinsicNative{"__preserve_thunk_v4", (void*)kPhormPreserveThunkV4Win64, "kPhormPreserveThunkV4Win64", false},
#else
    IntrinsicNative{"__preserve_thunk", (void*)kPhormPreserveThunkSysV, "kPhormPreserveThunkSysV", false},
    IntrinsicNative{"__preserve_thunk_v4", (void*)kPhormPreserveThunkV4SysV, "kPhormPreserveThunkV4SysV", false},
#endif
    PHORM_INTRINSIC("__actor_set_suspend",      phorm_actor_set_suspend),

    // Thread primitives
    PHORM_INTRINSIC("_thread_spawn",        phorm_thread_spawn),
    PHORM_INTRINSIC("_thread_join",         phorm_thread_join),
    PHORM_INTRINSIC("_thread_count",        phorm_thread_count),
    // Nothing for Mutex / CondVar: they reach the OS through ordinary FFI, so
    // the JIT calls them through the same extern path as any other foreign
    // function -- no dispatch-table entry to register.

    // File I/O
    PHORM_INTRINSIC("_file_open",       phorm_file_open),
    PHORM_INTRINSIC("_file_read",       phorm_file_read),
    PHORM_INTRINSIC("stdin_read",       phorm_stdin_read),
    PHORM_INTRINSIC("set_stdio_binary", phorm_set_stdio_binary),
    // Without this entry any function calling `set_autoflush` is JIT-ineligible and the
    // whole program falls back with "interpreter-only intrinsic".
    PHORM_INTRINSIC("set_autoflush",    phorm_set_autoflush),

    // LSP / compiler-as-library
    PHORM_COMPILER_INTRINSIC("compile_json",    phorm_compile_json),
    PHORM_COMPILER_INTRINSIC("resolve_module",  phorm_resolve_module),

    // Binary compile + accessors (underscore-prefixed; wrapped by Phorm `compile`).
    PHORM_COMPILER_INTRINSIC("_compile",                  phorm_compile),
    PHORM_COMPILER_INTRINSIC("_compile_at",               phorm_compile_at),
    PHORM_COMPILER_INTRINSIC("_compile_with_lsp",         phorm_compile_with_lsp),
    PHORM_COMPILER_INTRINSIC("_compile_ast_data",         phorm_compile_ast_data),
    PHORM_COMPILER_INTRINSIC("_compile_ast_size",         phorm_compile_ast_size),
    PHORM_COMPILER_INTRINSIC("_compile_diag_count",       phorm_compile_diag_count),
    PHORM_COMPILER_INTRINSIC("_compile_diag_severity",    phorm_compile_diag_severity),
    PHORM_COMPILER_INTRINSIC("_compile_diag_start_line",  phorm_compile_diag_start_line),
    PHORM_COMPILER_INTRINSIC("_compile_diag_start_col",   phorm_compile_diag_start_col),
    PHORM_COMPILER_INTRINSIC("_compile_diag_end_line",    phorm_compile_diag_end_line),
    PHORM_COMPILER_INTRINSIC("_compile_diag_end_col",     phorm_compile_diag_end_col),
    PHORM_COMPILER_INTRINSIC("_compile_diag_message",     phorm_compile_diag_message),
    PHORM_COMPILER_INTRINSIC("_compile_token_count",      phorm_compile_token_count),
    PHORM_COMPILER_INTRINSIC("_compile_token_kind",       phorm_compile_token_kind),
    PHORM_COMPILER_INTRINSIC("_compile_token_start_line", phorm_compile_token_start_line),
    PHORM_COMPILER_INTRINSIC("_compile_token_start_col",  phorm_compile_token_start_col),
    PHORM_COMPILER_INTRINSIC("_compile_token_end_line",   phorm_compile_token_end_line),
    PHORM_COMPILER_INTRINSIC("_compile_token_end_col",    phorm_compile_token_end_col),
    PHORM_COMPILER_INTRINSIC("_compile_token_text",       phorm_compile_token_text),
    PHORM_COMPILER_INTRINSIC("_compile_keyword_count",    phorm_compile_keyword_count),
    PHORM_COMPILER_INTRINSIC("_compile_keyword",          phorm_compile_keyword),
    PHORM_COMPILER_INTRINSIC("_compile_contextual_count", phorm_compile_contextual_count),
    PHORM_COMPILER_INTRINSIC("_compile_contextual",       phorm_compile_contextual),
    PHORM_COMPILER_INTRINSIC("_compile_type_name_count",  phorm_compile_type_name_count),
    PHORM_COMPILER_INTRINSIC("_compile_type_name",        phorm_compile_type_name),
    PHORM_INTRINSIC("_file_write",    phorm_file_write),
    PHORM_INTRINSIC("_file_close",    phorm_file_close),
    PHORM_INTRINSIC("_file_exists",   phorm_file_exists),
    PHORM_INTRINSIC("_file_size",     phorm_file_size),
    PHORM_INTRINSIC("_file_errno",    phorm_file_errno),
    PHORM_INTRINSIC("_strerror",      phorm_strerror),

    // Socket I/O
    PHORM_INTRINSIC("_listen",            phorm_listen),
    PHORM_INTRINSIC("_connect",           phorm_connect),
    PHORM_INTRINSIC("_accept",            phorm_accept),
    PHORM_INTRINSIC("_io_read",           phorm_io_read),
    PHORM_INTRINSIC("_io_read_tmo",       phorm_io_read_tmo),
    PHORM_INTRINSIC("_io_park_prepare",   phorm_io_park_prepare),
    PHORM_INTRINSIC("_io_park_wait",      phorm_io_park_wait),
    PHORM_INTRINSIC("_io_park_release",   phorm_io_park_release),
    PHORM_INTRINSIC("_io_park_cancel",    phorm_io_park_cancel),
    PHORM_INTRINSIC("_io_cancel_socket",  phorm_io_cancel_socket),
    PHORM_INTRINSIC("_actor_select_read", phorm_actor_select_read),
    PHORM_INTRINSIC("_io_write",          phorm_io_write),
    PHORM_INTRINSIC("_close_socket",      phorm_close_socket),
    PHORM_INTRINSIC("_shutdown_socket",   phorm_shutdown_socket),
    PHORM_INTRINSIC("_io_strerror",       phorm_io_strerror),
    PHORM_INTRINSIC("_setsockopt",        phorm_setsockopt),

    // Async I/O
    PHORM_INTRINSIC("_io_accept_async", phorm_io_accept_async),
    PHORM_INTRINSIC("_io_read_async",   phorm_io_read_async),
    PHORM_INTRINSIC("_io_write_async",  phorm_io_write_async),
    PHORM_INTRINSIC("_io_poll_start",   phorm_io_poll_start),
    PHORM_INTRINSIC("_io_poll_tag",     phorm_io_poll_tag),
    PHORM_INTRINSIC("_io_poll_socket",  phorm_io_poll_socket),
    PHORM_INTRINSIC("_io_poll_bytes",   phorm_io_poll_bytes),

    // Comptime reflection / macro intrinsics. Shims live at the end of
    // interpreter_intrinsics.cpp ; each duplicates the corresponding
    // Interpreter::intrinsic_* body's logic with Win64 ABI args/return.
    // Without these entries the registry leaves entries[funcId] null,
    // the self-emitter bails on CALL with "interpreter-only intrinsic",
    // and the Phorm wrapper falls back to FASM then to a trampoline.
    PHORM_COMPILER_INTRINSIC("_decl_kind",                 phorm_decl_kind),
    PHORM_COMPILER_INTRINSIC("_decl_name",                 phorm_decl_name),
    PHORM_COMPILER_INTRINSIC("_decl_rename",               phorm_decl_rename),
    PHORM_COMPILER_INTRINSIC("_decl_param_count",          phorm_decl_param_count),
    PHORM_COMPILER_INTRINSIC("_decl_param_name",           phorm_decl_param_name),
    PHORM_COMPILER_INTRINSIC("_decl_param_type",           phorm_decl_param_type),
    PHORM_COMPILER_INTRINSIC("_decl_body_stmt_count",      phorm_decl_body_stmt_count),
    PHORM_COMPILER_INTRINSIC("_decl_body_stmt",            phorm_decl_body_stmt),
    PHORM_COMPILER_INTRINSIC("_decl_body",                 phorm_decl_body),
    PHORM_COMPILER_INTRINSIC("_decl_return_type",          phorm_decl_return_type),
    PHORM_COMPILER_INTRINSIC("_decl_field_count",          phorm_decl_field_count),
    PHORM_COMPILER_INTRINSIC("_decl_field_name",           phorm_decl_field_name),
    PHORM_COMPILER_INTRINSIC("_decl_field_type",           phorm_decl_field_type),
    PHORM_COMPILER_INTRINSIC("_decl_variant_count",        phorm_decl_variant_count),
    PHORM_COMPILER_INTRINSIC("_decl_variant_name",         phorm_decl_variant_name),
    PHORM_COMPILER_INTRINSIC("_decl_variant_has_payload",  phorm_decl_variant_has_payload),
    PHORM_COMPILER_INTRINSIC("_decl_variant_payload_type", phorm_decl_variant_payload_type),
    PHORM_COMPILER_INTRINSIC("_decl_type_param_count",     phorm_decl_type_param_count),
    PHORM_COMPILER_INTRINSIC("_decl_type_param_name",      phorm_decl_type_param_name),
    PHORM_COMPILER_INTRINSIC("_decl_value_param_count",    phorm_decl_value_param_count),
    PHORM_COMPILER_INTRINSIC("_decl_value_param_name",     phorm_decl_value_param_name),
    PHORM_COMPILER_INTRINSIC("_decl_tag_type",             phorm_decl_tag_type),
    PHORM_COMPILER_INTRINSIC("_type_kind",                 phorm_type_kind),
    PHORM_COMPILER_INTRINSIC("_type_name",                 phorm_type_name),
    PHORM_COMPILER_INTRINSIC("_type_field_count",          phorm_type_field_count),
    PHORM_COMPILER_INTRINSIC("_type_field_name",           phorm_type_field_name),
    PHORM_COMPILER_INTRINSIC("_type_field_type",           phorm_type_field_type),
    PHORM_COMPILER_INTRINSIC("compile_error",              phorm_compile_error),
    PHORM_COMPILER_INTRINSIC("gensym",                     phorm_gensym),

    // Syntax-literal construction + parse_* + comptime context.
    PHORM_COMPILER_INTRINSIC("__syn_int_lit",       phorm_syn_int_lit),
    PHORM_COMPILER_INTRINSIC("__syn_str_lit",       phorm_syn_str_lit),
    PHORM_COMPILER_INTRINSIC("__syn_float_lit",     phorm_syn_float_lit),
    PHORM_COMPILER_INTRINSIC("__syn_bool_lit",      phorm_syn_bool_lit),
    PHORM_COMPILER_INTRINSIC("__syn_list_lit",      phorm_syn_list_lit),
    PHORM_COMPILER_INTRINSIC("__syn_str_list_lit",  phorm_syn_str_list_lit),
    PHORM_COMPILER_INTRINSIC("expected_type",       phorm_expected_type),
    PHORM_COMPILER_INTRINSIC("_type_has_trait",     phorm_type_has_trait),
    PHORM_COMPILER_INTRINSIC("module_has_sig",      phorm_module_has_sig),
    PHORM_COMPILER_INTRINSIC("module_has_sig_text", phorm_module_has_sig_text),
    PHORM_COMPILER_INTRINSIC("module_alias_module", phorm_module_alias_module),
    PHORM_COMPILER_INTRINSIC("module_dir_path",     phorm_module_dir_path),
    PHORM_COMPILER_INTRINSIC("parse_expr",          phorm_parse_expr),
    PHORM_COMPILER_INTRINSIC("parse_stmt",          phorm_parse_stmt),
    PHORM_COMPILER_INTRINSIC("parse_type",          phorm_parse_type),
    PHORM_COMPILER_INTRINSIC("is_valid",            phorm_syntax_is_valid),
    PHORM_COMPILER_INTRINSIC("__syn_instantiate",   phorm_syn_instantiate),

    // _compile_* dump intrinsics. Their phorm_compile_* C shims live in
    // lsp_intrinsics.cpp ; they're already extern "C" + Win64-ABI.
    PHORM_COMPILER_INTRINSIC("_compile_verify",     phorm_compile_verify),

    // Pipeline-timing intrinsics (compiler.phorm print_timings/reset_timings).
    PHORM_COMPILER_INTRINSIC("_print_timings",          phorm_print_timings),
    PHORM_COMPILER_INTRINSIC("_reset_timings",          phorm_reset_timings),
    PHORM_COMPILER_INTRINSIC("_compile_session_open",   phorm_compile_session_open),
    PHORM_COMPILER_INTRINSIC("_compile_session_close",  phorm_compile_session_close),
};

// Natives registered by ADDRESS, not by an intrinsic name: a handle type's lifecycle
// (CallableRegistry's handle registration), one callable per closure / coroutine type. No
// name, so findIntrinsicNative never answers with one; findIntrinsicNativeByAddress does.
const IntrinsicNative kAddressOnlyNatives[] = {
    IntrinsicNative{nullptr, (void*)&phorm_copy_closure, "phorm_copy_closure", false},
    IntrinsicNative{nullptr, (void*)&phorm_coro_destroy, "phorm_coro_destroy", false},
    // The foreign-pointer pair: `__bind_foreign` (every `F(addr)` cast) and `c_callback`
    // (registered once per function_ptr type).
    IntrinsicNative{nullptr, (void*)&phorm_bind_foreign_ptr, "phorm_bind_foreign_ptr", false},
    IntrinsicNative{nullptr, (void*)&phorm_c_callback, "phorm_c_callback", false},
};

// ISymbol index of each entry's name -> the entry. A name registered twice is a broken table.
const std::unordered_map<uint32_t, const IntrinsicNative*>& byName() {
    static const std::unordered_map<uint32_t, const IntrinsicNative*> map = [] {
        std::unordered_map<uint32_t, const IntrinsicNative*> m;
        m.reserve(std::size(kIntrinsicNatives));
        for (const IntrinsicNative& n : kIntrinsicNatives)
            if (!m.emplace(ISymbol::intern(n.name).index(), &n).second)
                throw std::runtime_error(std::string("intrinsic native '") + n.name +
                                         "' is registered twice");
        return m;
    }();
    return map;
}

}  // namespace

const IntrinsicNative* findIntrinsicNative(ISymbol mangledName, ISymbol shortName) {
    const auto& map = byName();
    auto it = map.find(mangledName.index());
    if (it == map.end()) it = map.find(shortName.index());
    return it == map.end() ? nullptr : it->second;
}

const IntrinsicNative* findIntrinsicNativeByAddress(const void* addr) {
    static const std::unordered_map<const void*, const IntrinsicNative*> map = [] {
        std::unordered_map<const void*, const IntrinsicNative*> m;
        for (const IntrinsicNative& n : kIntrinsicNatives) m.emplace(n.addr, &n);
        for (const IntrinsicNative& n : kAddressOnlyNatives) m.emplace(n.addr, &n);
        return m;
    }();
    auto it = map.find(addr);
    return it == map.end() ? nullptr : it->second;
}

std::vector<const IntrinsicNative*> allIntrinsicNatives() {
    std::vector<const IntrinsicNative*> out;
    for (const IntrinsicNative& n : kIntrinsicNatives) out.push_back(&n);
    for (const IntrinsicNative& n : kAddressOnlyNatives) out.push_back(&n);
    return out;
}
