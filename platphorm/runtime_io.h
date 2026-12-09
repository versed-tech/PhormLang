#pragma once

// ============================================================================
// Runtime I/O — File, socket, and async I/O functions for JIT/AOT
// ============================================================================
// These are extern "C" wrappers around C stdio and IoBackend functions.
// The interpreter calls these indirectly via intrinsic handlers;
// JIT/AOT call them directly via the dispatch table.

#include <cstdint>
#include <cstddef>

// IoCompletion tag values (must match enum IoCompletion in io.phorm)
constexpr uint8_t IO_TAG_ACCEPT       = 0;
constexpr uint8_t IO_TAG_ACCEPT_ERROR = 1;
constexpr uint8_t IO_TAG_READ         = 2;
constexpr uint8_t IO_TAG_READ_ERROR   = 3;
constexpr uint8_t IO_TAG_WRITE        = 4;
constexpr uint8_t IO_TAG_WRITE_ERROR  = 5;
constexpr uint8_t IO_TAG_CONNECT      = 6;
constexpr uint8_t IO_TAG_CONNECT_ERROR= 7;
constexpr uint8_t IO_TAG_CLOSE        = 8;

#ifdef __cplusplus
extern "C" {
#endif

// File I/O
void*    phorm_file_open(const char* path, const char* mode);
int32_t  phorm_file_read(void* fp, void* buf, size_t size);
// Blocking read from process stdin. Returns bytes read (>=0), 0 on EOF, -errno on error.
int32_t  phorm_stdin_read(void* buf, size_t size);
// Switch stdin/stdout to binary mode on Windows (no-op on POSIX).
// Required before LSP-style framed I/O over stdio — text-mode CRLF
// translation corrupts `Content-Length: N` payloads.
void     phorm_set_stdio_binary();
int32_t  phorm_file_write(void* fp, const void* buf, size_t size);
void     phorm_file_close(void* fp);
int32_t  phorm_file_exists(const char* path);
int64_t  phorm_file_size(void* fp);
int32_t  phorm_file_errno();
const char* phorm_strerror(int errnum);

// Socket I/O
int64_t  phorm_listen(const char* address, int port);
int64_t  phorm_connect(const char* host, int port);
int64_t  phorm_accept(int64_t sock);
int32_t  phorm_io_read(int64_t sock, void* buf, size_t size);
int32_t  phorm_io_read_tmo(int64_t sock, void* buf, size_t size, int64_t timeout_ms);
// End every I/O in flight on `sock` NOW, from a different actor or thread than the waiter:
// the abandoned read fails or sees end of stream. The socket stays open for its owner to
// close. 1 = issued, 0 = nothing in flight (Windows) or the shutdown failed (Linux).
int32_t  phorm_io_cancel_socket(int64_t sock);
// Caller-issued I/O parking. The runtime does
// not know what the I/O is: a library issues its own overlapped call / read and
// uses these only to wait without blocking a worker. Same return encoding as
// phorm_io_read_tmo: >=0 progress, -1 submit failure or non-actor caller,
// -2 deadline expired.
int64_t  phorm_io_park_prepare(int64_t handle);
void     phorm_io_park_release(int64_t token);
// Wake a parked waiter NOW by cancelling the I/O it is parked on, from a
// DIFFERENT fiber. 1 = a cancellation was issued, 0 = nothing to cancel. The
// woken wait reports zero progress, which is also what end-of-file looks like.
int32_t  phorm_io_park_cancel(int64_t token);
int32_t  phorm_io_park_wait(int64_t token, int64_t timeout_ms);
// phorm_io_park_wait's answer outside an actor. A value no failure can take: an OS failure is
// -(its error code), and codes are positive. io.phorm names it IO_PARK_NOT_AN_ACTOR.
constexpr int32_t kIoParkNotAnActor = INT32_MIN;
// Interpreter-path submit for the same wait: the interpreter cannot suspend
// inside a C++ frame, so it submits here and yields at the IR dispatch
// boundary. 2 = already complete (staged in the WaitSet), 1 = parked, 0 = failed.
int32_t  phorm_actor_submit_park(int64_t token, int64_t timeout_ms, int64_t actorPtr);
void     phorm_io_park_discard(int64_t token);
// v1.2 multiplex primitive — wait on socket bytes, mailbox message, or
// idle timer. See runtime_io.cpp for the int32 return-value encoding
// (bytes / -1 Message / -2 Timeout / <-2 errno).
int32_t  phorm_actor_select_read(int64_t sock, void* buf, size_t size, int64_t idle_ms);
int32_t  phorm_io_write(int64_t sock, const void* buf, size_t size);
void     phorm_close_socket(int64_t sock);
void     phorm_shutdown_socket(int64_t sock, int how);  // 0=recv, 1=send, 2=both
int32_t  phorm_setsockopt(int64_t sock, int level, int optname, uint8_t* optval, int optlen);

// Async I/O
int32_t  phorm_io_accept_async(int64_t sock);
int32_t  phorm_io_read_async(int64_t sock, void* buf, size_t size);
int32_t  phorm_io_write_async(int64_t sock, const void* buf, size_t size);

// Socket error message
const char* phorm_io_strerror(int errorCode);

// Async I/O poll results
size_t   phorm_io_poll_start(int timeoutMs);
uint8_t  phorm_io_poll_tag(size_t index);
int64_t  phorm_io_poll_socket(size_t index);
int32_t  phorm_io_poll_bytes(size_t index);

// Actor-aware async I/O submission (actorPtr is RuntimeActor*, no map lookup).
int32_t  phorm_actor_submit_accept(int64_t sock, int64_t actorPtr);
int32_t  phorm_actor_submit_read(int64_t sock, void* buf, size_t size, int64_t actorPtr);
int32_t  phorm_actor_submit_read_tmo(int64_t sock, void* buf, size_t size,
                                       int64_t timeout_ms, int64_t actorPtr);
// Returns 2 (mailbox already non-empty, skip yield), 1 (IO in flight),
// or 0 (submit failed synchronously, error pre-staged in WaitSet).
// See runtime_io.cpp for the encoding rationale.
int32_t  phorm_actor_submit_select_read(int64_t sock, void* buf, size_t size,
                                          int64_t idle_ms, int64_t actorPtr);
int32_t  phorm_actor_submit_write(int64_t sock, const void* buf, size_t size, int64_t actorPtr);
int32_t  phorm_actor_submit_connect(const char* host, int port, int64_t actorPtr);

#ifdef __cplusplus
}
#endif
