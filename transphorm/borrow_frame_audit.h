#pragma once

#include <transphorm/source_location.h>   // SourceLocation (held by value)

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// PHORM_VERIFY: the borrow check's rule for where a temporary dies, asserted against the
// code IRGen emits for it. For each owned temporary of a
// function, both name the expression that makes it and the node whose scope destroys it;
// after IRGen finishes the function, each of its temporaries must be one the check had, in
// the same frame.

struct CallableInfo;
struct Node;

// One temporary: where it is made, and the node opening the frame it dies at the end of. A
// frame a `return` opens (`leaves`) ends with every scope open at the return, which is the
// same moment: it matches any scope opened before the return statement began.
struct BorrowTempFrame {
    SourceLocation maker;
    SourceLocation frame;
    std::string makerKind;   // the making node's kind, for the finding
    std::string frameKind;   // the opening node's kind, for the finding
    bool leaves = false;
    // IRGen's: taken over by an inlined callee's by-value parameter whose address the body
    // never takes, and dropped when the expansion ends -- before the statement's end, which no
    // pointer can observe (nothing ever had its address). Any later frame the check names holds.
    bool earlyUnaddressed = false;
};

// IRGen's side, for the function being generated. A temporary IRGen holds in a slot dies with
// its scope; one it holds in a register (pending) is dropped at the end of a statement.
struct BorrowFrameAudit {
    std::vector<std::pair<const Node*, int64_t>> temps;   // maker, owning scope id
    std::unordered_map<int64_t, const Node*> openers;     // scope id -> the node that opened it
    std::vector<std::pair<const Node*, const Node*>> dropped;   // maker, the dropping statement
    std::vector<const Node*> earlyUnaddressed;   // makers (see BorrowTempFrame)
};

// True under PHORM_VERIFY with the borrow check on.
bool borrowFrameAuditEnabled();

// The check's answer for `fn`, kept on it until IRGen generates it.
void recordBorrowTempFrames(CallableInfo* fn, std::vector<BorrowTempFrame> frames);

// IRGen's answer for `fn` (named `name` in a finding), compared with the check's; each
// difference is a PHORM_VERIFY finding. A function the check never saw is not compared; one it
// saw must have had a node opening every scope (`unopened` counts temporaries in one without).
void auditBorrowTempFrames(const CallableInfo* fn, const std::string& name,
                           const std::vector<BorrowTempFrame>& emitted, size_t unopened);
