#pragma once

#include <climits>
#include <cstddef>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// The value keys of the inline price's value numbering (InlineCostRun, type_checker.cpp): texts,
// each held once in a pool that lives for one walk. A key is a pointer to its text, so equal keys
// are equal pointers, and copying the walk's state at a branch copies pointers, not strings.

struct ValueKeyNode {
    static constexpr int notALoad = INT_MIN;

    std::string text;
    const ValueKeyNode* handle = nullptr;   // the short key standing for this one as an operand
    const ValueKeyNode* names = nullptr;    // for such a handle: the key it stands for
    int pureId = -1;                        // a pure operation's bit, once it has one
    int loadCharge = notALoad;              // a load's value: what the load was charged to
    bool stringLiteral = false;
    bool freshAlloc = false;                // the result of an allocation call
};

class ValueKey {
public:
    ValueKey() = default;
    explicit ValueKey(const ValueKeyNode* node) : node_(node) {}

    const ValueKeyNode* node() const { return node_; }
    const std::string& text() const;
    bool empty() const { return node_ == nullptr; }
    size_t size() const { return node_ ? node_->text.size() : 0; }
    // The character at `i`; '\0' at the end and past it.
    char at(size_t i) const { return i < size() ? node_->text[i] : '\0'; }
    bool startsWith(std::string_view prefix) const { return text().compare(0, prefix.size(), prefix) == 0; }
    bool is(std::string_view s) const { return text() == s; }

    bool operator==(ValueKey o) const { return node_ == o.node_; }
    bool operator!=(ValueKey o) const { return node_ != o.node_; }

private:
    const ValueKeyNode* node_ = nullptr;    // null: the empty text
};

// The path from a base to the bytes an access names, one step per member, index or dereference.
// `sameSteps` is equal for two paths exactly when their steps are.
struct AccessPath {
    std::vector<ValueKey> steps;      // ".field", "[#literal]", "[<value key>]", "*"
    std::vector<long long> offsets;   // per step: a field's byte offset, else -1
    const AccessPath* sameSteps = nullptr;
};

class ValueKeyPool {
public:
    ValueKeyPool() = default;
    ValueKeyPool(const ValueKeyPool&) = delete;
    ValueKeyPool& operator=(const ValueKeyPool&) = delete;

    ValueKey intern(std::string_view text);
    // The key with this text, or the empty key when nothing has made it.
    ValueKey find(std::string_view text) const;
    // The key whose text is `parts` one after another.
    template <class... Parts>
    ValueKey make(const Parts&... parts) {
        scratch_.clear();
        (append(parts), ...);
        return intern(scratch_);
    }
    // A key this pool made, to set its facts.
    ValueKeyNode& facts(ValueKey k) { return const_cast<ValueKeyNode&>(*k.node()); }

    const AccessPath* path(std::vector<ValueKey> steps, std::vector<long long> offsets);

private:
    void append(std::string_view s) { scratch_ += s; }
    void append(ValueKey k) { scratch_ += k.text(); }
    void append(long long n) { scratch_ += std::to_string(n); }

    std::string scratch_;
    std::deque<ValueKeyNode> nodes_;    // a deque: a node keeps its address
    std::unordered_map<std::string_view, const ValueKeyNode*> byText_;
    std::deque<AccessPath> paths_;
    std::unordered_multimap<size_t, const AccessPath*> bySteps_;
};
