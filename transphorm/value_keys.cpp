#include <transphorm/value_keys.h>

#include <functional>
#include <utility>

const std::string& ValueKey::text() const {
    static const std::string none;
    return node_ ? node_->text : none;
}

ValueKey ValueKeyPool::intern(std::string_view text) {
    if (text.empty()) return ValueKey{};
    if (const ValueKey known = find(text); !known.empty()) return known;
    ValueKeyNode& node = nodes_.emplace_back();
    node.text = text;
    byText_.emplace(node.text, &node);
    return ValueKey{&node};
}

ValueKey ValueKeyPool::find(std::string_view text) const {
    const auto it = byText_.find(text);
    return it == byText_.end() ? ValueKey{} : ValueKey{it->second};
}

const AccessPath* ValueKeyPool::path(std::vector<ValueKey> steps, std::vector<long long> offsets) {
    size_t hash = steps.size();
    for (ValueKey s : steps) hash = hash * 31 + std::hash<const void*>{}(s.node());
    const AccessPath* sameSteps = nullptr;
    const auto [first, last] = bySteps_.equal_range(hash);
    for (auto it = first; it != last; ++it) {
        if (it->second->steps != steps) continue;
        if (it->second->offsets == offsets) return it->second;
        sameSteps = it->second->sameSteps;
    }
    AccessPath& made = paths_.emplace_back();
    made.steps = std::move(steps);
    made.offsets = std::move(offsets);
    made.sameSteps = sameSteps ? sameSteps : &made;
    bySteps_.emplace(hash, &made);
    return &made;
}
