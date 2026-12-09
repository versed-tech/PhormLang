#include <transphorm/aot_c_header.h>

#include <transphorm/callable_registry.h>
#include <transphorm/symbols.h>
#include <transphorm/type_registry.h>

#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// The C spelling of a Phorm primitive. Phorm's `int` is 32 bits on every platform, as are the
// sized types; the C-compatible aliases name the C types they stand for.
std::string cPrimitive(ISymbol name) {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"void", "void"},           {"bool", "bool"},
        {"char", "char"},           {"int", "int32_t"},
        {"i8", "int8_t"},           {"i16", "int16_t"},
        {"i32", "int32_t"},         {"i64", "int64_t"},
        {"u8", "uint8_t"},          {"u16", "uint16_t"},
        {"u32", "uint32_t"},        {"u64", "uint64_t"},
        {"size_t", "size_t"},       {"float", "float"},
        {"double", "double"},       {"f32", "float"},
        {"f64", "double"},          {"short", "short"},
        {"long", "long"},           {"longlong", "long long"},
        {"uchar", "unsigned char"}, {"ushort", "unsigned short"},
        {"uint", "unsigned int"},   {"ulong", "unsigned long"},
        {"ulonglong", "unsigned long long"},
    };
    auto it = kMap.find(name.c_str());
    if (it == kMap.end())
        throw std::runtime_error(std::string("aot: C header: no C spelling for the primitive '") +
                                 name.c_str() + "'");
    return it->second;
}

// `s` made a C identifier: every character outside [A-Za-z0-9_] becomes '_' (a specialization's
// `Box<int>` is `Box_int_`).
std::string cIdentifier(const std::string& s) {
    std::string out;
    for (char c : s) out += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
    return out;
}

std::string upper(const std::string& s) {
    std::string out;
    for (char c : s) out += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}

struct CHeaderBuilder {
    const TypeRegistry& types;
    ISymbol module;

    std::vector<const TypeInfo*> declared;   // every struct / enum / union named, first-seen order
    std::unordered_set<const TypeInfo*> declaredSet;
    std::vector<const TypeInfo*> enums;      // payload-free, as their tag
    std::vector<const TypeInfo*> defined;    // full struct definitions, dependencies first
    std::unordered_set<const TypeInfo*> visitedStructs;
    std::vector<const TypeInfo*> fnPtrs;     // a typedef each, components first
    std::unordered_map<const TypeInfo*, std::string> fnPtrName;

    // The C name of a struct, enum or union: its own for one of this module or a builtin, else
    // prefixed by its module, so two modules' `State` stay apart.
    std::string nameOf(const TypeInfo* t) const {
        const std::string own = cIdentifier(t->name.c_str());
        if (t->module == module || t->module == sym::BUILTIN || t->module == sym::NO_MODULE) return own;
        return cIdentifier(t->module.c_str()) + "_" + own;
    }

    void declare(const TypeInfo* t) {
        if (declaredSet.insert(t).second) declared.push_back(t);
    }

    static bool isPayloadFreeEnum(const TypeInfo* t) {
        return t->kind == TypeInfo::Kind::ENUM && t->base && !t->hasPayload();
    }

    // What `t` brings into the header when a value of it crosses.
    void visit(TypeInfo::ConstPointer t) {
        switch (t->kind) {
        case TypeInfo::Kind::CONST_:
            visit(t->base);
            return;
        case TypeInfo::Kind::PRIMITIVE:
            return;
        case TypeInfo::Kind::POINTER:
            visitPointee(t->base);
            return;
        case TypeInfo::Kind::BUFFER:
            visit(t->base);
            return;
        case TypeInfo::Kind::STRUCT:
            visitStruct(t);
            return;
        case TypeInfo::Kind::ENUM:
            if (!isPayloadFreeEnum(t))
                throw std::logic_error(std::string("aot: C header: '") + t->name.c_str() +
                                       "' by value is not a C type");
            if (declaredSet.insert(t).second) enums.push_back(t);
            return;
        case TypeInfo::Kind::FUNCTION_PTR:
            visitFunctionPtr(t);
            return;
        default:
            throw std::logic_error(std::string("aot: C header: '") + t->name.c_str() +
                                   "' by value is not a C type");
        }
    }

    // A pointer's target: a C type is defined in full, so a caller can reach its fields; a struct
    // or enum C cannot hold is declared opaque; anything else C cannot name (a closure, a handle)
    // leaves the pointer a `void *`, in decl.
    void visitPointee(TypeInfo::ConstPointer type) {
        const TypeInfo* t = type->unwrap();
        if (t->kind == TypeInfo::Kind::STRUCT) {
            if (aotWhyNotCType(types, type, false).empty()) visitStruct(t);
            else declare(t);
            return;
        }
        if (t->kind == TypeInfo::Kind::ENUM) {
            if (isPayloadFreeEnum(t)) visit(type);
            else declare(t);
            return;
        }
        if (t->kind == TypeInfo::Kind::PRIMITIVE || t->kind == TypeInfo::Kind::POINTER ||
            t->kind == TypeInfo::Kind::BUFFER || t->kind == TypeInfo::Kind::FUNCTION_PTR)
            visit(type);
    }

    void visitStruct(const TypeInfo* t) {
        declare(t);
        if (!visitedStructs.insert(t).second) return;
        for (size_t i = 0; i < t->fields.size(); ++i) visit(t->fields.types[i]);
        defined.push_back(t);   // after every struct it holds by value
    }

    void visitFunctionPtr(const TypeInfo* t) {
        if (fnPtrName.count(t)) return;
        for (const auto& component : t->fields.types)
            if (component) visit(component);
        fnPtrName[t] = cIdentifier(module.c_str()) + "_fn" + std::to_string(fnPtrs.size());
        fnPtrs.push_back(t);
    }

    // The C declaration of `name` with type `t`: "int32_t x", "const char *s", "int32_t a[4]",
    // or with an empty name, the type alone.
    std::string decl(TypeInfo::ConstPointer t, const std::string& name) const {
        auto join = [&](const std::string& base) { return name.empty() ? base : base + " " + name; };
        switch (t->kind) {
        case TypeInfo::Kind::CONST_:
            if (t->base->unwrap()->kind == TypeInfo::Kind::POINTER && t->base->kind != TypeInfo::Kind::CONST_)
                return decl(t->base, name.empty() ? "const" : "const " + name);
            return "const " + decl(t->base, name);
        case TypeInfo::Kind::PRIMITIVE:
            return join(cPrimitive(t->name));
        case TypeInfo::Kind::POINTER: {
            const TypeInfo* pointee = t->base->unwrap();
            const bool named = pointee->kind == TypeInfo::Kind::STRUCT || pointee->kind == TypeInfo::Kind::ENUM ||
                               pointee->kind == TypeInfo::Kind::PRIMITIVE || pointee->kind == TypeInfo::Kind::POINTER ||
                               pointee->kind == TypeInfo::Kind::BUFFER || pointee->kind == TypeInfo::Kind::FUNCTION_PTR;
            if (!named) return join("void *");
            if (pointee->kind == TypeInfo::Kind::BUFFER) return decl(t->base, "(*" + name + ")");
            return decl(t->base, "*" + name);
        }
        case TypeInfo::Kind::BUFFER:
            return decl(t->base, name + "[" + std::to_string(t->elementCount()) + "]");
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM:
            return join(nameOf(t));
        case TypeInfo::Kind::FUNCTION_PTR:
            return join(fnPtrName.at(t));
        default:
            throw std::logic_error(std::string("aot: C header: no C declaration for '") +
                                   t->name.c_str() + "'");
        }
    }

    // A parameter list from a signature's parameter types: "(void)" when there are none.
    std::string params(const TypeInfo::Signature& sig, const std::vector<ISymbol>* names) const {
        const bool nullary = sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID;
        if (sig.size() < 2 || nullary) return "(void)";
        std::string out = "(";
        for (size_t i = 1; i < sig.size(); ++i) {
            if (i > 1) out += ", ";
            const std::string pname = names && i - 1 < names->size() ? cIdentifier((*names)[i - 1].c_str()) : "";
            out += decl(sig[i], pname);
        }
        return out + ")";
    }
};

}  // namespace

std::string aotCHeader(const TypeRegistry& types, ISymbol module,
                       const std::vector<AotExport>& exports, const std::string& library) {
    CHeaderBuilder b{types, module, {}, {}, {}, {}, {}, {}, {}};
    for (const AotExport& ex : exports)
        for (const auto& t : ex.callable->signature)
            if (t) b.visit(t);

    const std::string mod = cIdentifier(module.c_str());
    const std::string guard = "PHORM_" + upper(mod) + "_H";
    const std::string check = "PHORM_" + upper(mod) + "_CHECK";
    std::string h;
    h += "/* " + mod + ".h -- the C interface of " + library + ", written by `phorm --aot-shared`.\n";
    h += "   Do not edit: it is generated from module '" + std::string(module.c_str()) + "'. */\n";
    h += "#ifndef " + guard + "\n#define " + guard + "\n\n";
    h += "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n";
    h += "#ifdef __cplusplus\nextern \"C\" {\n#define " + check + "(c, m) static_assert(c, m)\n";
    h += "#else\n#define " + check + "(c, m) _Static_assert(c, m)\n#endif\n\n";

    std::vector<const TypeInfo*> structs;
    for (const TypeInfo* t : b.declared)
        if (!CHeaderBuilder::isPayloadFreeEnum(t)) structs.push_back(t);
    if (!structs.empty()) {
        for (const TypeInfo* t : structs)
            h += "typedef struct " + b.nameOf(t) + " " + b.nameOf(t) + ";\n";
        h += "\n";
    }
    for (const TypeInfo* t : b.enums) {
        h += "/* A Phorm enum: its tag, each variant numbered in declaration order. */\n";
        h += "typedef " + b.decl(t->base, b.nameOf(t)) + ";\n";
        h += "enum {";
        for (size_t i = 0; i < t->fields.size(); ++i)
            h += std::string(i ? ", " : " ") + b.nameOf(t) + "_" + cIdentifier(t->fields.names[i].c_str()) +
                 " = " + std::to_string(i);
        h += " };\n\n";
    }
    for (const TypeInfo* t : b.fnPtrs) {
        const std::string name = b.fnPtrName.at(t);
        h += "typedef " + b.decl(t->fields.types[0], "(*" + name + ")" + b.params(t->fields.types, nullptr)) + ";\n";
    }
    if (!b.fnPtrs.empty()) h += "\n";
    for (const TypeInfo* t : b.defined) {
        const std::string name = b.nameOf(t);
        h += "struct " + name + " {\n";
        for (size_t i = 0; i < t->fields.size(); ++i)
            h += "    " + b.decl(t->fields.types[i], cIdentifier(t->fields.names[i].c_str())) + ";\n";
        h += "};\n";
        // Phorm lays the struct out; a C compiler that disagrees stops here, not in a call.
        h += check + "(sizeof(" + name + ") == " + std::to_string(t->size) + ", \"" + name +
             ": its size differs from Phorm's\");\n";
        for (size_t i = 0; i < t->fields.size(); ++i) {
            const std::string field = cIdentifier(t->fields.names[i].c_str());
            h += check + "(offsetof(" + name + ", " + field + ") == " + std::to_string(t->fields.offsets[i]) +
                 ", \"" + name + "." + field + ": its offset differs from Phorm's\");\n";
        }
        h += "\n";
    }

    h += "/* Initializes the library; any number of calls. 0, or 1 with the reason on stderr. Every\n";
    h += "   export initializes it on its first call, so calling this is optional. */\n";
    h += "int " + mod + "_init(void);\n";
    h += "/* Shuts the library down for good: stops its actors and threads, runs its exit hooks.\n";
    h += "   No export may be called after it. */\n";
    h += "void " + mod + "_shutdown(void);\n\n";
    for (const AotExport& ex : exports) {
        const TypeInfo::Signature& sig = ex.callable->signature;
        h += b.decl(sig[0], ex.name + b.params(sig, &ex.paramNames)) + ";\n";
    }
    h += "\n#ifdef __cplusplus\n}\n#endif\n\n#endif\n";
    return h;
}

void writeAotCHeader(const TypeRegistry& types, ISymbol module,
                     const std::vector<AotExport>& exports, const std::string& library,
                     const std::filesystem::path& header) {
    std::ofstream out(header, std::ios::binary | std::ios::trunc);
    out << aotCHeader(types, module, exports, library);
    if (!out) throw std::runtime_error("aot: could not write " + header.string());
}
