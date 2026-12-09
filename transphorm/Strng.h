#pragma once

#include <ostream>
#include <string_view>
#include <vector>
#include <initializer_list>

class Strng {
public:
	using AllocFunc = void* (*)(size_t size);
	using FreeFunc = void(*)(void* ptr);

	static void setAllocator(AllocFunc alloc, FreeFunc dealloc) noexcept;

	// Bit 15 marks SSO; the 15 bits below it hold the length.
	static constexpr size_t max_size = static_cast<unsigned short>((1 << 15) - 1);
	static constexpr size_t is_sso = static_cast<unsigned short>(1 << 15);
	static constexpr size_t sso_max = static_cast<unsigned short>(13);

	Strng();

	Strng(const char* str);

	Strng(const char* str, size_t n);

	Strng(const Strng& rhs);

	Strng(Strng&& rhs) noexcept;

	const char* c_str() const;
	operator const char* ();
	operator std::string_view() const { return std::string_view(c_str(), size()); }

	bool empty() const;

	size_t size() const;
	Strng substr(size_t start, size_t length) const;
	void reserve(size_t new_cap);
	void append(const char* str, size_t len);
	void appendBytes(const char* src, size_t add_len);   // the += core: exactly add_len bytes
	void clear();
	size_t hash() const;
	bool isSSO() const;
	bool isHeapAllocated() const;  // True for heap-allocated (non-SSO)

	// String search
	size_t find(char c, size_t pos) const;
	size_t find(const char* s, size_t pos) const;
	size_t find(std::string_view sv, size_t pos) const;

	// String prefix check
	bool starts_with(const char* prefix) const;
	bool starts_with(std::string_view prefix) const;

	static constexpr size_t npos = static_cast<size_t>(-1);

	~Strng();

	Strng& operator=(const Strng& rhs);
	Strng& operator=(Strng&& rhs) noexcept;

	Strng& operator+=(const Strng& rhs);
	Strng& operator+=(const char* rhs);
	Strng& operator+=(char ch);

	friend Strng operator+(Strng lhs, const Strng& rhs) { return lhs += rhs; }
	friend Strng operator+(Strng lhs, const char* rhs) { return lhs += rhs; }
	friend Strng operator+(Strng lhs, char ch) { return lhs += ch; }
	friend Strng operator+(const char* lhs, const Strng& rhs);
	friend Strng operator+(char ch, const Strng& rhs);
private:
	// Named member types hoisted OUT of the anonymous union: standard C++ forbids
	// declaring a type inside an anonymous union (MSVC allows it as an extension,
	// which is why this only bit on clang/libstdc++). Layout is unchanged.
	struct S1 {
		char* data_;
	};
	struct S2 {
		char sso[sso_max + 1];
		unsigned short info;
	};
	union {
		S1 s1;
		S2 s2;
	};

	static AllocFunc g_alloc;
	static FreeFunc  g_free;
};

bool operator==(const Strng& lhs, const Strng& rhs);
bool operator==(const Strng& lhs, const char* rhs);
bool operator==(const char* lhs, const Strng& rhs);
bool operator<(const Strng& lhs, const Strng& rhs);
bool operator<=(const Strng& lhs, const Strng& rhs);
bool operator>(const Strng& lhs, const Strng& rhs);
bool operator>=(const Strng & lhs, const Strng & rhs);

// ostream support for Strng
inline std::ostream& operator<<(std::ostream& os, const Strng& s) {
    return os << s.c_str();
}

// std::hash specialization for Strng
namespace std {
    template<>
    struct hash<Strng> {
        size_t operator()(const Strng& s) const {
            return s.hash();
        }
    };
}
