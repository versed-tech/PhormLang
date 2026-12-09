#include <transphorm/Strng.h>

#include <memory>
#include <cstring>

static Strng::AllocFunc default_alloc = &malloc;
static Strng::FreeFunc  default_free = &free;

Strng::AllocFunc Strng::g_alloc = default_alloc;
Strng::FreeFunc Strng::g_free = default_free;

void Strng::setAllocator(AllocFunc alloc, FreeFunc dealloc) noexcept {
	g_alloc = alloc ? alloc : default_alloc;
	g_free = dealloc ? dealloc : default_free;
}

Strng::Strng() {
	s2 = {};
}

Strng::Strng(const char* str)
	: Strng(str, str ? strlen(str) : 0) {
}

Strng::Strng(const char* str, size_t n)
	:Strng() {
	if (n) {
		s2.info = (n < max_size) ? static_cast<unsigned short>(n) : 0;
		if (n > sso_max) {
			s1.data_ = (char*)g_alloc(n + 1);
			if (s1.data_) {
				// Copy exactly n bytes then null-terminate. The (ptr, len)
				// overload is allowed to pass a view into a non-null-terminated
				// buffer (e.g. DiagnosticEngine::splitIntoLines emplaces views
				// into source code sized to the '\n', and the LAST line may
				// have no trailing '\n' -- byte n is past the source), so
				// copying n+1 bytes would read out of bounds.
				memcpy((void*)s1.data_, (void*)str, n);
				s1.data_[n] = '\0';
			}
			else {
				s2.info = 0;
			}
		}
		else {
			s2.info |= is_sso;
			memcpy((void*)s2.sso, (void*)str, n);
		}
	}
	else
		s1.data_ = nullptr;
}

Strng::Strng(const Strng& rhs) {
	// Initialize to empty
	s2 = {};

	// Case 1: SSO - copy the buffer directly
	if (rhs.s2.info & is_sso) {
		s2 = rhs.s2;
	}
	// Case 2: Heap-allocated - deep copy
	else if (rhs.s1.data_) {
		size_t len = rhs.size();
		s1.data_ = (char*)g_alloc(len + 1);
		if (s1.data_) {
			memcpy(s1.data_, rhs.s1.data_, len + 1);
			s2.info = (len < max_size) ? static_cast<unsigned short>(len) : 0;
		}
	}
}

Strng::Strng(Strng&& rhs) noexcept {
	s2 = {};
	std::swap(s2, rhs.s2);
}

const char* Strng::c_str() const { return (s2.info & is_sso) ? s2.sso : (s1.data_ ? s1.data_ : ""); }
Strng::operator const char* () { return c_str(); }

bool Strng::empty() const {
	return s1.data_ == 0 && s2.sso[0] == 0;
}

size_t Strng::size() const {
	// The full 15 bits hold the length (mask 0x7FFF)
	return s2.info ? static_cast<size_t>(s2.info & 0x7FFF) : (s1.data_ ? strlen(s1.data_) : 0);
}

Strng Strng::substr(size_t start, size_t length) const {
	return Strng(c_str() + start, length);
}

// 1. Reserve capacity
void Strng::reserve(size_t new_cap) {
	if (new_cap <= sso_max) return;  // Already in SSO

	if (!(s2.info & is_sso) && s1.data_) {
		size_t old_len = size();
		char* new_buf = (char*)g_alloc(new_cap + 1);
		memcpy(new_buf, s1.data_, old_len + 1);
		g_free(s1.data_);
		s1.data_ = new_buf;
	}
}

// 2. Append with known length - delegates to +=
void Strng::append(const char* str, size_t len) {
	if (len == 0 || str == nullptr) return;
	*this += Strng(str, len);
}

// 3. Clear without deallocating
void Strng::clear() {
	if (s2.info & is_sso) {
		s2.sso[0] = '\0';
		s2.info = is_sso;
	}
	else if (s1.data_) {
		s1.data_[0] = '\0';
		s2.info = 0;
	}
}

// 4. Hash function for HashMap keys
size_t Strng::hash() const {
	// FNV-1a hash
	size_t h = 14695981039346656037ULL;
	for (const char* p = c_str(); *p; ++p) {
		h ^= *p;
		h *= 1099511628211ULL;
	}
	return h;
}

bool Strng::isSSO() const {
	return ((s2.info & is_sso) == is_sso);
}

bool Strng::isHeapAllocated() const {
	// Heap-allocated if not SSO and has data
	return !(s2.info & is_sso) && s1.data_ != nullptr;
}

size_t Strng::find(char c, size_t pos) const {
	const char* str = c_str();
	size_t len = size();
	if (pos >= len) return npos;

	const char* p = strchr(str + pos, c);
	return p ? static_cast<size_t>(p - str) : npos;
}

size_t Strng::find(const char* s, size_t pos) const {
	if (!s) return npos;
	const char* str = c_str();
	size_t len = size();
	if (pos >= len) return npos;

	const char* p = strstr(str + pos, s);
	return p ? static_cast<size_t>(p - str) : npos;
}

size_t Strng::find(std::string_view sv, size_t pos) const {
	return find(sv.data(), pos);
}

bool Strng::starts_with(const char* prefix) const {
	if (!prefix) return true;
	size_t prefixLen = strlen(prefix);
	if (prefixLen > size()) return false;
	return strncmp(c_str(), prefix, prefixLen) == 0;
}

bool Strng::starts_with(std::string_view prefix) const {
	if (prefix.size() > size()) return false;
	return std::memcmp(c_str(), prefix.data(), prefix.size()) == 0;
}

Strng::~Strng() {
	if (isHeapAllocated())
		g_free(s1.data_);
}

Strng& Strng::operator=(const Strng& rhs) {
	if (this != &rhs) {
		Strng temp(rhs);
		*this = std::move(temp);
	}
	return *this;
}

Strng& Strng::operator=(Strng&& rhs) noexcept {
	if (this != &rhs) {
		if (isHeapAllocated()) {
			g_free(s1.data_);
		}
		s2 = {};
		std::swap(s2, rhs.s2);
	}
	return *this;
}

Strng& Strng::operator+=(const Strng& rhs)
{
	return *this += rhs.c_str();
}

// The `add_len` bytes at `src` appended, the result NUL-terminated: in place while both this
// and the result fit the SSO buffer, else onto a fresh heap buffer. `src` may point into this
// string -- it is read before the old buffer is freed.
void Strng::appendBytes(const char* src, size_t add_len)
{
	size_t old_len = size();
	size_t new_len = old_len + add_len;

	// Fast path: both SSO and result fits in SSO -> stay inline
	if ((s2.info & is_sso) && new_len <= sso_max)
	{
		std::memcpy(s2.sso + old_len, src, add_len);
		s2.sso[new_len] = '\0';
		s2.info = static_cast<unsigned short>(new_len) | is_sso;
		return;
	}

	// Need heap
	char* new_data = static_cast<char*>(g_alloc(new_len + 1));
	if (!new_data)
		throw std::bad_alloc();

	// Copy old data
	std::memcpy(new_data, c_str(), old_len);
	// Append new data
	std::memcpy(new_data + old_len, src, add_len);
	new_data[new_len] = '\0';

	// Free old heap buffer if needed
	if (isHeapAllocated())
		g_free(s1.data_);

	// Switch to heap mode
	s1.data_ = new_data;
	s2.info = static_cast<unsigned short>(new_len < max_size ? new_len : 0);
}

Strng& Strng::operator+=(const char* rhs)
{
	if (!rhs || rhs[0] == '\0')
		return *this;
	appendBytes(rhs, std::strlen(rhs));
	return *this;
}

Strng& Strng::operator+=(char ch)
{
	appendBytes(&ch, 1);
	return *this;
}

// === Free function variants ===

Strng operator+(const char* lhs, const Strng& rhs)
{
	if (!lhs || lhs[0] == '\0')
		return rhs;

	size_t lhs_len = std::strlen(lhs);
	size_t rhs_len = rhs.size();
	size_t total = lhs_len + rhs_len;

	Strng result;
	char* buf = static_cast<char*>(Strng::g_alloc(total + 1));
	if (!buf)
		throw std::bad_alloc();

	std::memcpy(buf, lhs, lhs_len);
	std::memcpy(buf + lhs_len, rhs.c_str(), rhs_len);
	buf[total] = '\0';

	result.s1.data_ = buf;
	result.s2.info = static_cast<unsigned short>(total < Strng::max_size ? total : 0);

	return result;
}

Strng operator+(char ch, const Strng& rhs)
{
	Strng result;
	size_t len = rhs.size();
	char* buf = static_cast<char*>(Strng::g_alloc(len + 2));
	if (!buf)
		throw std::bad_alloc();

	buf[0] = ch;
	std::memcpy(buf + 1, rhs.c_str(), len);
	buf[len + 1] = '\0';

	result.s1.data_ = buf;
	result.s2.info = static_cast<unsigned short>((len + 1) < Strng::max_size ? (len + 1) : 0);

	return result;
}

bool operator==(const Strng& lhs, const Strng& rhs) {
	// Simple content comparison
	return strcmp(lhs.c_str(), rhs.c_str()) == 0;
}

bool operator==(const Strng& lhs, const char* rhs) {
	if ((lhs.c_str() == 0) ^ (rhs == 0))
		return false;
	else if ((lhs.c_str() == 0) && (rhs == 0))
		return true;
	else
		return strcmp(lhs.c_str(), rhs) == 0;
}

bool operator==(const char* lhs, const Strng& rhs) {
	return rhs == lhs;
}

bool operator<(const Strng& lhs, const Strng& rhs) { return strcmp(lhs.c_str(), rhs.c_str()) < 0; }
bool operator<=(const Strng& lhs, const Strng& rhs) { return strcmp(lhs.c_str(), rhs.c_str()) <= 0; }
bool operator>(const Strng& lhs, const Strng& rhs) { return strcmp(lhs.c_str(), rhs.c_str()) > 0; }
bool operator>=(const Strng& lhs, const Strng& rhs) { return strcmp(lhs.c_str(), rhs.c_str()) >= 0; }
