#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace std;

// Supplied code: tracked memory, owned keys, and the index interface.
namespace findfast {
using ListId = uint32_t;

namespace memory {
    inline size_t live = 0;
    inline size_t peak = 0;

    // Store the allocation size just before the bytes returned to the caller.
    struct alignas(max_align_t) Header { size_t bytes; };

    void* allocate(size_t bytes) {
        if (bytes > numeric_limits<size_t>::max() - sizeof(Header))
            throw bad_alloc();
        auto* header = ::new (::operator new(sizeof(Header) + bytes)) Header{bytes};
        live += bytes;
        if (live > peak) peak = live;
        return header + 1;
    }

    void deallocate(void* pointer) noexcept {
        if (!pointer) return;
        auto* header = static_cast<Header*>(pointer) - 1;
        live -= header->bytes;
        ::operator delete(header);
    }

    template<class T, class... Args>
    T* make(Args&&... args) {
        static_assert(alignof(T) <= alignof(max_align_t));
        void* storage = allocate(sizeof(T));
        try {
            return ::new (storage) T(forward<Args>(args)...);
        } catch (...) {
            deallocate(storage);
            throw;
        }
    }

    template<class T>
    void destroy(T* pointer) noexcept {
        if (!pointer) return;
        pointer->~T();
        deallocate(pointer);
    }
}

// A Key owns its characters. Copying is disabled, but ownership can be moved.
class Key {
    char* data_ = nullptr;
    size_t length_ = 0;

public:
    Key() noexcept = default;
    explicit Key(string_view word) : length_(word.size()) {
        if (length_) {
            data_ = static_cast<char*>(memory::allocate(length_));
            char_traits<char>::copy(data_, word.data(), length_);
        }
    }
    Key(const Key&) = delete;
    Key& operator=(const Key&) = delete;
    Key(Key&& other) noexcept
        : data_(exchange(other.data_, nullptr)),
          length_(exchange(other.length_, 0)) {}
    Key& operator=(Key&& other) noexcept {
        if (this != &other) {
            memory::deallocate(data_);
            data_ = exchange(other.data_, nullptr);
            length_ = exchange(other.length_, 0);
        }
        return *this;
    }
    ~Key() { memory::deallocate(data_); }
    string_view view() const noexcept {
        if (!data_) return {};
        return {data_, length_};
    }
};

struct Record {
    Key word;
    ListId list = 0;
    Record() = default;
    Record(string_view key, ListId id) : word(key), list(id) {}
};

class Index {
public:
    virtual ~Index() = default;
    virtual void put(string_view word, ListId list) = 0;
    virtual bool find(string_view word, ListId& result) = 0;
    virtual bool erase(string_view word) = 0;
    virtual size_t size() const = 0;
    virtual void clear() = 0;
};

struct IndexDeleter {
    void (*destroy)(Index*);
    void operator()(Index* index) const { destroy(index); }
};
using IndexPtr = unique_ptr<Index, IndexDeleter>;
}

// Edit only the marked implementation and keep make_index unchanged.
// Implement the structure yourself. No standard containers or adapters,
// library search/sort algorithms, secondary indexes, query caches, hard-coded
// answers, I/O, threads, or untracked allocation in your implementation.
// This applies to unqualified names too, such as vector, map, stack, queue, and sort.
// Use Key, Record, and the memory helpers above.
// BEGIN STUDENT IMPLEMENTATION
namespace findfast {
// Small helpers are always inlined: at -O2 the compiler would otherwise call
// them, and the call itself is a large part of a lookup that takes nanoseconds.
// Rarely used code is kept out of line so that the inlined fast path stays small.
#if defined(__GNUC__)
#define FINDFAST_INLINE __attribute__((always_inline)) inline
#define FINDFAST_NOINLINE __attribute__((noinline))
#else
#define FINDFAST_INLINE inline
#define FINDFAST_NOINLINE
#endif

// ===========================================================================
// Chosen structure: HASH TABLE with open addressing and linear probing.
//
// Many words differ only in their last two characters (term120, term121, ...,
// term129). The table therefore keeps one entry, a GROUP, for all words that
// are equal except for their last two characters:
//
//   group key = the word without its last two characters (empty for a word
//               shorter than two characters)
//   code      = the removed characters as one number:
//               first * 256 + second
//
// All words of a group have the same length, so a group is identified by its
// key and that length. put, find and erase hash the group key (multiplication
// method), find the group by linear probing and then look for the code inside
// the group.
//
// Every slot of the table also has a one-byte TAG: 0 for an empty slot,
// otherwise 7 bits computed from the key of the group in it. A search compares tags
// first and reads a group only when its tag matches, so a slot that holds
// another group usually costs one byte.
//
// A group stores its words in one of two layouts:
//   SORTED ARRAY  the codes in increasing order, each with its list ID.
//                 Binary search finds a code. A new code is inserted by
//                 shifting the larger codes one place right (the inner step
//                 of insertion sort). A full array is copied into one twice
//                 as large (dynamic array).
//   TABLE         a 2D direct-address table: row = first removed character,
//                 column = second removed character, covering only the
//                 characters that occur. One bit per cell says whether the
//                 cell holds a word. A SORTED ARRAY becomes a TABLE when it
//                 is full and the table needs about as much memory as the
//                 grown array would, or already at 8 or 16 words when the
//                 table would be at least half full.
//
// Each word is an owned copy: its group key is stored once per group and its
// last two characters are stored as its code.
//
// n = stored words, g = words in the word's group, L = word length.
//   find   O(L) to hash + O(log g) binary search (O(1) in a TABLE), expected
//   put    as find, + O(g) shifting in a SORTED ARRAY (O(1) in a TABLE)
//   erase  as find, + O(g) shifting in a SORTED ARRAY (O(1) in a TABLE)
// Memory: a 16-byte header and one key copy per group, 6 bytes per word in a
// SORTED ARRAY, 4 bytes and 1 bit per cell in a TABLE, and 9 bytes per
// hash-table slot (group address + tag).
// ===========================================================================
class StudentIndex final : public Index {
    // ----- TASK 1: fields and private helpers ---------------------------------------
    // A group is one block of tracked memory: this header, then the group key,
    // then the words.
    struct Group {
        uint32_t length;    // length of every word in the group
        uint32_t count;     // words in the group
        uint32_t capacity;  // SORTED ARRAY: room for words; TABLE: number of cells
        uint8_t row_lo;     // TABLE: first removed character of row 0
        uint8_t col_lo;     // TABLE: second removed character of column 0
        uint8_t rows;       // TABLE: number of rows (1..255)
        uint8_t cols;       // TABLE: number of columns (1..255); 0 = SORTED ARRAY
    };

    // A word split into its group key and its code.
    struct Parts {
        const char* key;    // the group key: the word's first key_len characters
        size_t key_len;
        size_t length;      // the word's length
        unsigned code;
        uint64_t last;      // piece() of the key's last (up to 8) characters
        uint32_t hash;      // hash of the group key
        unsigned char tag;  // tag of the group key
    };

    // The smallest and largest first and second removed characters of some words.
    struct Range {
        unsigned row_min, row_max, col_min, col_max;
        size_t cells() const { return size_t(row_max - row_min + 1) * (col_max - col_min + 1); }
        bool fits() const { return row_max - row_min < 255 && col_max - col_min < 255; }
    };

    // The hash table is one block: the group addresses of all slots, then one
    // tag per slot.
    Group** slots_ = nullptr;
    // 32-bit counters keep the index object at 32 bytes; an index with more
    // than 4 billion words would not fit in memory anyway.
    uint32_t mask_ = 0;         // table size - 1 (the size is a power of two)
    uint32_t shift_ = 32;       // 32 - log2(table size): hash >> shift_ is a slot
    uint32_t groups_ = 0;       // groups in the table
    uint32_t words_ = 0;        // words stored, returned by size()

    static constexpr uint32_t kFirstCapacity = 32;   // a new group's SORTED ARRAY

    // ----- memory layout of a group --------------------------------------------------
    // [Group][key, padded to a multiple of 4][list IDs][codes (ARRAY) or used bits (TABLE)]
    FINDFAST_INLINE static size_t pad4(size_t n) { return (n + 3) & ~size_t{3}; }
    FINDFAST_INLINE static size_t key_len_of(const Group* g) { return g->length < 2 ? 0 : g->length - 2; }
    FINDFAST_INLINE static char* key_of(Group* g) { return reinterpret_cast<char*>(g + 1); }
    // The callers pass the group's key length (they know it already).
    FINDFAST_INLINE static uint32_t* values_of(Group* g, size_t key_len) {
        return reinterpret_cast<uint32_t*>(key_of(g) + pad4(key_len));
    }
    FINDFAST_INLINE static uint16_t* codes_of(Group* g, size_t key_len) {      // SORTED ARRAY only
        return reinterpret_cast<uint16_t*>(values_of(g, key_len) + g->capacity);
    }
    FINDFAST_INLINE static unsigned char* used_of(Group* g, size_t key_len) { // TABLE only
        return reinterpret_cast<unsigned char*>(values_of(g, key_len) + g->capacity);
    }
    static size_t array_bytes(size_t key_len, size_t capacity) {
        return sizeof(Group) + pad4(key_len) + capacity * (sizeof(uint32_t) + sizeof(uint16_t));
    }
    static size_t table_bytes(size_t key_len, size_t cells) {
        return sizeof(Group) + pad4(key_len) + cells * sizeof(uint32_t) + (cells + 7) / 8;
    }
    FINDFAST_INLINE static unsigned min_of(unsigned a, unsigned b) { return a < b ? a : b; }
    FINDFAST_INLINE static unsigned max_of(unsigned a, unsigned b) { return a > b ? a : b; }

    // ----- hashing -------------------------------------------------------------------
    FINDFAST_INLINE static uint64_t load8(const char* p) {
        uint64_t v;
        char_traits<char>::copy(reinterpret_cast<char*>(&v), p, 8);
        return v;
    }
    FINDFAST_INLINE static uint64_t load4(const char* p) {
        uint32_t v;
        char_traits<char>::copy(reinterpret_cast<char*>(&v), p, 4);
        return v;
    }
    // The n <= 8 characters at p as one number. For 4..8 characters it reads
    // the first 4 and the last 4 (the two reads overlap when n < 8): for a
    // given n this still identifies the characters exactly.
    FINDFAST_INLINE static uint64_t piece(const char* p, size_t n) {
        if (n >= 4) return load4(p) | (load4(p + n - 4) << 32);
        return short_piece(p, n);
    }
    FINDFAST_NOINLINE static uint64_t short_piece(const char* p, size_t n) {   // 0..3 characters (rare)
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) v |= uint64_t(static_cast<unsigned char>(p[i])) << (8 * i);
        return v;
    }
    // Multiplication method (Fibonacci hashing): the key is mixed in 8
    // characters at a time, each step multiplying by a large odd constant.
    // `last` is piece() of the key's last 1..8 characters. The result is the
    // mixed key; hash_of and tag_of turn it into the hash and the tag.
    static constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;   // 2^64 / golden ratio, odd
    FINDFAST_INLINE static uint64_t mix_key(const char* p, size_t n, size_t length, uint64_t last) {
        uint64_t h = (uint64_t(length) + 1) * kGolden;
        for (; n > 8; p += 8, n -= 8) h = (h ^ (h >> 29) ^ load8(p)) * kGolden;
        return h ^ (h >> 29) ^ last;
    }
    // The high bits of a product depend on every bit of the key, so the hash
    // is the top half of the product and the slot is its top bits (slot_of).
    FINDFAST_INLINE static uint32_t hash_of(uint64_t mixed) { return uint32_t((mixed * kGolden) >> 32); }
    FINDFAST_INLINE size_t slot_of(uint32_t hash) const { return hash >> shift_; }
    // Tag of a used slot: the top 7 bits of a second product (another odd
    // constant, so the tag does not repeat the slot number), plus the top bit
    // so that it is never 0.
    FINDFAST_INLINE static unsigned char tag_of(uint64_t mixed) {
        return static_cast<unsigned char>(((mixed * 0xC2B2AE3D27D4EB4Full) >> 57) | 0x80u);
    }
    FINDFAST_INLINE unsigned char* tags() const { return reinterpret_cast<unsigned char*>(slots_ + size_t(mask_) + 1); }

    FINDFAST_INLINE static Parts split(string_view word) {
        Parts s;
        const size_t n = word.size();
        s.key = word.data();
        s.length = n;
        if (n >= 2) {
            s.key_len = n - 2;
            s.code = unsigned(static_cast<unsigned char>(word[n - 2])) << 8 | static_cast<unsigned char>(word[n - 1]);
        } else {
            s.key_len = 0;
            s.code = n ? static_cast<unsigned char>(word[0]) : 0u;
        }
        const size_t tail = s.key_len == 0 ? 0 : (s.key_len - 1) % 8 + 1;   // characters in the last piece
        s.last = piece(s.key + s.key_len - tail, tail);
        const uint64_t mixed = mix_key(s.key, s.key_len, s.length, s.last);
        s.hash = hash_of(mixed);
        s.tag = tag_of(mixed);
        return s;
    }

    // The hash of a stored group, computed again from its key (used when the
    // table grows or a group moves).
    static uint32_t group_hash(Group* g) {
        const size_t key_len = key_len_of(g);
        const size_t tail = key_len == 0 ? 0 : (key_len - 1) % 8 + 1;
        return hash_of(mix_key(key_of(g), key_len, g->length, piece(key_of(g) + key_len - tail, tail)));
    }

    FINDFAST_INLINE static bool same_key(Group* g, const Parts& s) {
        if (g->length != s.length) return false;
        const char* a = key_of(g);
        const char* b = s.key;
        size_t n = s.key_len;
        for (; n > 8; a += 8, b += 8, n -= 8)
            if (load8(a) != load8(b)) return false;
        return piece(a, n) == s.last;
    }

    // Linear probing: the slot holding the word's group, or the empty slot
    // where that group would go. The table always has empty slots (load <= 3/4).
    FINDFAST_INLINE size_t probe(const Parts& s) const {
        const unsigned char* tag = tags();
        size_t i = slot_of(s.hash);
        while (tag[i]) {
            if (tag[i] == s.tag && same_key(slots_[i], s)) return i;
            i = (i + 1) & mask_;
        }
        return i;
    }

    // Binary search: the first position whose code is >= code. Each step
    // halves the range [base, base + len); the comparison only selects the
    // next base, so the compiler needs no jump that could be mispredicted.
    FINDFAST_INLINE static uint32_t lower_bound(const uint16_t* codes, uint32_t count, unsigned code) {
        if (!count) return 0;
        const uint16_t* base = codes;
        uint32_t len = count;
        while (len > 1) {
            const uint32_t half = len / 2;
            base = base[half] < code ? base + half : base;
            len -= half;
        }
        return uint32_t(base - codes) + (*base < code ? 1u : 0u);
    }

    // TABLE cell of a code, or -1 when the code is outside the table.
    FINDFAST_INLINE static long cell_of(Group* g, unsigned code) {
        const unsigned r = (code >> 8) - g->row_lo, c = (code & 0xFFu) - g->col_lo;
        if (r >= g->rows || c >= g->cols) return -1;
        return long(r * g->cols + c);
    }

    // ----- creating and growing groups -----------------------------------------------
    // A new group with no words in `bytes` bytes of tracked memory: header and key.
    static Group* new_group(size_t length, const char* key, size_t key_len, size_t bytes) {
        Group* g = ::new (memory::allocate(bytes)) Group{};
        g->length = uint32_t(length);
        if (key_len) char_traits<char>::copy(key_of(g), key, key_len);
        return g;
    }

    // Calls visit(code, list ID) for every word of a group, in increasing code
    // order (a TABLE is read row by row, which is also increasing code order).
    template <class Visit>
    static void for_each_word(Group* g, Visit visit) {
        const size_t key_len = key_len_of(g);
        const uint32_t* values = values_of(g, key_len);
        if (!g->cols) {
            const uint16_t* codes = codes_of(g, key_len);
            const uint32_t count = g->count;
            for (uint32_t i = 0; i < count; ++i) visit(unsigned(codes[i]), values[i]);
            return;
        }
        const unsigned char* bits = used_of(g, key_len);
        const unsigned rows = g->rows, cols = g->cols, row_lo = g->row_lo, col_lo = g->col_lo;
        size_t cell = 0;
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < cols; ++c, ++cell)
                if ((bits[cell >> 3] >> (cell & 7)) & 1u) visit(((row_lo + r) << 8) | (col_lo + c), values[cell]);
    }

    // The range of a group's words together with one more code.
    static Range range_of(Group* g, size_t key_len, unsigned code) {
        Range r{code >> 8, code >> 8, code & 0xFFu, code & 0xFFu};
        if (g->cols) {                          // a TABLE covers all its words
            r.row_min = min_of(r.row_min, g->row_lo);
            r.row_max = max_of(r.row_max, g->row_lo + g->rows - 1u);
            r.col_min = min_of(r.col_min, g->col_lo);
            r.col_max = max_of(r.col_max, g->col_lo + g->cols - 1u);
        } else if (g->count) {
            const uint16_t* codes = codes_of(g, key_len);
            const uint32_t count = g->count;
            r.row_min = min_of(r.row_min, codes[0] >> 8u);           // the codes are sorted, so the first
            r.row_max = max_of(r.row_max, codes[count - 1] >> 8u);   // and the last code have the extreme rows
            for (uint32_t i = 0; i < count; ++i) {
                r.col_min = min_of(r.col_min, codes[i] & 0xFFu);
                r.col_max = max_of(r.col_max, codes[i] & 0xFFu);
            }
        }
        return r;
    }

    // A SORTED ARRAY with 7 or 15 words: would a TABLE with the new word be
    // at least half full and not larger than the array?
    static bool dense(Group* g, const Parts& s) {
        const Range r = range_of(g, s.key_len, s.code);
        return r.fits() && 2 * (size_t(g->count) + 1) >= r.cells() &&
               table_bytes(s.key_len, r.cells()) <= array_bytes(s.key_len, g->capacity);
    }

    // Replaces the group in `slot` by a new group holding all its words and
    // the new one. Called when the group cannot take the new word in place
    // (its SORTED ARRAY is full, or the code is outside its TABLE), or with
    // to_table = true when dense() said yes. Otherwise the new group uses the
    // layout that needs less memory: a SORTED ARRAY twice as large, or a
    // TABLE just large enough for the characters that occur.
    void rebuild(size_t slot, const Parts& s, ListId list, bool to_table) {
        Group* old = slots_[slot];
        const uint32_t n = old->count + 1;      // words after adding the new one
        const size_t key_len = s.key_len;
        const Range r = range_of(old, key_len, s.code);
        const size_t cells = r.cells();
        uint32_t capacity = old->cols ? kFirstCapacity : old->capacity * 2;
        while (capacity < n) capacity *= 2;
        // A TABLE up to 10% larger than the grown array is still chosen: its
        // O(1) access is faster than binary search and shifting.
        if (!to_table)
            to_table = r.fits() && table_bytes(key_len, cells) * 10 <= array_bytes(key_len, capacity) * 11;

        Group* g;
        if (to_table) {
            g = new_group(old->length, key_of(old), key_len, table_bytes(key_len, cells));
            g->capacity = uint32_t(cells);
            g->row_lo = uint8_t(r.row_min);
            g->col_lo = uint8_t(r.col_min);
            g->rows = uint8_t(r.row_max - r.row_min + 1);
            g->cols = uint8_t(r.col_max - r.col_min + 1);
            uint32_t* values = values_of(g, key_len);
            unsigned char* bits = used_of(g, key_len);
            char_traits<char>::assign(reinterpret_cast<char*>(bits), (cells + 7) / 8, '\0');
            const size_t cols = g->cols;
            const auto set_cell = [&](unsigned code, uint32_t value) {
                const size_t cell = ((code >> 8) - r.row_min) * cols + ((code & 0xFFu) - r.col_min);
                values[cell] = value;
                bits[cell >> 3] = static_cast<unsigned char>(bits[cell >> 3] | (1u << (cell & 7)));
            };
            for_each_word(old, set_cell);
            set_cell(s.code, list);
        } else {
            g = new_group(old->length, key_of(old), key_len, array_bytes(key_len, capacity));
            g->capacity = capacity;
            uint16_t* codes = codes_of(g, key_len);
            uint32_t* values = values_of(g, key_len);
            uint32_t k = 0;                     // words copied so far
            bool added = false;                 // is the new word in place?
            for_each_word(old, [&](unsigned code, uint32_t value) {
                if (!added && s.code < code) {  // the new word goes before this one
                    codes[k] = uint16_t(s.code);
                    values[k++] = list;
                    added = true;
                }
                codes[k] = uint16_t(code);
                values[k++] = value;
            });
            if (!added) {
                codes[k] = uint16_t(s.code);
                values[k] = list;
            }
        }
        g->count = n;
        memory::deallocate(old);
        slots_[slot] = g;
        ++words_;
    }

    // ----- the hash table itself -----------------------------------------------------
    // Doubles the table (8 slots at first) and puts every group back. The
    // hash of each group is computed again from its key.
    void grow_table() {
        const size_t old_size = slots_ ? mask_ + 1 : 0;
        const size_t new_size = old_size ? old_size * 2 : 8;
        unsigned new_shift = 32;
        for (size_t size = new_size; size > 1; size /= 2) --new_shift;
        auto** fresh = static_cast<Group**>(memory::allocate(new_size * (sizeof(Group*) + 1)));
        unsigned char* fresh_tags = reinterpret_cast<unsigned char*>(fresh + new_size);
        char_traits<char>::assign(reinterpret_cast<char*>(fresh_tags), new_size, '\0');
        const unsigned char* old_tags = slots_ ? tags() : nullptr;
        for (size_t i = 0; i < old_size; ++i) {
            if (!old_tags[i]) continue;
            size_t j = group_hash(slots_[i]) >> new_shift;
            while (fresh_tags[j]) j = (j + 1) & (new_size - 1);
            fresh[j] = slots_[i];
            fresh_tags[j] = old_tags[i];
        }
        memory::deallocate(slots_);
        slots_ = fresh;
        mask_ = uint32_t(new_size - 1);
        shift_ = new_shift;
    }

    // Removes the group in `slot`. With linear probing, the groups after it in
    // the same run are put back so that no search stops too early.
    void remove_group(size_t slot) {
        unsigned char* tag = tags();
        memory::deallocate(slots_[slot]);
        tag[slot] = 0;
        --groups_;
        for (size_t j = (slot + 1) & mask_; tag[j]; j = (j + 1) & mask_) {
            Group* g = slots_[j];
            const unsigned char t = tag[j];
            tag[j] = 0;
            size_t k = slot_of(group_hash(g));
            while (tag[k]) k = (k + 1) & mask_;
            slots_[k] = g;
            tag[k] = t;
        }
    }

    void release() {
        if (slots_) {
            const unsigned char* tag = tags();
            for (size_t i = 0; i <= mask_; ++i)
                if (tag[i]) memory::deallocate(slots_[i]);
            memory::deallocate(slots_);
        }
        slots_ = nullptr;
        mask_ = groups_ = words_ = 0;
        shift_ = 32;
    }

public:
    StudentIndex() {
        // TASK 2: an empty index owns no memory; the table is made by the first put.
    }
    StudentIndex(const StudentIndex&) = delete;
    StudentIndex& operator=(const StudentIndex&) = delete;

    void put(string_view word, ListId list) override {
        // TASK 3: give the word a new list ID, or add it to its group.
        const Parts s = split(word);
        size_t slot = slots_ ? probe(s) : 0;
        if (!slots_ || !tags()[slot]) {                     // the word's group is new
            if (!slots_ || (size_t(groups_) + 1) * 4 > (size_t(mask_) + 1) * 3) {
                grow_table();                                // keep the load <= 3/4
                slot = probe(s);
            }
            Group* g = new_group(s.length, s.key, s.key_len, array_bytes(s.key_len, kFirstCapacity));
            g->capacity = kFirstCapacity;
            slots_[slot] = g;
            tags()[slot] = s.tag;
            ++groups_;
        }
        Group* g = slots_[slot];
        if (g->cols) {                                       // TABLE
            const long cell = cell_of(g, s.code);
            if (cell >= 0) {
                unsigned char& bits = used_of(g, s.key_len)[cell >> 3];
                const unsigned bit = 1u << (cell & 7);
                if (!(bits & bit)) {                         // a new word
                    bits = static_cast<unsigned char>(bits | bit);
                    ++g->count;
                    ++words_;
                }
                values_of(g, s.key_len)[cell] = list;
                return;
            }
        } else {                                             // SORTED ARRAY
            uint16_t* codes = codes_of(g, s.key_len);
            uint32_t* values = values_of(g, s.key_len);
            const uint32_t count = g->count;
            // A code larger than the last one belongs at the end: no search needed.
            const uint32_t i = count && s.code > codes[count - 1] ? count : lower_bound(codes, count, s.code);
            if (i < count && codes[i] == s.code) {           // the word exists: new list ID
                values[i] = list;
                return;
            }
            if (count < g->capacity) {
                if ((count == 7 || count == 15) && dense(g, s)) {   // the 8th or 16th word
                    rebuild(slot, s, list, true);
                    return;
                }
                for (uint32_t j = count; j > i; --j) {       // insert, shifting larger codes right
                    codes[j] = codes[j - 1];
                    values[j] = values[j - 1];
                }
                codes[i] = uint16_t(s.code);
                values[i] = list;
                g->count = count + 1;
                ++words_;
                return;
            }
        }
        rebuild(slot, s, list, false);                       // full array, or code outside the table
    }

    bool find(string_view word, ListId& result) override {
        // TASK 4: result is written only when the word is found.
        if (!words_) return false;
        const Parts s = split(word);
        const size_t slot = probe(s);
        if (!tags()[slot]) return false;
        Group* g = slots_[slot];
        if (g->cols) {
            const long cell = cell_of(g, s.code);
            if (cell < 0 || !((used_of(g, s.key_len)[cell >> 3] >> (cell & 7)) & 1u)) return false;
            result = values_of(g, s.key_len)[cell];
            return true;
        }
        const uint16_t* codes = codes_of(g, s.key_len);
        const uint32_t i = lower_bound(codes, g->count, s.code);
        if (i == g->count || codes[i] != s.code) return false;
        result = values_of(g, s.key_len)[i];
        return true;
    }

    bool erase(string_view word) override {
        // TASK 5: remove the word; a group that becomes empty leaves the table.
        if (!words_) return false;
        const Parts s = split(word);
        const size_t slot = probe(s);
        if (!tags()[slot]) return false;
        Group* g = slots_[slot];
        if (g->cols) {
            const long cell = cell_of(g, s.code);
            if (cell < 0) return false;
            unsigned char& bits = used_of(g, s.key_len)[cell >> 3];
            const unsigned bit = 1u << (cell & 7);
            if (!(bits & bit)) return false;
            bits = static_cast<unsigned char>(bits & ~bit);
        } else {
            uint16_t* codes = codes_of(g, s.key_len);
            uint32_t* values = values_of(g, s.key_len);
            const uint32_t count = g->count;
            const uint32_t i = lower_bound(codes, count, s.code);
            if (i == count || codes[i] != s.code) return false;
            for (uint32_t j = i + 1; j < count; ++j) {       // shift larger codes left
                codes[j - 1] = codes[j];
                values[j - 1] = values[j];
            }
        }
        --words_;
        if (--g->count == 0) remove_group(slot);
        return true;
    }

    size_t size() const override {
        // TASK 6
        return words_;
    }

    void clear() override {
        // TASK 7: free every group and the table.
        release();
    }

    ~StudentIndex() override {
        // TASK 8
        release();
    }
};

IndexPtr make_index(string_view name) {
    if (name != "student") throw invalid_argument("Unknown index");
    return IndexPtr(memory::make<StudentIndex>(), {[](Index* index) {
        memory::destroy(static_cast<StudentIndex*>(index));
    }});
}
}
// END STUDENT IMPLEMENTATION

namespace findfast {
// Supplied search engine. It uses StudentIndex to find document list IDs.
using DocId = uint32_t;
using Posting = set<DocId>;

set<string> words(string_view text) {
    set<string> result;
    string word;
    for (char ch : text) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
            word += ch;
        } else if (!word.empty()) {
            result.insert(word);
            word.clear();
        }
    }
    if (!word.empty()) result.insert(word);
    return result;
}

class Engine {
    struct Document { string name; set<string> terms; };
    IndexPtr index_ = make_index("student");
    map<DocId, Document> documents_;
    map<ListId, Posting> postings_;
    vector<ListId> free_lists_;
    uint64_t next_list_ = 0;
    uint64_t next_doc_ = 1;

    static uint32_t issue(uint64_t& next) {
        if (next > numeric_limits<uint32_t>::max())
            throw overflow_error("ID space exhausted");
        return static_cast<uint32_t>(next++);
    }

    void unlink(DocId id, const set<string>& terms) {
        for (const auto& term : terms) {
            ListId list = 0;
            if (!index_->find(term, list)) throw logic_error("Missing indexed word");
            auto& docs = postings_.at(list);
            docs.erase(id);
            if (docs.empty()) {
                if (!index_->erase(term)) throw logic_error("Could not erase indexed word");
                postings_.erase(list);
                free_lists_.push_back(list);
            }
        }
    }

    void link(DocId id, const set<string>& terms) {
        for (const auto& term : terms) {
            ListId list = 0;
            if (!index_->find(term, list)) {
                if (free_lists_.empty()) {
                    list = issue(next_list_);
                } else {
                    list = free_lists_.back();
                    free_lists_.pop_back();
                }
                index_->put(term, list);
            }
            postings_[list].insert(id);
        }
    }

    const Posting& lookup(string_view query) {
        static const Posting empty;
        auto terms = words(query);
        ListId list = 0;
        if (terms.size() != 1 || !index_->find(*terms.begin(), list)) return empty;
        return postings_.at(list);
    }

public:
    DocId add(string name, string_view text) {
        auto terms = words(text);
        DocId id = issue(next_doc_);
        link(id, terms);
        documents_.emplace(id, Document{move(name), move(terms)});
        return id;
    }

    bool replace(DocId id, string name, string_view text) {
        auto doc = documents_.find(id);
        if (doc == documents_.end()) return false;
        auto terms = words(text);
        unlink(id, doc->second.terms);
        link(id, terms);
        doc->second = {move(name), move(terms)};
        return true;
    }

    bool remove(DocId id) {
        auto doc = documents_.find(id);
        if (doc == documents_.end()) return false;
        unlink(id, doc->second.terms);
        documents_.erase(doc);
        return true;
    }

    void clear() {
        index_->clear();
        documents_.clear();
        postings_.clear();
        free_lists_.clear();
        next_list_ = 0;
        next_doc_ = 1;
    }

    size_t word_count() const { return index_->size(); }

    vector<DocId> search(string_view left, string_view op = {},
                              string_view right = {}) {
        const auto& first = lookup(left);
        if (op.empty()) return {first.begin(), first.end()};
        const auto& second = lookup(right);
        vector<DocId> result;
        if (op == "AND") {
            set_intersection(first.begin(), first.end(), second.begin(), second.end(),
                                  back_inserter(result));
        } else if (op == "OR") {
            set_union(first.begin(), first.end(), second.begin(), second.end(),
                           back_inserter(result));
        } else {
            throw invalid_argument("Expected AND or OR");
        }
        return result;
    }

    void print(DocId id) const { cout << id << ' ' << documents_.at(id).name << '\n'; }
    void list() const { for (const auto& entry : documents_) print(entry.first); }
};

// Public correctness tests and their assertion helpers.
void check(bool condition, const char* message) {
    if (!condition) throw runtime_error(message);
}

void hit(Index& index, string_view word, ListId expected) {
    ListId found = ~expected;
    check(index.find(word, found) && found == expected, "Wrong lookup result");
}

void miss(Index& index, string_view word) {
    ListId found = 987654321;
    check(!index.find(word, found) && found == 987654321, "Miss changed result or reported a hit");
}

void check_size(const Index& index, size_t expected) {
    check(index.size() == expected, "Wrong distinct-word count");
}

void populate_demo(Engine& engine) {
    engine.add("book.txt", "Data structures and algorithms.");
    engine.add("notes.txt", "Network protocols, NETWORK!");
    engine.add("report.txt", "Network security and data.");
}

void test(int id, size_t scale, uint32_t seed) {
    if (id == 19 || id == 20) {
        Engine engine;
        populate_demo(engine);
        if (id == 19) {
            check(engine.search("NETWORK") == vector<DocId>{2, 3}, "Single word");
            check(engine.search("network", "AND", "security") == vector<DocId>{3}, "AND");
            check(engine.search("network", "OR", "data") == vector<DocId>{1, 2, 3}, "OR");
            check(engine.search("missing").empty(), "Missing word");
            check(engine.search("missing", "AND", "data").empty(), "AND with missing word");
            check(engine.search("missing", "OR", "data") == vector<DocId>{1, 3}, "OR with missing word");
            check(engine.search("network", "OR", "network") == vector<DocId>{2, 3}, "Repeated word");
            check(engine.search("network", "AND", "network") == vector<DocId>{2, 3}, "Repeated AND");
        } else {
            check(!engine.replace(99, "missing.txt", "unused"), "Missing replacement");
            check(engine.replace(3, "report.txt", "archive security"), "Replacement");
            check(engine.search("network") == vector<DocId>{2}, "Stale posting");
            check(engine.search("security") == vector<DocId>{3}, "Shared old and new term");
            check(engine.search("archive") == vector<DocId>{3}, "New posting");
            check(engine.remove(2) && !engine.remove(2), "Repeated removal");
            check(engine.search("network").empty(), "Deleted last posting");
            engine.clear();
            check(engine.word_count() == 0 && engine.search("archive").empty(), "Application clear");
            check(engine.add("new.txt", "archive") == 1, "Application reuse");
            check(engine.search("archive") == vector<DocId>{1}, "Search after clear");
        }
        return;
    }

    const auto before = memory::live;
    auto holder = make_index("student");
    auto& index = *holder;
    const auto empty = memory::live;
    const array<string_view, 3> keys{"delta", "alpha", "omega"};
    const auto fill = [&] {
        for (size_t i = 0; i < keys.size(); ++i) index.put(keys[i], static_cast<ListId>(i));
    };
    switch (id) {
    case 1:
        check_size(index, 0);
        break;
    case 2:
        index.put("network", 17);
        check_size(index, 1);
        hit(index, "network", 17);
        break;
    case 3:
        fill();
        check_size(index, keys.size());
        for (size_t i = 0; i < keys.size(); ++i) hit(index, keys[i], static_cast<ListId>(i));
        break;
    case 4:
        for (ListId i = 0; i < 12; ++i) index.put("same", i);
        check_size(index, 1);
        hit(index, "same", 11);
        break;
    case 5:
        miss(index, "absent");
        fill();
        miss(index, "absent");
        miss(index, "delt");
        break;
    case 6:
        fill();
        for (size_t i = keys.size(); i > 0; --i) hit(index, keys[i - 1], static_cast<ListId>(i - 1));
        break;
    case 7:
        fill();
        for (int i = 0; i < 20; ++i) {
            for (size_t j = 0; j < keys.size(); ++j) hit(index, keys[j], static_cast<ListId>(j));
            miss(index, "unknown");
            check_size(index, keys.size());
        }
        break;
    case 8: {
        string buffer = "temporary buffer with enough characters to allocate";
        const auto original = buffer;
        index.put(buffer, 42);
        buffer.front() = 'X';
        hit(index, original, 42);
        miss(index, buffer);
        index.put(string("another temporary key"), 51);
        hit(index, "another temporary key", 51);
        break;
    }
    case 9:
        fill();
        check(index.erase("alpha"), "Erase existing key");
        check_size(index, 2);
        miss(index, "alpha");
        hit(index, "delta", 0);
        hit(index, "omega", 2);
        break;
    case 10:
        check(!index.erase("unknown"), "Erase from empty");
        fill();
        check(!index.erase("unknown"), "Erase missing key");
        check_size(index, 3);
        check(index.erase("delta") && !index.erase("delta"), "Repeat erase");
        check_size(index, 2);
        break;
    case 11:
        fill();
        for (auto key : keys) check(index.erase(key), "Erase all");
        check_size(index, 0);
        index.put("new", 99);
        hit(index, "new", 99);
        check_size(index, 1);
        break;
    case 12:
        check_size(index, 0);
        fill();
        check_size(index, 3);
        index.put("alpha", 25);
        check_size(index, 3);
        check(!index.erase("unknown"), "Missing erase");
        check_size(index, 3);
        check(index.erase("alpha"), "Existing erase");
        check_size(index, 2);
        index.clear();
        check_size(index, 0);
        break;
    case 13:
        fill();
        index.clear();
        check_size(index, 0);
        check(memory::live == empty, "Clear did not release storage");
        for (auto key : keys) miss(index, key);
        index.put("alpha", 17);
        hit(index, "alpha", 17);
        break;
    case 14:
        index.clear();
        index.clear();
        check_size(index, 0);
        fill();
        index.clear();
        index.clear();
        check_size(index, 0);
        index.put("fresh", 31);
        hit(index, "fresh", 31);
        break;
    case 15:
        fill();
        holder.reset();
        check(memory::live == before, "Destructor did not release storage");
        break;
    case 16: {
        const string prefix = "sharedprefix";
        const string long_key(4096, 'q');
        const auto similar = long_key.substr(0, 4095) + 'x';
        index.put(prefix, 76);
        index.put(long_key, 77);
        index.put(similar, 78);
        for (size_t i = 0; i < scale; ++i) index.put(prefix + to_string(i), static_cast<ListId>(i));
        for (size_t i = 0; i < scale; i += 2) check(index.erase(prefix + to_string(i)), "Scaled erase");
        for (size_t i = 0; i < scale; ++i) {
            const auto key = prefix + to_string(i);
            if (i % 2) hit(index, key, static_cast<ListId>(i));
            else miss(index, key);
        }
        hit(index, prefix, 76);
        hit(index, long_key, 77);
        hit(index, similar, 78);
        check_size(index, scale / 2 + 3);
        break;
    }
    case 17: {
        mt19937 rng(seed);
        map<string, ListId> expected;
        for (size_t i = 0; i < scale * 12; ++i) {
            auto key = "random" + to_string(rng() % scale);
            switch (rng() % 8) {
            case 0: case 1: case 2: case 3: {
                auto value = static_cast<ListId>(rng());
                index.put(key, value);
                expected[key] = value;
                break;
            }
            case 4:
                check(index.erase(key) == (expected.erase(key) == 1), "Random erase");
                break;
            case 5: case 6: {
                const auto found = expected.find(key);
                if (found == expected.end()) miss(index, key);
                else hit(index, key, found->second);
                break;
            }
            case 7:
                if (i % 53 == 0) {
                    index.clear();
                    expected.clear();
                }
                break;
            }
            check_size(index, expected.size());
        }
        for (const auto& entry : expected) hit(index, entry.first, entry.second);
        break;
    }
    case 18: {
        constexpr auto max_id = numeric_limits<ListId>::max();
        index.put("zero", 0);
        index.put("max", max_id);
        hit(index, "zero", 0);
        hit(index, "max", max_id);
        index.put("zero", max_id);
        index.put("max", 0);
        hit(index, "zero", max_id);
        hit(index, "max", 0);
        break;
    }
    default:
        throw logic_error("Unknown test");
    }
}

bool run_tests(string_view selection, size_t scale, uint32_t seed) {
    int attempted = 0;
    int passed = 0;
    for (int id = 1; id <= 20; ++id) {
        const string name = (id < 10 ? "T0" : "T") + to_string(id);
        if (selection != "all" && selection != name) continue;
        ++attempted;
        const auto before = memory::live;
        string failure;
        try {
            test(id, scale, seed);
        } catch (const exception& error) {
            failure = error.what();
        }
        if (memory::live != before) {
            if (!failure.empty()) failure += " | ";
            failure += "Tracked memory was not released";
        }
        if (failure.empty()) {
            ++passed;
            cout << "PASS " << name << '\n';
        } else {
            cout << "FAIL " << name << ": " << failure << '\n';
        }
    }
    if (!attempted) throw invalid_argument("Use --test all or --test T01 through T20");
    cout << "SUMMARY " << passed << '/' << attempted << '\n';
    return passed == attempted;
}

// Benchmark workload, file reader, and timing.
struct Operation {
    char kind;
    string word;
    ListId value = 0;
};

struct Workload {
    vector<Operation> build, queries, updates;
};

Workload synthetic_workload(size_t n, size_t queries, size_t updates,
                            uint32_t seed) {
    Workload work;
    mt19937 rng(seed);
    const auto key = [](size_t i) {
        return "term" + to_string(i);
    };
    for (size_t i = 0; i < n; ++i) work.build.push_back({'P', key(i), static_cast<ListId>(rng())});
    shuffle(work.build.begin(), work.build.end(), rng);
    for (size_t i = 0; i < queries; ++i) {
        const auto number = rng() % n;
        work.queries.push_back({'F', key(i % 4 == 0 ? n + number : number)});
    }
    for (size_t i = 0; i < updates; ++i) {
        const auto number = rng() % n;
        if (i % 4 == 0) work.updates.push_back({'P', key(2 * n + i), static_cast<ListId>(rng())});
        else if (i % 4 == 1) work.updates.push_back({'E', key(number)});
        else if (i % 4 == 2) work.updates.push_back({'P', key(number), static_cast<ListId>(rng())});
        else work.updates.push_back({'E', key(n + number)});
    }
    return work;
}

uint64_t number(string_view input, uint64_t max) {
    if (input.empty()) throw invalid_argument("Expected an unsigned integer");
    uint64_t value = 0;
    for (char digit : input) {
        if (digit < '0' || digit > '9') throw invalid_argument("Expected an unsigned integer");
        const auto next = static_cast<unsigned>(digit - '0');
        if (next > max || value > (max - next) / 10) throw out_of_range("Integer out of range");
        value = 10 * value + next;
    }
    return value;
}

Workload read_workload(const filesystem::path& path) {
    ifstream file(path);
    if (!file) throw runtime_error("Cannot open workload: " + path.string());
    Workload work;
    string line;
    const auto read_line = [&] {
        if (!getline(file, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
    };
    if (!read_line() || line != "phase,op,word,list_id")
        throw runtime_error("Invalid workload header");
    size_t row = 1;
    while (read_line()) {
        ++row;
        istringstream input(line);
        string phase, op, word, id;
        if (!getline(input, phase, ',') || !getline(input, op, ',')
            || !getline(input, word, ',') || word.empty() || !getline(input, id)
            || (op != "P" && id != "-"))
            throw runtime_error("Invalid workload row " + to_string(row));
        if (phase == "build" && op == "P") {
            work.build.push_back({'P', move(word),
                static_cast<ListId>(number(id, numeric_limits<ListId>::max()))});
        } else if (phase == "lookup" && op == "F") {
            work.queries.push_back({'F', move(word)});
        } else if (phase == "update" && (op == "P" || op == "E")) {
            const auto value = op == "P" ? static_cast<ListId>(number(id, numeric_limits<ListId>::max())) : 0;
            work.updates.push_back({op[0], move(word), value});
        } else {
            throw runtime_error("Invalid phase or operation on row " + to_string(row));
        }
    }
    if (file.bad()) throw runtime_error("Error reading workload");
    if (work.build.empty()) throw runtime_error("Workload must contain a build phase");
    return work;
}

void validate_index(Index& index, const map<string, ListId>& expected) {
    check_size(index, expected.size());
    for (const auto& entry : expected) hit(index, entry.first, entry.second);
}

void benchmark(const Workload& work) {
    using Clock = chrono::steady_clock;
    const auto seconds = [](Clock::duration duration) { return chrono::duration<double>(duration).count(); };
    constexpr ListId untouched = 0xdeadbeefu;
    vector<pair<bool, ListId>> answers(work.queries.size(), {false, untouched});
    vector<unsigned char> removed(work.updates.size());
    map<string, ListId> expected;
    for (const auto& op : work.build) expected[op.word] = op.value;

    const auto baseline = memory::live;
    memory::peak = baseline;
    const auto start_build = Clock::now();
    auto index = make_index("student");
    for (const auto& op : work.build) index->put(op.word, op.value);
    const auto end_build = Clock::now();
    const auto build_peak = memory::peak;
    validate_index(*index, expected);
    memory::peak = max(build_peak, memory::live);

    const auto start_lookup = Clock::now();
    for (size_t i = 0; i < work.queries.size(); ++i) {
        auto& answer = answers[i];
        answer.first = index->find(work.queries[i].word, answer.second);
    }
    const auto end_lookup = Clock::now();
    for (size_t i = 0; i < work.queries.size(); ++i) {
        const auto found = expected.find(work.queries[i].word);
        if (found == expected.end()) check(answers[i] == make_pair(false, untouched), "Incorrect benchmark miss");
        else check(answers[i] == make_pair(true, found->second), "Incorrect benchmark hit");
    }

    const auto start_update = Clock::now();
    for (size_t i = 0; i < work.updates.size(); ++i) {
        const auto& op = work.updates[i];
        if (op.kind == 'P') index->put(op.word, op.value);
        else removed[i] = index->erase(op.word);
    }
    const auto end_update = Clock::now();
    const auto peak_bytes = memory::peak - baseline;
    const auto build_time = end_build - start_build;
    const auto lookup_time = end_lookup - start_lookup;
    const auto update_time = end_update - start_update;
    for (size_t i = 0; i < work.updates.size(); ++i) {
        const auto& op = work.updates[i];
        if (op.kind == 'P') expected[op.word] = op.value;
        else check(removed[i] == expected.erase(op.word), "Incorrect benchmark erase");
    }
    validate_index(*index, expected);
    index.reset();
    check(memory::live == baseline, "Benchmark leaked tracked memory");
    cout << fixed << setprecision(9)
              << "build_seconds " << seconds(build_time) << '\n'
              << "lookup_seconds " << seconds(lookup_time) << '\n'
              << "update_seconds " << seconds(update_time) << '\n'
              << "total_seconds " << seconds(build_time + lookup_time + update_time) << '\n'
              << "peak_bytes " << peak_bytes << '\n';
}

// Demo and interactive command handling.
string read_text(const filesystem::path& path) {
    ifstream file(path, ios::binary);
    if (!file) throw runtime_error("Cannot open document: " + path.string());
    ostringstream text;
    text << file.rdbuf();
    if (file.bad() || text.bad()) throw runtime_error("Cannot read document: " + path.string());
    return text.str();
}

void print_results(Engine& engine, const vector<DocId>& matches) {
    cout << "results " << matches.size() << '\n';
    for (auto id : matches) engine.print(id);
}

void demo() {
    Engine engine;
    populate_demo(engine);
    cout << "> network\n";
    print_results(engine, engine.search("network"));
    cout << "> network AND security\n";
    print_results(engine, engine.search("network", "AND", "security"));
    cout << "> network OR data\n";
    print_results(engine, engine.search("network", "OR", "data"));
}

void app_help() {
    cout << "search WORD [AND|OR WORD]\nlist\nadd FILE\nreplace ID FILE\n"
                 "remove ID\nclear\nhelp\nquit\n"
                 "Quote paths with spaces. --data DIR loads .txt files in filename order.\n";
}

void app(const string& directory) {
    Engine engine;
    if (!directory.empty()) {
        vector<filesystem::path> paths;
        for (const auto& entry : filesystem::directory_iterator(directory)) {
            if (entry.is_regular_file() && entry.path().extension() == ".txt") paths.push_back(entry.path());
        }
        sort(paths.begin(), paths.end());
        for (const auto& path : paths) engine.add(path.filename().string(), read_text(path));
    }
    string line;
    while (cout << "> " && getline(cin, line)) {
        istringstream input(line);
        string command;
        if (!(input >> command)) continue;
        try {
            if (command == "search") {
                string left, op, right, extra;
                if (!(input >> left) || ((input >> op) && (!(input >> right) || (input >> extra))))
                    throw invalid_argument("Use search WORD [AND|OR WORD]");
                print_results(engine, engine.search(left, op, right));
                continue;
            }
            if (command == "add" || command == "replace" || command == "remove") {
                DocId id = 0;
                string argument, filename, extra;
                if (command != "add") {
                    if (!(input >> argument)) throw invalid_argument("Expected a document ID");
                    id = static_cast<DocId>(number(argument, numeric_limits<DocId>::max()));
                }
                if (command != "remove" && !(input >> quoted(filename, '"', '\0')))
                    throw invalid_argument("Expected a filename");
                if (input >> extra) throw invalid_argument("Unexpected argument");
                if (command == "add") {
                    const auto added = engine.add(filesystem::path(filename).filename().string(), read_text(filename));
                    cout << "added " << added << '\n';
                } else if (command == "replace") {
                    const bool replaced = engine.replace(id, filesystem::path(filename).filename().string(), read_text(filename));
                    cout << (replaced ? "replaced" : "missing") << '\n';
                } else {
                    cout << (engine.remove(id) ? "removed" : "missing") << '\n';
                }
                continue;
            }
            string extra;
            if (input >> extra) throw invalid_argument("Unexpected argument");
            if (command == "list") engine.list();
            else if (command == "clear") engine.clear();
            else if (command == "help") app_help();
            else if (command == "quit") break;
            else throw invalid_argument("Unknown command. Type help.");
        } catch (const exception& error) {
            cout << "error: " << error.what() << '\n';
        }
    }
}

void usage() {
    cout << "findfast --test all|T01..T20 [--scale N] [--seed N]\n"
                 "findfast --demo\nfindfast --app [--data DIR|--help]\n"
                 "findfast --bench [--n N] [--queries N] [--updates N] [--seed N]\n"
                 "findfast --bench --workload FILE (try data/small.csv)\n";
}
}

int main(int argc, char** argv) {
    using namespace findfast;
    try {
        if (argc == 1 || (argc == 2 && string_view(argv[1]) == "--help")) {
            usage();
            return 0;
        }
        const string_view mode = argv[1];
        if (mode == "--demo" && argc == 2) { demo(); return 0; }
        if (mode == "--app") {
            if (argc == 3 && string_view(argv[2]) == "--help") app_help();
            else if (argc == 2) app({});
            else if (argc == 4 && string_view(argv[2]) == "--data") app(argv[3]);
            else throw invalid_argument("Use --app [--data DIR|--help]");
            return 0;
        }
        if (mode == "--bench" && argc == 4 && string_view(argv[2]) == "--workload") {
            benchmark(read_workload(argv[3]));
            return 0;
        }
        if (mode != "--test" && mode != "--bench") throw invalid_argument("See --help");
        if (mode == "--test" && argc < 3) throw invalid_argument("Specify a test or all");
        constexpr auto max_seed = numeric_limits<uint32_t>::max();
        constexpr auto max_count = numeric_limits<size_t>::max() / 16;
        size_t scale = 100, n = 100, queries = 0, updates = 0;
        uint32_t seed = 42;
        set<string_view> options;
        for (int i = mode == "--test" ? 3 : 2; i < argc; i += 2) {
            const string_view option = argv[i];
            if (i + 1 == argc || !options.insert(option).second)
                throw invalid_argument("Missing value or repeated option");
            if (option == "--seed") seed = static_cast<uint32_t>(number(argv[i + 1], max_seed));
            else if (mode == "--test" && option == "--scale") scale = static_cast<size_t>(number(argv[i + 1], max_count));
            else if (mode == "--bench" && option == "--n") n = static_cast<size_t>(number(argv[i + 1], max_count));
            else if (mode == "--bench" && option == "--queries") queries = static_cast<size_t>(number(argv[i + 1], max_count));
            else if (mode == "--bench" && option == "--updates") updates = static_cast<size_t>(number(argv[i + 1], max_count));
            else throw invalid_argument("Unknown option");
        }
        if (mode == "--test") {
            if (!scale) throw invalid_argument("--scale must be positive");
            return run_tests(argv[2], scale, seed) ? 0 : 1;
        }
        if (!n) throw invalid_argument("--n must be positive");
        if (!options.count("--queries")) queries = 2 * n;
        if (!options.count("--updates")) updates = n;
        benchmark(synthetic_workload(n, queries, updates, seed));
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
