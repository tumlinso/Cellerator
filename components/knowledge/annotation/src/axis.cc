#include <Cellerator/knowledge/annotation/axis.hh>

namespace cellerator::knowledge::annotation {
namespace {

bool valid_text(AnnotationText text) noexcept { return !text.size || text.data; }

bool named(AnnotationText text) noexcept {
    return text.size && text.data && !__builtin_memchr(text.data, 0, text.size);
}

int compare(AnnotationText a, AnnotationText b) noexcept {
    const size_t n = a.size < b.size ? a.size : b.size;
    const int prefix = n ? __builtin_memcmp(a.data, b.data, n) : 0;
    return prefix ? prefix : a.size < b.size ? -1 : a.size > b.size;
}

int compare(AnnotationKey a, AnnotationKey b) noexcept {
    return a.kind != b.kind ? (a.kind < b.kind ? -1 : 1) : compare(a.text, b.text);
}

template<class Less>
void sift(size_t* order, size_t root, size_t n, Less less) noexcept {
    const size_t value = order[root];
    while (root < n/2) {
        size_t child = 2*root + 1;
        if (child + 1 < n && less(order[child], order[child+1])) ++child;
        if (!less(value, order[child])) break;
        order[root] = order[child]; root = child;
    }
    order[root] = value;
}

template<class Less>
void sort(size_t* order, size_t n, Less less) noexcept {
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = n/2; i; --i) sift(order, i-1, n, less);
    for (size_t end = n; end > 1;) {
        const size_t last = order[--end];
        order[end] = order[0]; order[0] = last;
        sift(order, 0, end, less);
    }
}

bool valid_identity(const ReferenceIdentity& ref) noexcept {
    return ref.taxon && named(ref.assembly) && named(ref.release)
        && named(ref.identifier_namespace) && named(ref.revision);
}

void record_match(AnnotationKey key, size_t record, bool conflict, const AnnotationKey* keys,
                  const size_t* order, size_t n, AxisMatch* matches) noexcept {
    if (!key.text.size) return;
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi-lo)/2;
        if (compare(keys[order[mid]], key) < 0) lo = mid + 1;
        else hi = mid;
    }
    if (lo == n || compare(keys[order[lo]], key)) return;
    auto& match = matches[order[lo]];
    if (match.record == record) return;
    match = !conflict && match.status == AnnotationMatch::missing
        ? AxisMatch{record, AnnotationMatch::mapped}
        : AxisMatch{missing_position, AnnotationMatch::ambiguous};
}

} // namespace

bool same_reference(const ReferenceIdentity& a, const ReferenceIdentity& b) noexcept {
    return valid_identity(a) && valid_identity(b) && a.taxon == b.taxon
        && !compare(a.assembly, b.assembly) && !compare(a.release, b.release)
        && !compare(a.identifier_namespace, b.identifier_namespace)
        && !compare(a.revision, b.revision);
}

AnnotationBindStatus bind_axis(
    ReferenceView reference, const ReferenceIdentity& expected,
    const AnnotationKey* keys, size_t n, AxisMatch* matches, size_t match_capacity,
    size_t* key_order, size_t key_capacity, size_t* record_order, size_t record_capacity,
    AnnotationAxis* out) noexcept {
    if (!out) return AnnotationBindStatus::invalid_axis;
    *out = {};
    const auto [rows, count] = reference.catalog;
    if (!valid_identity(reference.identity) || (count && !rows))
        return AnnotationBindStatus::invalid_reference;
    if (!same_reference(reference.identity, expected)) return AnnotationBindStatus::reference_mismatch;
    if (n && !keys) return AnnotationBindStatus::invalid_axis;
    if (!n) {
        *out = {reference, nullptr, 0};
        return AnnotationBindStatus::success;
    }
    if (!matches || match_capacity < n || !key_order || key_capacity < n
        || (count && (!record_order || record_capacity < count)))
        return AnnotationBindStatus::insufficient_storage;
    for (size_t i = 0; i < n; ++i)
        if (keys[i].kind > IdentifierKind::alias || !valid_text(keys[i].text))
            return AnnotationBindStatus::invalid_axis;
    for (size_t i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (!named(row.id) || !valid_text(row.symbol) || (row.alias_count && !row.aliases))
            return AnnotationBindStatus::invalid_reference;
        for (size_t a = 0; a < row.alias_count; ++a)
            if (!valid_text(row.aliases[a])) return AnnotationBindStatus::invalid_reference;
    }

    sort(key_order, n, [keys](size_t a, size_t b) { return compare(keys[a], keys[b]) < 0; });
    sort(record_order, count, [rows](size_t a, size_t b) {
        const int cmp = compare(rows[a].id, rows[b].id);
        return cmp ? cmp < 0 : a < b;
    });
    for (size_t i = 0; i < n; ++i) matches[i] = {};
    for (size_t i = 0; i < count;) {
        const auto id = rows[record_order[i]].id;
        size_t j = i, canonical = record_order[i];
        AnnotationText symbol{};
        bool conflict = false;
        do {
            const size_t r = record_order[j++];
            const auto candidate = rows[r].symbol;
            if (candidate.size && symbol.size && compare(symbol, candidate)) conflict = true;
            if (candidate.size && !symbol.size) {
                symbol = candidate; canonical = r;
            }
        } while (j < count && !compare(rows[record_order[j]].id, id));

        record_match({IdentifierKind::canonical_id, id}, canonical, conflict, keys, key_order, n, matches);
        while (i < j) {
            const auto& row = rows[record_order[i++]];
            record_match({IdentifierKind::symbol, row.symbol}, canonical, conflict, keys, key_order, n, matches);
            for (size_t a = 0; a < row.alias_count; ++a)
                record_match({IdentifierKind::alias, row.aliases[a]}, canonical, conflict, keys, key_order, n, matches);
        }
    }
    for (size_t i = 0; i < n;) {
        const size_t key = key_order[i++];
        while (i < n && !compare(keys[key], keys[key_order[i]]))
            matches[key_order[i++]] = matches[key];
    }
    *out = {reference, matches, n};
    return AnnotationBindStatus::success;
}

AnnotationBindStatus bind_subset(
    ReferenceView reference, AnnotationAxis axis, GeneSubset subset,
    SubsetMatch* matches, size_t match_capacity, size_t* order, size_t axis_capacity) noexcept {
    const auto [rows, count] = reference.catalog;
    if (!same_reference(reference.identity, axis.reference.identity)
        || rows != axis.reference.catalog.records || count != axis.reference.catalog.count)
        return AnnotationBindStatus::reference_mismatch;
    if ((count && !rows) || (axis.count && !axis.matches)) return AnnotationBindStatus::invalid_axis;
    if (subset.count && !subset.indices) return AnnotationBindStatus::invalid_subset;
    if (!subset.count) return AnnotationBindStatus::success;
    if (!matches || match_capacity < subset.count || (axis.count && (!order || axis_capacity < axis.count)))
        return AnnotationBindStatus::insufficient_storage;
    for (size_t i = 0; i < axis.count; ++i) {
        const auto& m = axis.matches[i];
        if (m.status > AnnotationMatch::ambiguous
            || (m.status == AnnotationMatch::mapped && (m.record >= count || !named(rows[m.record].id))))
            return AnnotationBindStatus::invalid_axis;
    }
    for (size_t i = 0; i < subset.count; ++i)
        if (subset.indices[i] >= count || !named(rows[subset.indices[i]].id))
            return AnnotationBindStatus::invalid_subset;

    const auto id = [axis, rows](size_t i) {
        const auto& match = axis.matches[i];
        return match.status == AnnotationMatch::mapped ? rows[match.record].id : AnnotationText{};
    };
    sort(order, axis.count, [&](size_t a, size_t b) { return compare(id(a), id(b)) < 0; });
    for (size_t i = 0; i < subset.count; ++i) {
        const auto key = rows[subset.indices[i]].id;
        size_t lo = 0, hi = axis.count;
        while (lo < hi) {
            const size_t mid = lo + (hi-lo)/2;
            if (compare(id(order[mid]), key) < 0) lo = mid + 1;
            else hi = mid;
        }
        matches[i] = lo == axis.count || compare(id(order[lo]), key) ? SubsetMatch{}
            : lo+1 < axis.count && !compare(id(order[lo+1]), key)
                ? SubsetMatch{missing_position, AnnotationMatch::ambiguous}
                : SubsetMatch{order[lo], AnnotationMatch::mapped};
    }
    return AnnotationBindStatus::success;
}

} // namespace cellerator::knowledge::annotation
