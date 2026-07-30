/* Copyright 2026 Man Group Operations Limited
 *
 * Use of this software is governed by the Business Source License 1.1 included in the file licenses/BSL.txt.
 *
 * As of the Change Date specified in that file, in accordance with the Business Source License, use of this software
 * will be governed by the Apache License, version 2.0.
 */

#pragma once

#include <arcticdb/entity/stream_descriptor.hpp>

#include <span>

namespace arcticdb {

// How a column present in some schemas but missing from others is treated.
//   Raise - every schema must carry the same non-index columns (static append/update).
//   Drop  - keep only the columns present in all of them (concat inner join).
//   Keep  - keep the union of columns (dynamic append/update, concat outer join).
enum class MissingColumnPolicy { Raise, Drop, Keep };

// How the type of a column present in more than one schema is reconciled.
//   Static         - promote empty->concrete and fixed->dynamic string, otherwise the types must be
//                    trivially compatible or the combine raises.
//   Dynamic        - promote to a type that represents both exactly (has_valid_common_type), raising if
//                    there is none.
//   MostPermissive - as Dynamic, but fall back to float64 when no exact common type exists
//                    (promotable_type), so mixed-signedness 64-bit ints combine instead of raising.
//                    Applies to data columns only: required fields always use Dynamic, because index
//                    levels and the Series value column must preserve their values exactly.
enum class TypePromotionPolicy { Static, Dynamic, MostPermissive };

// How a mismatch in the names of the required (index / Series value) fields is treated.
//   Raise           - the required field names must match (append/update).
//   ReconcileToFake - reconcile mismatched names to the unnamed-multiindex naming scheme and record
//                     the position in the output multi-index fake_field_pos (concat).
enum class RequiredNameMismatchPolicy { Raise, ReconcileToFake };

struct SchemaCombineOptions {
    MissingColumnPolicy missing_column;
    TypePromotionPolicy type_promotion;
    RequiredNameMismatchPolicy name_mismatch;
};

inline SchemaCombineOptions append_or_update_options(bool dynamic_schema) {
    if (dynamic_schema) {
        return {MissingColumnPolicy::Keep, TypePromotionPolicy::Dynamic, RequiredNameMismatchPolicy::Raise};
    }
    return {MissingColumnPolicy::Raise, TypePromotionPolicy::Static, RequiredNameMismatchPolicy::Raise};
}

// Multi-symbol join utilities
enum class JoinType : uint8_t { OUTER, INNER };

inline SchemaCombineOptions concat_options(JoinType join_type) {
    const auto missing_column = join_type == JoinType::OUTER ? MissingColumnPolicy::Keep : MissingColumnPolicy::Drop;
    return {missing_column, TypePromotionPolicy::MostPermissive, RequiredNameMismatchPolicy::ReconcileToFake};
}

// Combine schemas into one. Resolves differences according to SchemaCombineOptions. The first schema is the
// base: its column order leads the output, and for append/update it is the existing symbol's schema.
// Takes all the schemas at once rather than folding pairwise because an inner join cannot decide whether two
// incompatible types matter until it knows which columns survive into the output.
entity::OutputSchema combine_schema(std::span<const entity::OutputSchema> schemas, const SchemaCombineOptions& options);

} // namespace arcticdb
