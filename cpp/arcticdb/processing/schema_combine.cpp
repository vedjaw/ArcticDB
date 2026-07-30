/* Copyright 2026 Man Group Operations Limited
 *
 * Use of this software is governed by the Business Source License 1.1 included in the file licenses/BSL.txt.
 *
 * As of the Change Date specified in that file, in accordance with the Business Source License, use of this software
 * will be governed by the Apache License, version 2.0.
 */

#include <arcticdb/processing/schema_combine.hpp>

#include <google/protobuf/util/message_differencer.h>

#include <arcticdb/entity/type_utils.hpp>
#include <arcticdb/entity/types_proto.hpp>
#include <arcticdb/entity/timeseries_descriptor.hpp>
#include <arcticdb/log/log.hpp>
#include <arcticdb/util/preconditions.hpp>
#include <arcticdb/util/type_traits.hpp>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace arcticdb {

using namespace proto::descriptors;
using entity::DataType;
using entity::Field;
using entity::IndexDescriptorImpl;
using entity::OutputSchema;
using entity::StreamDescriptor;
using entity::TypeDescriptor;

namespace {

// The number of leading fields that make up the index (plus the value column for a Series).
uint32_t required_fields_count(const StreamDescriptor& stream_desc, const NormalizationMetadata& norm_meta) {
    if (norm_meta.has_df() && norm_meta.df().common().has_multi_index()) {
        // The field count in the norm metadata is one less than the actual number of levels in the multiindex.
        return norm_meta.df().common().multi_index().field_count() + 1;
    } else if (norm_meta.has_series() && norm_meta.series().common().has_multi_index()) {
        return norm_meta.series().common().multi_index().field_count() + 2;
    } else {
        return stream_desc.index().field_count() + (norm_meta.has_series() ? 1 : 0);
    }
}

bool operator==(
        const NormalizationMetadata_Pandas_ColumnName& lhs, const NormalizationMetadata_Pandas_ColumnName& rhs
) {
    return lhs.is_empty() == rhs.is_empty() && lhs.is_int() == rhs.is_int() && lhs.is_none() == rhs.is_none() &&
           lhs.original_name() == rhs.original_name();
}

template<typename ColumnNameMapParent>
requires util::any_of<
        ColumnNameMapParent, NormalizationMetadata_NormalisedTimeSeries, NormalizationMetadata_PandasDataFrame>
void accumulate_norm_metadata_column_names(ColumnNameMapParent& accumulated, const ColumnNameMapParent& new_entry) {
    accumulated.set_has_synthetic_columns(accumulated.has_synthetic_columns() && new_entry.has_synthetic_columns());
    auto* accumulated_col_names = accumulated.mutable_common()->mutable_col_names();
    for (auto& [col_name, col_name_info] : new_entry.common().col_names()) {
        if (const auto it = accumulated_col_names->find(col_name); it != accumulated_col_names->end()) {
            normalization::check<ErrorCode::E_INCOMPATIBLE_OBJECTS>(
                    it->second == col_name_info,
                    "Merging column name normalization for column: \"{}\" does not allow different ColumnName "
                    "settings for columns named the same way.",
                    col_name
            );
        }
    }
    accumulated_col_names->insert(new_entry.common().col_names().begin(), new_entry.common().col_names().end());
}

void accumulate_norm_metadata_column_names(NormalizationMetadata& accumulated, const NormalizationMetadata& new_entry) {
    if (accumulated.has_df()) {
        ARCTICDB_DEBUG_CHECK(
                ErrorCode::E_ASSERTION_FAILURE,
                new_entry.has_df(),
                "Mismatching normalization metadata types in accumulation"
        );
        accumulate_norm_metadata_column_names(*accumulated.mutable_df(), new_entry.df());
    } else if (accumulated.has_series()) {
        ARCTICDB_DEBUG_CHECK(
                ErrorCode::E_ASSERTION_FAILURE,
                new_entry.has_series(),
                "Mismatching normalization metadata types in accumulation"
        );
        accumulate_norm_metadata_column_names(*accumulated.mutable_series(), new_entry.series());
    }
}

// Pairwise merge of two normalization metadata objects, reconciling series/index names, timezones, RangeIndex
// start/step and multi-index fields.
NormalizationMetadata accumulate_norm_metadata(
        const NormalizationMetadata& accumulated, const NormalizationMetadata& other,
        std::unordered_set<size_t>& fake_field_pos_acc
) {
    // Arrow + Arrow: compatible as long as both have the same has_index; keep the accumulated metadata.
    if (accumulated.has_experimental_arrow() && other.has_experimental_arrow()) {
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                accumulated.experimental_arrow().has_index() == other.experimental_arrow().has_index(),
                "Cannot join indexed arrow data with unindexed arrow data"
        );
        return accumulated;
    }

    // One arrow, one pandas: pandas is preferred as it carries more detail. Compatible when
    // arrow.has_index() == pandas.index().is_physically_stored().
    if (accumulated.has_experimental_arrow() || other.has_experimental_arrow()) {
        const auto& arrow_meta = accumulated.has_experimental_arrow() ? accumulated : other;
        const auto& pandas_meta = accumulated.has_experimental_arrow() ? other : accumulated;
        const auto& common = pandas_meta.has_series() ? pandas_meta.series().common() : pandas_meta.df().common();
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                common.has_index(), "Cannot join arrow-written data with multi-indexed pandas data"
        );
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                arrow_meta.experimental_arrow().has_index() == common.index().is_physically_stored(),
                "Cannot join unindexed with indexed data"
        );
        return pandas_meta;
    }

    // Pandas + Pandas.
    schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
            accumulated.has_series() == other.has_series(), "Multi-symbol joins cannot join a Series to a DataFrame"
    );

    auto res = accumulated;
    auto* res_common = res.has_series() ? res.mutable_series()->mutable_common() : res.mutable_df()->mutable_common();
    const auto& other_common = other.has_series() ? other.series().common() : other.df().common();

    if (res.has_series()) {
        if (res_common->name() != other_common.name() || !other_common.has_name() || !res_common->has_name()) {
            res_common->set_name("");
            res_common->set_has_name(false);
        }
    }

    schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
            other_common.has_multi_index() == res_common->has_multi_index(), "Mismatching norm metadata in schema join"
    );

    if (res_common->has_multi_index()) {
        auto* res_index = res_common->mutable_multi_index();
        const auto& other_index = other_common.multi_index();
        if (other_index.name() != res_index->name() || other_index.is_int() != res_index->is_int()) {
            res_index->clear_name();
            res_index->set_is_int(false);
        }
        if (other_index.tz() != res_index->tz()) {
            res_index->clear_tz();
        }
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                other_index.field_count() == res_index->field_count(), "Mismatching norm metadata in schema join"
        );
        for (const auto& [idx, idx_timezone] : other_index.timezone()) {
            if ((*res_index->mutable_timezone())[idx] != idx_timezone) {
                (*res_index->mutable_timezone())[idx] = "";
            }
        }
        fake_field_pos_acc.insert(other_index.fake_field_pos().begin(), other_index.fake_field_pos().end());
    } else {
        auto* res_index = res_common->mutable_index();
        const auto& other_index = other_common.index();
        if (other_index.name() != res_index->name() || other_index.is_int() != res_index->is_int() ||
            other_index.fake_name() || res_index->fake_name()) {
            res_index->set_name("index");
            res_index->set_is_int(false);
            res_index->set_fake_name(true);
        }
        if (other_index.tz() != res_index->tz()) {
            res_index->clear_tz();
        }
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                other_index.is_physically_stored() == res_index->is_physically_stored(),
                "Mismatching norm metadata in schema join"
        );
        if (other_index.step() != res_index->step()) {
            log::version().warn("Mismatching RangeIndexes being combined, setting to start=0, step=1");
            res_index->set_start(0);
            res_index->set_step(1);
        }
    }
    accumulate_norm_metadata_column_names(res, other);
    return res;
}

// Reconcile the type of a field present in more than one schema, returning nullopt when there is no
// acceptable common type. Callers that must have a type turn that into an error; the inner join defers,
// because a column with no common type does not matter if it does not reach the output.
std::optional<TypeDescriptor> try_combine_field_type(
        const TypeDescriptor& base, const TypeDescriptor& other, TypePromotionPolicy policy
) {
    if (base == other) {
        return base;
    }
    switch (policy) {
    case TypePromotionPolicy::Dynamic:
        return has_valid_common_type(base, other);
    case TypePromotionPolicy::MostPermissive:
        return promotable_type(base, other);
    case TypePromotionPolicy::Static:
        // Only empty->concrete and fixed->dynamic string promotions are allowed; anything else has to be
        // byte-compatible already.
        if (is_empty_type(base.data_type())) {
            return other;
        }
        if (is_empty_type(other.data_type())) {
            return base;
        }
        if (is_sequence_type(base.data_type()) && is_sequence_type(other.data_type()) &&
            is_dynamic_string_type(base.data_type()) != is_dynamic_string_type(other.data_type())) {
            return is_dynamic_string_type(base.data_type()) ? base : other;
        }
        return trivially_compatible_types(base, other) ? std::optional{base} : std::nullopt;
    }
    return std::nullopt;
}

TypeDescriptor combine_field_type(
        const TypeDescriptor& base, const TypeDescriptor& other, TypePromotionPolicy policy, std::string_view name
) {
    const auto combined = try_combine_field_type(base, other, policy);
    schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
            combined.has_value(), "No common type between {} and {} for column {}", base, other, name
    );
    return *combined;
}

// An EMPTY index is compatible with everything and defers to the concrete one; otherwise the type and field
// count must match. Deliberately the same for append and concat - concat should be no stricter than append.
IndexDescriptorImpl combine_index_descriptors(std::span<const OutputSchema> schemas) {
    auto result = schemas.front().stream_descriptor().index();
    for (const auto& schema : schemas.subspan(1)) {
        const auto& other = schema.stream_descriptor().index();
        if (other.type() == IndexDescriptorImpl::Type::EMPTY) {
            continue;
        }
        if (result.type() == IndexDescriptorImpl::Type::EMPTY) {
            result = other;
            continue;
        }
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                result.type() == other.type(),
                "Cannot combine {} index with {} index",
                index_type_to_str(other.type()),
                index_type_to_str(result.type())
        );
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                result.field_count() == other.field_count(),
                "Mismatching index field count when combining schemas: {} and {}",
                result.field_count(),
                other.field_count()
        );
    }
    return result;
}

// Merge the required fields - the index levels, plus the value column for a Series - which are always the
// leading fields. Returns the positions where the names differed, which drive the output multi-index
// fake_field_pos for concat.
std::unordered_set<size_t> add_required_fields(
        StreamDescriptor& out, std::span<const OutputSchema> schemas, std::span<const uint32_t> schema_required_fields,
        uint32_t required_fields, const SchemaCombineOptions& options
) {
    std::unordered_set<size_t> non_matching_name_indices;
    if (required_fields == 0) {
        return non_matching_name_indices;
    }
    // Required fields never take the float64 fallback: index levels and the Series value column have to
    // represent their values exactly, even where the data columns are allowed to lose precision.
    const auto policy = options.type_promotion == TypePromotionPolicy::MostPermissive ? TypePromotionPolicy::Dynamic
                                                                                      : options.type_promotion;
    std::vector<std::pair<std::string, TypeDescriptor>> fields;
    fields.reserve(required_fields);
    for (size_t schema_idx = 0; schema_idx < schemas.size(); ++schema_idx) {
        // Schemas that carry fewer leading fields than the output - one written with an empty index - have no
        // index fields of their own to contribute, so they take the combined ones as they stand.
        if (schema_required_fields[schema_idx] != required_fields) {
            continue;
        }
        const auto& desc = schemas[schema_idx].stream_descriptor();
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                desc.field_count() >= required_fields,
                "Expected at least {} fields for index, but received {}",
                required_fields,
                desc.field_count()
        );
        for (uint32_t idx = 0; idx < required_fields; ++idx) {
            const auto& field = desc.field(idx);
            if (idx >= fields.size()) {
                fields.emplace_back(std::string(field.name()), field.type());
                continue;
            }
            auto& [name, type] = fields[idx];
            type = combine_field_type(type, field.type(), policy, name);
            if (name != field.name()) {
                schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                        options.name_mismatch == RequiredNameMismatchPolicy::ReconcileToFake,
                        "Index field names must match when combining schemas: {} and {}",
                        name,
                        field.name()
                );
                non_matching_name_indices.emplace(idx);
            }
        }
    }
    for (uint32_t idx = 0; idx < required_fields; ++idx) {
        const auto& [name, type] = fields[idx];
        if (non_matching_name_indices.contains(idx)) {
            // Use the same naming scheme as _normalization.py does for unnamed multiindex levels, so that
            // later processing which looks for columns of that form keeps working.
            out.fields().add_field(type, idx == 0 ? "index" : fmt::format("__fkidx__{}", idx));
        } else {
            out.add_scalar_field(type.data_type(), name);
        }
    }
    return non_matching_name_indices;
}

// Non-index columns of a schema, in descriptor order, as (name, type) pairs.
std::vector<std::pair<std::string, TypeDescriptor>> data_columns(const StreamDescriptor& desc, uint32_t skip) {
    std::vector<std::pair<std::string, TypeDescriptor>> out;
    out.reserve(desc.field_count() - skip);
    for (uint32_t idx = skip; idx < desc.field_count(); ++idx) {
        const auto& field = desc.field(idx);
        out.emplace_back(std::string(field.name()), field.type());
    }
    return out;
}

void add_identical_data_columns(
        StreamDescriptor& out, std::span<const OutputSchema> schemas, std::span<const uint32_t> schema_required_fields,
        const SchemaCombineOptions& options
) {
    auto columns = data_columns(schemas.front().stream_descriptor(), schema_required_fields.front());
    for (size_t schema_idx = 1; schema_idx < schemas.size(); ++schema_idx) {
        const auto& schema = schemas[schema_idx];
        const auto other_columns = data_columns(schema.stream_descriptor(), schema_required_fields[schema_idx]);
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                columns.size() == other_columns.size(),
                "Mismatching column count when combining schemas: {} and {}",
                columns.size(),
                other_columns.size()
        );
        for (size_t idx = 0; idx < columns.size(); ++idx) {
            auto& [name, type] = columns[idx];
            const auto& [other_name, other_type] = other_columns[idx];
            schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                    name == other_name, "Mismatching column name when combining schemas: {} and {}", name, other_name
            );
            type = combine_field_type(type, other_type, options.type_promotion, name);
        }
    }
    for (const auto& [name, type] : columns) {
        out.add_scalar_field(type.data_type(), name);
    }
}

void add_common_data_columns(
        StreamDescriptor& out, std::span<const OutputSchema> schemas, std::span<const uint32_t> schema_required_fields,
        const SchemaCombineOptions& options
) {
    const auto base_columns = data_columns(schemas.front().stream_descriptor(), schema_required_fields.front());
    // The combined type is optional because two schemas may disagree irreconcilably about a column that a
    // third schema does not have at all, in which case the column is dropped and the clash is irrelevant.
    // Cannot use ankerl::unordered_dense as its iterators are not stable across erase.
    std::unordered_map<std::string, std::optional<TypeDescriptor>> columns_to_keep;
    for (const auto& [name, type] : base_columns) {
        columns_to_keep.emplace(name, type);
    }
    for (size_t schema_idx = 1; schema_idx < schemas.size(); ++schema_idx) {
        ankerl::unordered_dense::map<std::string, TypeDescriptor> other_columns;
        for (const auto& [name, type] :
             data_columns(schemas[schema_idx].stream_descriptor(), schema_required_fields[schema_idx])) {
            other_columns.emplace(name, type);
        }
        for (auto it = columns_to_keep.begin(); it != columns_to_keep.end();) {
            const auto other_it = other_columns.find(it->first);
            if (other_it == other_columns.end()) {
                it = columns_to_keep.erase(it);
                continue;
            }
            if (it->second.has_value()) {
                it->second = try_combine_field_type(*it->second, other_it->second, options.type_promotion);
            }
            ++it;
        }
    }
    // Everything retained was present in every schema, so emit it in the base schema's order.
    for (const auto& [name, _] : base_columns) {
        if (const auto it = columns_to_keep.find(name); it != columns_to_keep.end()) {
            schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                    it->second.has_value(), "No common type for column {} when combining schemas", name
            );
            out.add_scalar_field(it->second->data_type(), name);
        }
    }
}

void add_all_data_columns(
        StreamDescriptor& out, std::span<const OutputSchema> schemas, std::span<const uint32_t> schema_required_fields,
        const SchemaCombineOptions& options
) {
    ankerl::unordered_dense::map<std::string, TypeDescriptor> columns_to_keep;
    // Maintain the order in which the columns first appeared across the schemas.
    std::vector<std::string> column_names_to_keep;
    for (size_t schema_idx = 0; schema_idx < schemas.size(); ++schema_idx) {
        for (const auto& [name, type] :
             data_columns(schemas[schema_idx].stream_descriptor(), schema_required_fields[schema_idx])) {
            if (const auto [it, inserted] = columns_to_keep.try_emplace(name, type); inserted) {
                column_names_to_keep.emplace_back(name);
            } else {
                it->second = combine_field_type(it->second, type, options.type_promotion, name);
            }
        }
    }
    for (const auto& name : column_names_to_keep) {
        out.add_scalar_field(columns_to_keep.at(name).data_type(), name);
    }
}

void add_data_columns(
        StreamDescriptor& out, std::span<const OutputSchema> schemas, std::span<const uint32_t> schema_required_fields,
        const SchemaCombineOptions& options
) {
    switch (options.missing_column) {
    case MissingColumnPolicy::Raise:
        add_identical_data_columns(out, schemas, schema_required_fields, options);
        return;
    case MissingColumnPolicy::Drop:
        add_common_data_columns(out, schemas, schema_required_fields, options);
        return;
    case MissingColumnPolicy::Keep:
        add_all_data_columns(out, schemas, schema_required_fields, options);
        return;
    }
}

template<typename CommonNormalization>
requires util::any_of<
        CommonNormalization, proto::descriptors::NormalizationMetadata_Pandas,
        proto::descriptors::NormalizationMetadata_NormalisedTimeSeries>
void take_new_index(CommonNormalization& dest_common, const CommonNormalization& source_common) {
    // Last-write-wins for the RangeIndex, see Monday 9797097831.
    if (dest_common.has_index()) {
        *dest_common.mutable_index() = source_common.index();
    } else if (dest_common.has_multi_index()) {
        *dest_common.mutable_multi_index() = source_common.multi_index();
    }
}

template<typename CommonNormalization>
requires util::any_of<
        CommonNormalization, proto::descriptors::NormalizationMetadata_Pandas,
        proto::descriptors::NormalizationMetadata_NormalisedTimeSeries>
void overwrite_index_tz(CommonNormalization& dest_common, const CommonNormalization& source_common) {
    // The new frame's timezone overwrites the existing one. It's a known bug, see Monday 12029540807.
    if (dest_common.has_multi_index()) {
        dest_common.mutable_multi_index()->set_tz(source_common.multi_index().tz());
    } else {
        dest_common.mutable_index()->set_tz(source_common.index().tz());
    }
}

// Append/update normalization merge. Column names accumulate, the RangeIndex name is last-write-wins, the
// timeseries timezone is overwritten by the new frame, and arrow per-column metadata is reconciled. The numpy
// shape[0] bump needs row counts so it stays in the caller's TSD assembly.
NormalizationMetadata append_merge_norm_metadata(
        const NormalizationMetadata& base, const NormalizationMetadata& other, IndexDescriptorImpl::Type index_type
) {
    if (index_type == IndexDescriptorImpl::Type::EMPTY) {
        return other;
    }
    NormalizationMetadata result = base;
    accumulate_norm_metadata_column_names(result, other);
    if (result.has_experimental_arrow()) {
        result = other;
        auto& new_col_meta_map = *result.mutable_experimental_arrow()->mutable_columns();
        const auto& old_col_meta_map = base.experimental_arrow().columns();
        for (const auto& [col_name, old_col_meta] : old_col_meta_map) {
            if (auto it = new_col_meta_map.find(col_name); it != new_col_meta_map.end()) {
                if (!google::protobuf::util::MessageDifferencer::Equals(old_col_meta, it->second)) {
                    it->second.clear_timezone();
                }
            } else {
                new_col_meta_map[col_name] = old_col_meta;
            }
        }
    }
    if (index_type == IndexDescriptorImpl::Type::ROWCOUNT) {
        if (result.has_series()) {
            take_new_index(*result.mutable_series()->mutable_common(), other.series().common());
        } else if (result.has_df()) {
            take_new_index(*result.mutable_df()->mutable_common(), other.df().common());
        }
    } else if (index_type == IndexDescriptorImpl::Type::TIMESTAMP) {
        if (result.has_series()) {
            overwrite_index_tz(*result.mutable_series()->mutable_common(), other.series().common());
        } else if (result.has_df()) {
            overwrite_index_tz(*result.mutable_df()->mutable_common(), other.df().common());
        }
    }
    return result;
}

NormalizationMetadata reconcile_norm_metadata(
        std::span<const OutputSchema> schemas, std::unordered_set<size_t>& non_matching_name_indices
) {
    for (const auto& schema : schemas) {
        schema::check<ErrorCode::E_DESCRIPTOR_MISMATCH>(
                schema.norm_metadata_.has_experimental_arrow() || schema.norm_metadata_.has_series() ||
                        schema.norm_metadata_.has_df(),
                "Multi-symbol joins only supported with Arrow, Series, and DataFrames"
        );
    }
    // A schema written with an empty index describes no index at all, so it has nothing to say about the
    // combined one and would otherwise be rejected for disagreeing about whether the index is stored.
    std::vector<const OutputSchema*> contributing;
    contributing.reserve(schemas.size());
    for (const auto& schema : schemas) {
        if (schema.stream_descriptor().index().type() != IndexDescriptorImpl::Type::EMPTY) {
            contributing.emplace_back(&schema);
        }
    }
    if (contributing.empty()) {
        for (const auto& schema : schemas) {
            contributing.emplace_back(&schema);
        }
    }
    auto result = contributing.front()->norm_metadata_;
    for (auto it = std::next(contributing.begin()); it != contributing.end(); ++it) {
        result = accumulate_norm_metadata(result, (*it)->norm_metadata_, non_matching_name_indices);
    }
    // Apply the accumulated fake positions to the output multi-index. Includes the result's own, so that a
    // single input schema keeps the positions it arrived with.
    auto* common = result.has_series() ? result.mutable_series()->mutable_common()
                   : result.has_df()   ? result.mutable_df()->mutable_common()
                                       : nullptr;
    if (common && common->has_multi_index()) {
        auto* index = common->mutable_multi_index();
        for (auto pos : index->fake_field_pos()) {
            non_matching_name_indices.insert(pos);
        }
        index->clear_fake_field_pos();
        for (auto idx : non_matching_name_indices) {
            index->add_fake_field_pos(idx);
        }
        if (non_matching_name_indices.contains(0)) {
            index->set_name("index");
        }
    }
    return result;
}

NormalizationMetadata append_norm_metadata(std::span<const OutputSchema> schemas) {
    auto result = schemas.front().norm_metadata_;
    // The merge depends on the index type of the data being appended to, not of the combined result: an
    // existing empty index means the new metadata replaces it outright.
    auto index_type = schemas.front().stream_descriptor().index().type();
    for (const auto& schema : schemas.subspan(1)) {
        result = append_merge_norm_metadata(result, schema.norm_metadata_, index_type);
        if (index_type == IndexDescriptorImpl::Type::EMPTY) {
            index_type = schema.stream_descriptor().index().type();
        }
    }
    return result;
}

} // namespace

OutputSchema combine_schema(std::span<const OutputSchema> schemas, const SchemaCombineOptions& options) {
    util::check(!schemas.empty(), "Cannot combine an empty list of schemas");
    const auto index_desc = combine_index_descriptors(schemas);

    StreamDescriptor out{StreamId{}, index_desc};
    // Each schema declares how many of its leading fields are index (and Series value) fields. A schema
    // written with an empty index has none, so the output's count comes from those that do.
    std::vector<uint32_t> schema_required_fields;
    schema_required_fields.reserve(schemas.size());
    uint32_t required_fields = 0;
    for (const auto& schema : schemas) {
        schema_required_fields.emplace_back(required_fields_count(schema.stream_descriptor(), schema.norm_metadata_));
        required_fields = std::max(required_fields, schema_required_fields.back());
    }
    auto non_matching_name_indices =
            add_required_fields(out, schemas, schema_required_fields, required_fields, options);
    add_data_columns(out, schemas, schema_required_fields, options);

    auto norm = options.name_mismatch == RequiredNameMismatchPolicy::ReconcileToFake
                        ? reconcile_norm_metadata(schemas, non_matching_name_indices)
                        : append_norm_metadata(schemas);
    return OutputSchema{std::move(out), std::move(norm)};
}

} // namespace arcticdb
