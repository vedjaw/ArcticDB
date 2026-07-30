/* Copyright 2026 Man Group Operations Limited
 *
 * Use of this software is governed by the Business Source License 1.1 included in the file licenses/BSL.txt.
 *
 * As of the Change Date specified in that file, in accordance with the Business Source License, use of this software
 * will be governed by the Apache License, version 2.0.
 */

#include <google/protobuf/util/message_differencer.h>

#include <gtest/gtest.h>
#include <arcticdb/processing/schema_combine.hpp>

using namespace arcticdb;
using namespace arcticdb::entity;
using namespace google::protobuf::util;
using NormalizationMetadata = arcticdb::proto::descriptors::NormalizationMetadata;

namespace {

// Build a timeseries-indexed DataFrame OutputSchema with the given index field and data columns.
OutputSchema timeseries_df(
        const std::string& index_name, const std::vector<std::pair<std::string, DataType>>& columns
) {
    StreamDescriptor desc{StreamId{}, IndexDescriptorImpl{IndexDescriptor::Type::TIMESTAMP, 1}};
    desc.add_scalar_field(DataType::NANOSECONDS_UTC64, index_name);
    for (const auto& [name, type] : columns) {
        desc.add_scalar_field(type, name);
    }
    NormalizationMetadata norm;
    auto* index = norm.mutable_df()->mutable_common()->mutable_index();
    index->set_is_physically_stored(true);
    index->set_name(index_name);
    return {std::move(desc), std::move(norm)};
}

// A two-level multiindexed DataFrame: a timestamp level followed by one of the given type. The norm metadata
// field count is one less than the number of levels, as _normalization.py records it.
OutputSchema multiindex_df(DataType level_type, const std::vector<std::pair<std::string, DataType>>& columns) {
    StreamDescriptor desc{StreamId{}, IndexDescriptorImpl{IndexDescriptor::Type::TIMESTAMP, 2}};
    desc.add_scalar_field(DataType::NANOSECONDS_UTC64, "dt");
    desc.add_scalar_field(level_type, "lvl");
    for (const auto& [name, type] : columns) {
        desc.add_scalar_field(type, name);
    }
    NormalizationMetadata norm;
    norm.mutable_df()->mutable_common()->mutable_multi_index()->set_field_count(1);
    return {std::move(desc), std::move(norm)};
}

// What a zero-row pandas write produces when the library has empty types enabled: an empty index descriptor
// and no index field at all.
OutputSchema empty_index_df(const std::vector<std::pair<std::string, DataType>>& columns) {
    StreamDescriptor desc{StreamId{}, IndexDescriptorImpl{IndexDescriptor::Type::EMPTY, 0}};
    for (const auto& [name, type] : columns) {
        desc.add_scalar_field(type, name);
    }
    NormalizationMetadata norm;
    norm.mutable_df()->mutable_common()->mutable_index()->set_is_physically_stored(false);
    return {std::move(desc), std::move(norm)};
}

// A RangeIndexed DataFrame. The row count index is not stored as a field.
OutputSchema rowcount_df(const std::vector<std::pair<std::string, DataType>>& columns) {
    StreamDescriptor desc{StreamId{}, IndexDescriptorImpl{IndexDescriptor::Type::ROWCOUNT, 0}};
    for (const auto& [name, type] : columns) {
        desc.add_scalar_field(type, name);
    }
    NormalizationMetadata norm;
    norm.mutable_df()->mutable_common()->mutable_index()->set_is_physically_stored(false);
    return {std::move(desc), std::move(norm)};
}

OutputSchema combine(std::vector<OutputSchema> schemas, const SchemaCombineOptions& options) {
    return combine_schema(schemas, options);
}

std::vector<std::pair<std::string, DataType>> columns_of(const OutputSchema& schema) {
    std::vector<std::pair<std::string, DataType>> out;
    for (const auto& field : schema.stream_descriptor().fields()) {
        out.emplace_back(std::string(field.name()), field.type().data_type());
    }
    return out;
}

} // namespace

TEST(CombineSchema, ConcatOuterUnionOfColumns) {
    auto base = timeseries_df("ts", {{"a", DataType::FLOAT64}, {"b", DataType::FLOAT64}});
    auto other = timeseries_df("ts", {{"b", DataType::FLOAT64}, {"c", DataType::FLOAT64}});
    auto combined = combine({base, other}, concat_options(JoinType::OUTER));
    // Union in base-first, then other-unique order.
    std::vector<std::pair<std::string, DataType>> expected{
            {"ts", DataType::NANOSECONDS_UTC64},
            {"a", DataType::FLOAT64},
            {"b", DataType::FLOAT64},
            {"c", DataType::FLOAT64}
    };
    ASSERT_EQ(columns_of(combined), expected);
}

TEST(CombineSchema, ConcatInnerIntersectionOfColumns) {
    auto base = timeseries_df("ts", {{"a", DataType::FLOAT64}, {"b", DataType::FLOAT64}});
    auto other = timeseries_df("ts", {{"b", DataType::FLOAT64}, {"c", DataType::FLOAT64}});
    auto combined = combine({base, other}, concat_options(JoinType::INNER));
    std::vector<std::pair<std::string, DataType>> expected{
            {"ts", DataType::NANOSECONDS_UTC64}, {"b", DataType::FLOAT64}
    };
    ASSERT_EQ(columns_of(combined), expected);
}

TEST(CombineSchema, ConcatOuterTypePromotion) {
    auto base = timeseries_df("ts", {{"a", DataType::INT32}});
    auto other = timeseries_df("ts", {{"a", DataType::INT64}});
    auto combined = combine({base, other}, concat_options(JoinType::OUTER));
    ASSERT_EQ(combined.stream_descriptor().field(1).type().data_type(), DataType::INT64);
}

TEST(CombineSchema, ConcatMismatchedIndexNameReconciledToFake) {
    auto base = timeseries_df("ts1", {{"a", DataType::FLOAT64}});
    auto other = timeseries_df("ts2", {{"a", DataType::FLOAT64}});
    auto combined = combine({base, other}, concat_options(JoinType::OUTER));
    // Scalar index name mismatch reconciles the index field to "index".
    ASSERT_EQ(combined.stream_descriptor().field(0).name(), "index");
}

TEST(CombineSchema, AppendStaticSameColumnsSucceeds) {
    auto base = timeseries_df("ts", {{"a", DataType::FLOAT64}, {"b", DataType::INT64}});
    auto other = timeseries_df("ts", {{"a", DataType::FLOAT64}, {"b", DataType::INT64}});
    auto combined = combine({base, other}, append_or_update_options(false));
    ASSERT_EQ(columns_of(combined), columns_of(base));
}

TEST(CombineSchema, AppendStaticMissingColumnRaises) {
    auto base = timeseries_df("ts", {{"a", DataType::FLOAT64}, {"b", DataType::INT64}});
    auto other = timeseries_df("ts", {{"a", DataType::FLOAT64}});
    ASSERT_THROW(combine({base, other}, append_or_update_options(false)), SchemaException);
}

TEST(CombineSchema, AppendStaticEmptyToConcretePromotion) {
    auto base = timeseries_df("ts", {{"a", DataType::EMPTYVAL}});
    auto other = timeseries_df("ts", {{"a", DataType::FLOAT64}});
    auto combined = combine({base, other}, append_or_update_options(false));
    ASSERT_EQ(combined.stream_descriptor().field(1).type().data_type(), DataType::FLOAT64);
}

TEST(CombineSchema, AppendStaticFixedToDynamicStringPromotion) {
    auto base = timeseries_df("ts", {{"a", DataType::UTF_FIXED64}});
    auto other = timeseries_df("ts", {{"a", DataType::UTF_DYNAMIC64}});
    auto combined = combine({base, other}, append_or_update_options(false));
    ASSERT_EQ(combined.stream_descriptor().field(1).type().data_type(), DataType::UTF_DYNAMIC64);
}

TEST(CombineSchema, AppendMismatchedIndexNameRaises) {
    auto base = timeseries_df("ts1", {{"a", DataType::FLOAT64}});
    auto other = timeseries_df("ts2", {{"a", DataType::FLOAT64}});
    ASSERT_THROW(combine({base, other}, append_or_update_options(false)), SchemaException);
}

TEST(CombineSchema, AppendDynamicKeepsUnionAndPromotes) {
    auto base = timeseries_df("ts", {{"a", DataType::INT32}});
    auto other = timeseries_df("ts", {{"a", DataType::INT64}, {"b", DataType::FLOAT64}});
    auto combined = combine({base, other}, append_or_update_options(true));
    std::vector<std::pair<std::string, DataType>> expected{
            {"ts", DataType::NANOSECONDS_UTC64}, {"a", DataType::INT64}, {"b", DataType::FLOAT64}
    };
    ASSERT_EQ(columns_of(combined), expected);
}

// Mixed-signedness 64-bit ints have no type representing both exactly. Concat falls back to float64 for data
// columns; append refuses; and required fields refuse under both because index levels and the Series value
// column must keep their values exact.
TEST(CombineSchema, ConcatPromotesMixedSignednessDataColumnToFloat64) {
    auto base = timeseries_df("ts", {{"a", DataType::UINT64}});
    auto other = timeseries_df("ts", {{"a", DataType::INT64}});
    for (auto join_type : {JoinType::OUTER, JoinType::INNER}) {
        auto combined = combine({base, other}, concat_options(join_type));
        ASSERT_EQ(combined.stream_descriptor().field(1).type().data_type(), DataType::FLOAT64);
    }
}

TEST(CombineSchema, AppendRejectsMixedSignednessDataColumn) {
    auto base = timeseries_df("ts", {{"a", DataType::UINT64}});
    auto other = timeseries_df("ts", {{"a", DataType::INT64}});
    ASSERT_THROW(combine({base, other}, append_or_update_options(true)), SchemaException);
}

TEST(CombineSchema, RequiredFieldsNeverTakeTheFloat64Fallback) {
    auto base = multiindex_df(DataType::UINT64, {{"a", DataType::FLOAT64}});
    auto other = multiindex_df(DataType::INT64, {{"a", DataType::FLOAT64}});
    ASSERT_THROW(combine({base, other}, concat_options(JoinType::OUTER)), SchemaException);
    ASSERT_THROW(combine({base, other}, append_or_update_options(true)), SchemaException);
    // A level pair that does have an exact common type still promotes.
    auto promotable = multiindex_df(DataType::INT32, {{"a", DataType::FLOAT64}});
    auto combined = combine({promotable, other}, concat_options(JoinType::OUTER));
    ASSERT_EQ(combined.stream_descriptor().field(1).type().data_type(), DataType::INT64);
}

// An empty index is compatible with everything, for concat as much as for append.
TEST(CombineSchema, EmptyIndexDefersToConcreteIndex) {
    auto empty = empty_index_df({{"a", DataType::EMPTYVAL}});
    auto timeseries = timeseries_df("ts", {{"a", DataType::FLOAT64}});
    for (const auto& options :
         {concat_options(JoinType::OUTER), concat_options(JoinType::INNER), append_or_update_options(true)}) {
        for (auto schemas :
             {std::vector<OutputSchema>{empty, timeseries}, std::vector<OutputSchema>{timeseries, empty}}) {
            auto combined = combine(schemas, options);
            ASSERT_EQ(combined.stream_descriptor().index().type(), IndexDescriptor::Type::TIMESTAMP);
            std::vector<std::pair<std::string, DataType>> expected{
                    {"ts", DataType::NANOSECONDS_UTC64}, {"a", DataType::FLOAT64}
            };
            ASSERT_EQ(columns_of(combined), expected);
        }
    }
}

TEST(CombineSchema, IncompatibleIndexTypesRaise) {
    auto timeseries = timeseries_df("ts", {{"a", DataType::FLOAT64}});
    auto rowcount = rowcount_df({{"a", DataType::FLOAT64}});
    ASSERT_THROW(combine({timeseries, rowcount}, concat_options(JoinType::OUTER)), SchemaException);
    ASSERT_THROW(combine({rowcount, timeseries}, append_or_update_options(true)), SchemaException);
}

// An inner join drops any column missing from any schema, so two schemas disagreeing irreconcilably about a
// column does not matter if a third schema lacks it. The clash must only be reported for surviving columns.
TEST(CombineSchema, InnerJoinIgnoresIncompatibleTypesOnDroppedColumns) {
    auto schema_0 = timeseries_df("ts", {{"common", DataType::FLOAT64}, {"a", DataType::UTF_DYNAMIC64}});
    auto schema_1 = timeseries_df("ts", {{"common", DataType::FLOAT64}, {"a", DataType::INT64}});
    auto schema_2 = timeseries_df("ts", {{"common", DataType::FLOAT64}});

    auto combined = combine({schema_0, schema_1, schema_2}, concat_options(JoinType::INNER));
    std::vector<std::pair<std::string, DataType>> expected{
            {"ts", DataType::NANOSECONDS_UTC64}, {"common", DataType::FLOAT64}
    };
    ASSERT_EQ(columns_of(combined), expected);

    // An outer join keeps "a", so there the clash does matter.
    ASSERT_THROW(combine({schema_0, schema_1, schema_2}, concat_options(JoinType::OUTER)), SchemaException);
}

TEST(CombineSchema, ThreeSchemasKeepFirstSeenColumnOrder) {
    auto schema_0 = timeseries_df("ts", {{"a", DataType::FLOAT64}});
    auto schema_1 = timeseries_df("ts", {{"c", DataType::FLOAT64}, {"b", DataType::FLOAT64}});
    auto schema_2 = timeseries_df("ts", {{"b", DataType::FLOAT64}, {"d", DataType::FLOAT64}});
    auto combined = combine({schema_0, schema_1, schema_2}, concat_options(JoinType::OUTER));
    std::vector<std::pair<std::string, DataType>> expected{
            {"ts", DataType::NANOSECONDS_UTC64},
            {"a", DataType::FLOAT64},
            {"c", DataType::FLOAT64},
            {"b", DataType::FLOAT64},
            {"d", DataType::FLOAT64}
    };
    ASSERT_EQ(columns_of(combined), expected);
}
