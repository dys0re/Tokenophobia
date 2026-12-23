#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tp::oracle {
struct FixtureHeader {
    std::array<char, 8> magic;
    std::uint32_t version, flags, header_size, tensor_count;
    std::uint64_t table_offset, table_bytes, metadata_offset, metadata_bytes;
    std::uint64_t string_table_offset, string_table_bytes, payload_offset, payload_bytes;
    std::array<std::uint8_t, 16> model_fingerprint, input_fingerprint;
    std::uint32_t header_crc32, reserved;
};
struct FixtureTensorRecord {
    std::uint64_t name_offset;
    std::uint32_t name_len;
    std::uint16_t dtype, rank;
    std::array<std::uint64_t, 4> dims;
    std::uint64_t payload_offset, payload_bytes;
    std::uint32_t payload_crc32, flags;
    std::array<std::uint8_t, 56> reserved;
};
static_assert(sizeof(FixtureHeader) == 128);
static_assert(sizeof(FixtureTensorRecord) == 128);
static_assert(offsetof(FixtureHeader, header_crc32) == 120);
static_assert(offsetof(FixtureTensorRecord, payload_offset) == 48);
static_assert(offsetof(FixtureTensorRecord, payload_crc32) == 64);
std::uint32_t crc32(std::span<const std::uint8_t> bytes);

// Throws std::runtime_error on malformed input. Owns bytes, so all returned spans
// remain valid until the reader is destroyed or assigned to.
class FixtureReader {
public:
    explicit FixtureReader(const std::filesystem::path& path);
    explicit FixtureReader(std::span<const std::uint8_t> bytes);
    const FixtureHeader& header() const { return header_; }
    const std::string& metadata() const { return metadata_; }
    std::size_t tensor_count() const { return records_.size(); }
    const FixtureTensorRecord& tensor(std::size_t i) const { return records_.at(i); }
    const FixtureTensorRecord& tensor(std::string_view name) const;
    const std::string& name(std::size_t i) const { return names_.at(i); }
    std::span<const std::uint8_t> payload(std::size_t i) const;
    std::span<const std::uint8_t> payload(std::string_view name) const;
private:
    void validate();
    std::vector<std::uint8_t> bytes_;
    FixtureHeader header_{};
    std::vector<FixtureTensorRecord> records_;
    std::vector<std::string> names_;
    std::string metadata_;
};
}  // namespace tp::oracle
