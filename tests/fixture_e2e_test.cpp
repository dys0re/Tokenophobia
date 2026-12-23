#include "../oracle/fixture/fixture_reader.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

using tp::oracle::FixtureReader;
using Bytes=std::vector<std::uint8_t>;
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void put(Bytes& b, std::size_t offset, std::uint64_t value, unsigned count=8) {
    for (unsigned i=0;i<count;++i) b.at(offset+i)=static_cast<std::uint8_t>(value>>(8*i));
}
void reheader(Bytes& b) {
    put(b,120,0,4);
    put(b,120,tp::oracle::crc32(std::span<const std::uint8_t>(b).first(128)),4);
}
void reject(const Bytes& b, const char* label, std::size_t& count) {
    try { FixtureReader reader{std::span<const std::uint8_t>(b)}; }
    catch (const std::runtime_error&) { ++count; return; }
    throw std::runtime_error(std::string("corruption accepted: ")+label);
}
void negatives(const Bytes& original) {
    FixtureReader valid{std::span<const std::uint8_t>(original)};
    const auto& h=valid.header();
    const auto& r=valid.tensor(0);
    auto table=static_cast<std::size_t>(h.table_offset);
    std::size_t count=0;
    auto b=original; b[0]^=1; reject(b,"magic",count);
    b=original; put(b,8,2,4); reheader(b); reject(b,"version",count);
    b=original; b[120]^=1; reject(b,"header CRC",count);
    b=original; b.at(r.payload_offset)^=1; reject(b,"payload CRC",count);
    reject(Bytes(original.begin(),original.begin()+127),"truncated header",count);
    b=original; b.pop_back(); reject(b,"truncated payload",count);
    b=original; put(b,table+48,r.payload_offset+1); reject(b,"alignment",count);
    b=original; put(b,table+48,std::numeric_limits<std::uint64_t>::max()-255);
    put(b,table+56,1024); reject(b,"record addition overflow",count);
    b=original; put(b,72,std::numeric_limits<std::uint64_t>::max()-255);
    put(b,80,1024); reheader(b); reject(b,"header addition overflow",count);
    b=original; put(b,table+14,2,2); put(b,table+16,std::numeric_limits<std::uint64_t>::max());
    put(b,table+24,2); reject(b,"element count overflow",count);
    b=original; put(b,table+14,1,2); put(b,table+12,2,2);
    put(b,table+16,std::numeric_limits<std::uint64_t>::max());
    for (unsigned j=1;j<4;++j) put(b,table+16+j*8,0);
    reject(b,"element bytes overflow",count);
    b=original; put(b,table,h.string_table_bytes); put(b,table+8,1,4); reject(b,"name bounds",count);
    b=original; put(b,table,std::numeric_limits<std::uint64_t>::max());
    put(b,table+8,1,4); reject(b,"name overflow",count);
    b=original; put(b,table+12,11,2); reject(b,"dtype",count);
    b=original; put(b,table+14,5,2); reject(b,"rank",count);
    b=original; put(b,table+56,r.payload_bytes+1); reject(b,"byte size",count);
    b=original; put(b,24,0); reheader(b); reject(b,"header table overlap",count);
    b=original; put(b,40,h.table_offset); reheader(b); reject(b,"metadata table overlap",count);
    b=original; b.at(h.string_table_offset+r.name_offset)=0xff; reject(b,"UTF8 name",count);
    b=original; b.at(h.metadata_offset)=0xff; reject(b,"UTF8 metadata",count);
    b=original; b.at(h.metadata_offset)='['; reject(b,"JSON object",count);
    b=original; b.at(h.metadata_offset)='!'; reject(b,"JSON grammar",count);
    if (valid.tensor_count()>1) {
        b=original; put(b,table+128,r.name_offset); put(b,table+128+8,r.name_len,4);
        reject(b,"duplicate names",count);
        b=original; put(b,table+128+48,r.payload_offset); reject(b,"overlapping payloads",count);
    }
    require(count>=22,"negative tests missing");
    std::cout << "Rejected " << count << "/" << count << " corruption cases\n";
}
}  // namespace
int main(int argc,char** argv) {
    try {
        require(argc==2,"usage: fixture_e2e_test FIXTURE_DIRECTORY");
        const std::array<std::uint8_t,9> crc_vector{'1','2','3','4','5','6','7','8','9'};
        require(tp::oracle::crc32(crc_vector)==0xcbf43926u,"CRC IEEE known answer");
        std::vector<std::filesystem::path> paths;
        for (const auto& entry:std::filesystem::directory_iterator(argv[1]))
            if (entry.is_regular_file() && entry.path().extension()==".tpfixture") paths.push_back(entry.path());
        std::sort(paths.begin(),paths.end());
        require(!paths.empty(),"no fixtures found");
        for (const auto& path:paths) {
            FixtureReader reader(path);
            require(reader.header().version==1 && reader.header().header_size==128,"header fields");
            require(reader.header().tensor_count==reader.tensor_count(),"tensor count");
            require(!reader.metadata().empty() && reader.metadata().front()=='{',"metadata JSON");
            require(reader.tensor_count()>0,"empty fixture");
            std::cout << path.filename().string() << ": " << reader.tensor_count() << " tensors\n";
            for (std::size_t i=0;i<reader.tensor_count();++i) {
                const auto& r=reader.tensor(i);
                require(r.payload_offset%256==0,"alignment");
                require(tp::oracle::crc32(reader.payload(i))==r.payload_crc32,"CRC");
                require(&reader.tensor(reader.name(i))==&r,"name lookup");
                require(reader.payload(reader.name(i)).size()==r.payload_bytes,"payload lookup");
                std::cout << "  " << reader.name(i) << " dtype=" << r.dtype << " shape=[";
                for (unsigned d=0;d<r.rank;++d) std::cout << (d ? "," : "") << r.dims[d];
                std::cout << "] bytes=" << r.payload_bytes << '\n';
            }
            std::ifstream stream(path,std::ios::binary);
            Bytes bytes(std::istreambuf_iterator<char>(stream),{});
            negatives(bytes);
        }
        std::cout << "PASS: " << paths.size() << " fixtures; Python/C++20 ABI compatible\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
