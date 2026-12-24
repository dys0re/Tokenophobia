#pragma once
#include <string>
#include <string_view>

namespace tp::engine::detail {
// Byte-level BPE can split a Unicode character across tokens. Validate only
// after joining pieces, replacing isolated bytes before writing JSON.
inline std::string clean_utf8(std::string_view bytes) {
    std::string text;
    text.reserve(bytes.size());
    for (std::size_t i=0;i<bytes.size();) {
        const auto lead=static_cast<unsigned char>(bytes[i]);
        const unsigned width=lead<0x80?1:lead>=0xc2 && lead<=0xdf?2:
            lead>=0xe0 && lead<=0xef?3:lead>=0xf0 && lead<=0xf4?4:0;
        unsigned n=1;
        for (;n<width && i+n<bytes.size();++n) {
            const auto next=static_cast<unsigned char>(bytes[i+n]);
            if ((next&0xc0)!=0x80 || (n==1 && ((lead==0xe0 && next<0xa0) ||
                (lead==0xed && next>=0xa0) || (lead==0xf0 && next<0x90) || (lead==0xf4 && next>=0x90)))) break;
        }
        if (width && n==width) text.append(bytes.substr(i,n));
        else text+="\xef\xbf\xbd";
        i+=n;
    }
    return text;
}
}
