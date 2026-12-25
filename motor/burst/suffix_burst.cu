#include "motor/burst/suffix_burst.hpp"
#include <algorithm>
#include <math_constants.h>

namespace tp::motor {
std::uint32_t SuffixProposalSource::propose(std::span<const abi::TokenId> committed,
    const MotorGrammar& grammar, std::uint32_t max_len, abi::TokenId* out) const {
    const auto cap=std::min(max_len,kMaxBurstBucket);
    if(!out || !cap || grammar.is_complete() || grammar.is_error() || grammar.is_thought_escape()) return 0;
    // Locate the current action, then reconstruct only its numeric/slice tail.
    std::size_t start=committed.size();
    for(std::size_t i=0;i<committed.size();++i) if(committed[i]==248077) start=i+1;
    if(start==committed.size()) return 0;
    unsigned separators=0;
    std::string numbers;
    std::vector<abi::TokenId> slice_prefix;
    for(std::size_t i=start;i<committed.size();++i) {
        if(committed[i]==248079) { ++separators; slice_prefix.clear(); }
        else if(!separators) numbers+=lex_->text(committed[i]);
        else slice_prefix.push_back(committed[i]);
    }
    std::vector<abi::TokenId> suffix;
    if(!separators) {
        const auto spaces=std::count(numbers.begin(),numbers.end(),' ');
        if(spaces<1 || spaces>2) return 0;
        const auto dy_begin=numbers.find(' ')+1;
        const auto dy_end=numbers.find(' ',dy_begin);
        const auto dy=numbers.substr(dy_begin,dy_end==std::string::npos?dy_end:dy_end-dy_begin);
        if(dy.empty() || dy.back()<'0' || dy.back()>'9') return 0;
        if(spaces==1 || numbers.back()==' ') {
            const std::string tail=numbers.back()==' '?"0":" 0";
            // Longest-match tokenization, confined to ordinary lexicon tokens.
            for(std::size_t pos=0;pos<tail.size();) {
                std::size_t best=0; abi::TokenId token=abi::kInvalidToken;
                for(unsigned j=0;j<512;++j) {
                    const auto id=lex_->local_to_global[j]; const auto& s=lex_->text(id);
                    if(id>=248077 || s.empty() || s.size()<=best) continue;
                    if(tail.compare(pos,s.size(),s)==0) { best=s.size(); token=id; }
                }
                if(!best) return 0;
                suffix.push_back(token); pos+=best;
            }
        }
        suffix.push_back(248079); separators=1;
    }
    if(separators>6) return 0;
    for(unsigned s=separators-1;s<6;++s) {
        std::size_t offset=0;
        if(s==separators-1) {
            if(slice_prefix.size()>slices_[s].size() ||
               !std::equal(slice_prefix.begin(),slice_prefix.end(),slices_[s].begin())) {
                // A different but complete held key may still close this slice.
                offset=slices_[s].size();
            } else offset=slice_prefix.size();
        }
        suffix.insert(suffix.end(),slices_[s].begin()+offset,slices_[s].end());
        suffix.push_back(s==5?248078:248079);
    }
    MotorGrammar copy=grammar; unsigned n=0;
    for(auto token:suffix) {
        if(n==cap || copy.is_complete() || !copy.is_legal(token)) break;
        if(!copy.advance(token)) break;
        out[n++]=token;
    }
    return n;
}
namespace {
constexpr abi::TokenId kActionStart=248077, kActionEnd=248078, kSeparator=248079;
constexpr abi::TokenId kZero=15, kSpace=220;
constexpr std::array<abi::TokenId,6> kZeroPrefix{kZero,kSpace,kZero,kSpace,kZero,kSeparator};
}

ActionDraft propose_after_known_first(const MotorLexicon& lex, std::span<const abi::TokenId> committed,
    std::span<const abi::TokenId> previous, abi::TokenId known, const MotorGrammar& grammar,
    unsigned max_len, abi::TokenId* out) {
    const auto cap=std::min(max_len,kMaxBurstBucket);
    if (!out || cap<2 || committed.empty() || committed.front()!=kActionStart ||
        grammar.is_complete() || grammar.is_error() || grammar.is_thought_escape()) return {};

    out[0]=known;
    auto copy=grammar;
    unsigned length=1;
    auto append=[&](abi::TokenId token) {
        if (length==cap || copy.is_complete() || !copy.is_legal(token) || !copy.advance(token)) return false;
        out[length++]=token;
        return true;
    };
    auto append_tokens=[&](std::span<const abi::TokenId> tokens) {
        for (auto token:tokens) if (!append(token)) break;
    };
    auto append_empty_tail=[&](unsigned separators) {
        for (;separators<6;++separators) if (!append(kSeparator)) return;
        append(kActionEnd);
    };
    auto result=[&](DraftFamily family) { return length>1?ActionDraft{family,length}:ActionDraft{}; };

    // Separator positions and slices include the known token.
    std::array<std::size_t,6> separator_positions{};
    unsigned separators=0;
    for (std::size_t i=1;i<=committed.size();++i) {
        const auto token=i==committed.size()?known:committed[i];
        if (token==kSeparator && separators<separator_positions.size()) separator_positions[separators++]=i;
    }

    const bool initial_zero=committed.size()==1 && known==kZero;
    const bool previous_extends_zero=initial_zero && previous.size()>1+kZeroPrefix.size() &&
        std::equal(kZeroPrefix.begin(),kZeroPrefix.end(),previous.begin()+1);
    if ((!initial_zero || previous_extends_zero) && previous.size()>committed.size()+1 &&
        previous[committed.size()]==known && std::equal(committed.begin(),committed.end(),previous.begin())) {
        append_tokens(previous.subspan(committed.size()+1));
        if (length>1) {
            // A matching prior click may extend the empty tail at the final slice.
            if (separators>=3 && previous.back()==kActionEnd) {
                auto last=previous.size()-1;
                while (last>0 && previous[last-1]!=kSeparator) --last;
                std::string click;
                for (;last+1<previous.size();++last) click+=lex.text(previous[last]);
                if (click==" LB") return result(DraftFamily::ClickTail);
            }
            return result(DraftFamily::PreviousAction);
        }
    }

    if (initial_zero) {
        append_tokens(std::span(kZeroPrefix).subspan(1));
        return result(DraftFamily::ZeroPrefix);
    }

    if (separators==3) {
        const auto second_begin=separator_positions[1]+1, second_end=separator_positions[2];
        const auto prefix_begin=second_end+1;
        const auto prefix_length=committed.size()+1-prefix_begin;
        const auto repeat=committed.subspan(second_begin,second_end-second_begin);
        if (!repeat.empty() && prefix_length<=repeat.size() &&
            (!prefix_length || (known==repeat[prefix_length-1] &&
                std::equal(committed.begin()+prefix_begin,committed.end(),repeat.begin())))) {
            append_tokens(repeat.subspan(prefix_length));
            if (length==1+repeat.size()-prefix_length) append_empty_tail(separators);
            if (length>1) return result(DraftFamily::RepeatSlice);
        }
    }

    if (separators==0 && (known==kSpace || known==kZero)) {
        unsigned spaces=0;
        for (auto token:committed.subspan(1)) {
            const auto& piece=lex.text(token);
            spaces+=std::count(piece.begin(),piece.end(),' ');
        }
        const auto& preceding=lex.text(committed.back());
        const bool begins_wheel=(known==kSpace && spaces==1) ||
            (known==kZero && spaces==2 && !preceding.empty() && preceding.back()==' ');
        if (begins_wheel) {
            if (known==kSpace && !append(kZero)) return {};
            append_empty_tail(0);
            return result(DraftFamily::NumericTail);
        }
    }

    if (separators>=3) {
        append_empty_tail(separators);
        return result(DraftFamily::EmptyTail);
    }
    return {};
}

bool is_burst_profitable(DraftFamily family, unsigned length, bool ends_with_action_end, bool async_tail_eligible) {
    // Without a calibrated one-token continuation prior, a reject after the
    // known token costs a speculative sweep plus a single-token replay.
    if (family==DraftFamily::None || length<3) return false;
    if (async_tail_eligible && ends_with_action_end && length<=3) return false;
    // Short empty tails often reject on the last slice's click token. A
    // matching prior action is already classified as PreviousAction or ClickTail.
    return family!=DraftFamily::EmptyTail || length>=5;
}

namespace {
__global__ void verify_prefix(const float* logits,const unsigned* ids,const unsigned* masks,
    const unsigned* candidates,unsigned length,unsigned bucket,BurstVerifyResult* out) {
    if(threadIdx.x || blockIdx.x) return;
    BurstVerifyResult r{0,abi::kInvalidToken,-CUDART_INF_F,length,bucket};
    for(unsigned i=0;i<length;++i) {
        unsigned best=abi::kInvalidToken; float score=-CUDART_INF_F;
        for(unsigned j=0;j<512;++j) {
            if(!((masks[i*16+j/32]>>(j%32))&1)) continue;
            const float v=logits[i*512+j];
            if(!isnan(v) && (v>score || (v==score && j<best))) { best=j; score=v; }
        }
        const unsigned pred=best==abi::kInvalidToken?abi::kInvalidToken:ids[best];
        // An empty legal set cannot accept even an invalid candidate sentinel.
        if(best==abi::kInvalidToken || pred!=candidates[i]) {
            r.next_token=pred; r.next_logit=score; break;
        }
        ++r.accepted_len;
    }
    *out=r;
}
}
BurstVerifier::~BurstVerifier() {
    if(hidden_) cudaFree(hidden_);
    if(logits_) cudaFree(logits_);
    if(heads_) cudaFree(heads_);
    if(candidates_) cudaFree(candidates_);
    if(masks_) cudaFree(masks_);
    if(ids_) cudaFree(ids_);
    if(result_) cudaFree(result_);
}
#define TP_BURST_CUDA(call) do { auto s=host::Status::cuda((call),#call); if(!s) return s; } while(false)
host::Status BurstVerifier::initialize(const MotorLexicon& lex,unsigned max_bucket) {
    if(hidden_ || !lex.ready() || max_bucket<1 || max_bucket>kMaxBurstBucket)
        return {host::StatusCode::kInvalidArgument,"invalid burst initialization"};
    TP_BURST_CUDA(cudaMalloc(&hidden_,std::size_t(max_bucket)*4096*2));
    TP_BURST_CUDA(cudaMalloc(&logits_,std::size_t(max_bucket)*512*4));
    TP_BURST_CUDA(cudaMalloc(&heads_,max_bucket*sizeof(HeadResult)));
    TP_BURST_CUDA(cudaMalloc(&candidates_,max_bucket*4));
    TP_BURST_CUDA(cudaMalloc(&masks_,max_bucket*16*4));
    TP_BURST_CUDA(cudaMalloc(&ids_,512*4));
    TP_BURST_CUDA(cudaMalloc(&result_,sizeof(BurstVerifyResult)));
    TP_BURST_CUDA(cudaMemcpy(ids_,lex.local_to_global.data(),512*4,cudaMemcpyHostToDevice));
    max_bucket_=max_bucket; return {};
}
host::Status BurstVerifier::verify(CompactLexiconReadout& readout,const __nv_bfloat16* last,
    const __nv_bfloat16* draft,const abi::TokenId* candidates,const unsigned* masks,
    unsigned length,unsigned bucket,BurstVerifyResult& out,cudaStream_t stream) {
    if(!max_bucket_ || !last || (!draft && length>1) || !candidates || !masks ||
       length<1 || length>bucket || bucket>max_bucket_ ||
       (bucket!=1 && bucket!=2 && bucket!=4 && bucket!=8))
        return {host::StatusCode::kInvalidArgument,"invalid burst verification arguments"};
    TP_BURST_CUDA(cudaMemcpyAsync(hidden_,last,4096*2,cudaMemcpyDeviceToDevice,stream));
    if(length>1) TP_BURST_CUDA(cudaMemcpyAsync(hidden_+4096,draft,std::size_t(length-1)*4096*2,cudaMemcpyDeviceToDevice,stream));
    return verify_rows(readout,hidden_,candidates,masks,length,bucket,out,stream);
}

host::Status BurstVerifier::verify_known_first(CompactLexiconReadout& readout,const __nv_bfloat16* draft,
    const abi::TokenId* candidates,const unsigned* masks,unsigned length,BurstVerifyResult& out,cudaStream_t stream) {
    if (!draft || !candidates || !masks || length<2 || length>kMaxBurstBucket)
        return {host::StatusCode::kInvalidArgument,"invalid known-first burst verification arguments"};
    const unsigned tail=length-1, bucket=tail<=1?1:tail<=2?2:tail<=4?4:8;
    if (bucket>max_bucket_)
        return {host::StatusCode::kInvalidArgument,"known-first tail exceeds verifier capacity"};
    auto status=verify_rows(readout,draft,candidates+1,masks+16,tail,bucket,out,stream);
    if (status) { ++out.accepted_len; ++out.valid_len; }
    return status;
}

host::Status BurstVerifier::verify_rows(CompactLexiconReadout& readout,const __nv_bfloat16* hidden,
    const abi::TokenId* candidates,const unsigned* masks,unsigned length,unsigned bucket,
    BurstVerifyResult& out,cudaStream_t stream) {
    TP_BURST_CUDA(cudaMemcpyAsync(candidates_,candidates,length*4,cudaMemcpyDefault,stream));
    TP_BURST_CUDA(cudaMemcpyAsync(masks_,masks,length*16*4,cudaMemcpyDefault,stream));
    auto status=readout.execute(hidden,int(length),nullptr,heads_,logits_,stream);
    if(!status) return status;
    verify_prefix<<<1,1,0,stream>>>(logits_,ids_,masks_,candidates_,length,bucket,result_);
    TP_BURST_CUDA(cudaGetLastError());
    TP_BURST_CUDA(cudaMemcpyAsync(&out,result_,sizeof(out),cudaMemcpyDeviceToHost,stream));
    TP_BURST_CUDA(cudaStreamSynchronize(stream)); return {};
}
#undef TP_BURST_CUDA
}
