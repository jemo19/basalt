#include "models/inkling2/adapter.hpp"
#include "case_bpe.hpp"

namespace basalt::models::inkling2 {
void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::case_bpe::split<false>(text, size, ends);
}
}  // namespace basalt::models::inkling2
