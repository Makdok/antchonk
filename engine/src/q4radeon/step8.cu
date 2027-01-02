// step8.cu - the kernels of a step of 8 tokens: a passage that is copied
#include "step.cuh"

namespace strata::q4r {
template void first_half<8, FORM>(StepView&);
template void layer<8, FORM>(StepView&, int, const float*);
template void last_part<8, FORM>(StepView&, float*);
template void draft_front<8, FORM>(DraftView&, bool);
}  // namespace strata::q4r
