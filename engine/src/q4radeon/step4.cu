// step4.cu - the kernels of a step of 4 tokens
#include "step.cuh"

namespace strata::q4r {
template void first_half<4, FORM>(StepView&);
template void layer<4, FORM>(StepView&, int, const float*);
template void last_part<4, FORM>(StepView&, float*);
template void draft_front<4, FORM>(DraftView&, bool);
}  // namespace strata::q4r
