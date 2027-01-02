// step2.cu - the kernels of a step of 2 tokens
#include "step.cuh"

namespace strata::q4r {
template void first_half<2, FORM>(StepView&);
template void layer<2, FORM>(StepView&, int, const float*);
template void last_part<2, FORM>(StepView&, float*);
template void draft_front<2, FORM>(DraftView&, bool);
}  // namespace strata::q4r
