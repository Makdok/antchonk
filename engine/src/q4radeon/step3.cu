// step3.cu - the kernels of a step of 3 tokens
#include "step.cuh"

namespace strata::q4r {
template void first_half<3, FORM>(StepView&);
template void layer<3, FORM>(StepView&, int, const float*);
template void last_part<3, FORM>(StepView&, float*);
template void draft_front<3, FORM>(DraftView&, bool);
}  // namespace strata::q4r
