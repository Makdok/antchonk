// step1.cu - the kernels of a step of 1 token
#define Q4R_DRAFT_REST
#include "step.cuh"

namespace strata::q4r {
template void first_half<1, FORM>(StepView&);
template void layer<1, FORM>(StepView&, int, const float*);
template void last_part<1, FORM>(StepView&, float*);
template void draft_front<1, FORM>(DraftView&, bool);
template void draft_rest<FORM>(DraftView&);
}  // namespace strata::q4r
