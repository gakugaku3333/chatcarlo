// Serial test entry points use the same argument layout and flight as CUDA.
#include <cstdint>
#define __global__
struct MixedTestIndex {unsigned x;};
static MixedTestIndex blockIdx={0},blockDim={1},threadIdx={0};
#include "g5_mixed_gpu.cu"
extern "C" void mixed_test_thread(unsigned i) {threadIdx.x=i;}
