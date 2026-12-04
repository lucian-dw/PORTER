// Single translation unit for the PORTER C++/LibTorch runtime.
// Keeping all runtime methods in one TU preserves inline visibility without
// adding hot-path dispatch boundaries while keeping sources cleanly modular.

#include "runtime/runtime_decl.h"

#include "runtime/checks.inc"
#include "runtime/factor.inc"
#include "runtime/local_solve.inc"
#include "runtime/reverse.inc"
#include "runtime/structure.inc"
#include "runtime/tangent.inc"

#include "symbolic_codec.h"
#include "runtime/c_api.inc"
