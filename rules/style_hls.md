---
paths:
  - "**/*.{cpp,hpp,h}"
---
# HLS Architecture

General rules are in `style_common.md`, C++ formatting and naming in
`style_cpp.md`. Reference: Vitis HLS User Guide (UG1399).

## General Principles

- Synthesizability comes first: no dynamic memory allocation, no recursion, no
  loops without a static bound.
- New kernels are **free-running** (`ap_ctrl_none`) with `hls::stream<>`
  interfaces and `#pragma HLS pipeline II=1 style=flp`. Data flows through
  streams; there is no software-controlled start/stop. Unlike a free-running RTL
  pipeline (see `style_sv.md`), a kernel still honours stream backpressure.
- One invocation of such a kernel handles at most one item per stream; progress
  through a frame is kept in `static` state. (Legacy `_Batch` kernels instead
  loop over whole frames per call.)

## State and Constants

- `static` kernel state carries `#pragma HLS reset variable=…`, so that it
  starts from a defined value after reset.
- Constants that differ per kernel instance but are passed as function
  arguments (e.g. a padding value) get `#pragma HLS function_instantiate
  variable=…`, so that each instance is specialized for its constant.

```cpp
template<unsigned  H, unsigned  W, unsigned  CF, typename  T>
void pad(hls::stream<T> &src, hls::stream<T> &dst, T const &pad_val) {
#pragma HLS function_instantiate variable=pad_val
#pragma HLS pipeline II=1 style=flp
	static ap_uint<clog2(H)>  ho = 0;
#pragma HLS reset variable=ho
	...
}
```

## Kernel Classes and Reset

A stateful kernel that may be instantiated more than once in a top is a class
(`finn::Dotp`, `finn::InputGen`): its state are members, `execute()` is the
free-running kernel, and each instance is an object at namespace scope, so
that its initialization needs no guard (as a static local would). Static locals
of a free function would be shared by all calls with the same template
arguments.

- The control state that must start defined after reset is grouped in one
  public struct member `rst`; its initializers are the reset values. Storage
  and data stay outside: buffers, accumulators masked by a flag in `rst`, read
  pipelines, values loaded before use (as in `style_sv.md`, memories and read
  pipelines get no reset).
- The class resets `rst` itself: `#pragma HLS reset variable=rst` in its member
  function(s) (a multi-process class, such as `SoftMax`, resets the part of each
  process: `rst.max`). Vitis HLS honours this from 2025.2.
- Earlier releases ignore a reset pragma on a member (warning HLS 207-5555 on
  2024.x), so `rst` would only get its power-on values. The instantiating top
  writes `FINN_RESET(obj)` (`utils.hpp`) in front of every call: it expands to
  `#pragma HLS reset variable=obj.rst` before 2025.2 and to nothing from 2025.2
  on. FINN emits it for every object (`HLSBackend.kernel_object()`).
- Every converted kernel gets a mid-stream reset test: part of a frame, reset,
  then a full frame checked against the reference. A missing reset passes every
  test that does not reset mid-stream.

```cpp
template<unsigned  PE, unsigned  SIMD, unsigned  WMEM, typename  TA>
class Dotp {
	TA  Acc[PE];	// no reset: masked by rst.Clr
public:
	struct {
		bool  Clr = true;
		ap_uint<clog2(WMEM) + (WMEM == 1)>  Tile = 0;
	}  rst;
	void execute(...) {
#pragma HLS pipeline II=1 style=flp
#pragma HLS reset variable=rst
		...
	}
};

static finn::Dotp<PE, SIMD, WMEM, TA>  dot;	// at namespace scope

void top(...) {
	...
FINN_RESET(dot)	// effective before Vitis HLS 2025.2
	dot.execute(wgt, src, dst);
}
```

## Pragmas

Pragma keywords are lowercase (see `style_cpp.md`).

- `pipeline II=1 style=flp` on every free-running kernel; `style=frp` where a
  free-running pipeline suffices.
- `dataflow` for task-level pipelining of composed kernels.
- `array_partition` where parallel access to an array is needed.
- `inline` deliberately: inlining enables optimization across the call but can
  increase area.

## Design Patterns

- **Parallelism**: `tensor<T, PE, SIMD>`, inner SIMD lane parallelism, outer PE
  parallelism. Do not use `hls::vector<>` in new code.
- **Framing**: `flit_t<T>` (`utils.hpp`) with `last` and `data` fields marks
  end-of-accumulation boundaries between kernels.
- **Tree reduction**: a fully unrolled binary tree over a heap-indexed array
  (root at 0, children of `i` at `2*i+1` and `2*i+2`), the HLS counterpart of
  the pipelined reduction tree in `style_sv.md`.
