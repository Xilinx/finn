/******************************************************************************
* Copyright (c) 2021, Xilinx
* All rights reserved.
*
* Redistribution and use in source and binary forms, with or without
* modification, are permitted provided that the following conditions are met:
*
* * Redistributions of source code must retain the above copyright notice, this
*   list of conditions and the following disclaimer.
*
* * Redistributions in binary form must reproduce the above copyright notice,
*   this list of conditions and the following disclaimer in the documentation
*   and/or other materials provided with the distribution.
*
* * Neither the name of FINN nor the names of its
*   contributors may be used to endorse or promote products derived from
*   this software without specific prior written permission.
*
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
* AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
* IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
* DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
* FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
* DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
* SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
* CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
* OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
* OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*******************************************************************************/
#ifndef LOOKUP_HPP
#define LOOKUP_HPP

#include <ap_int.h>
#include <hls_stream.h>

#include "tensor.hpp"
#include "utils.hpp"


template <
    unsigned NumEmbeddings,
    unsigned EmbeddingDim,
    typename InputType,
    typename EmbeddingType>
void StreamingLookup(
    hls::stream<tensor<InputType, 1>> &in,
    hls::stream<tensor<EmbeddingType, EmbeddingDim>> &out,
    tensor<EmbeddingType, EmbeddingDim> const embeddings[NumEmbeddings]
) {
#pragma HLS pipeline II=1 style=flp
    if(!in.empty()) {
        auto const  inElem = in.read();
        out.write(embeddings[InputType(inElem[0])]);
    }
}

/**
 * Lookup implementation over a table stored in AXI-accessible memory.
 */
namespace finn {

/**
 * Lookup from external memory as a kernel object: streams the EmbeddingSize
 * memory words of each input index from mem, counting the out-of-bounds
 * inputs (mapped to index 0). The counters are the state the reset clears
 * (rst); the top resets it by FINN_RESET (finn-hlslib utils.hpp) before
 * Vitis HLS 2025.2.
 */
template <
	unsigned  EmbeddingSize,                            // Number of memory words per embedding
	unsigned  EmbeddingAlign = clog2(EmbeddingSize),    // Alignment of entries = number of word index bits
	typename  T_SRC = void,
	typename  T_DST = void
>
class LookupExt {
public:
	// The state the reset clears, the initializers are the reset values
	struct {
		unsigned  oob_count_li = 0;
		unsigned  oob_count_int = 0;
	}  rst;

	void execute(
		hls::stream<T_SRC> &in0,
		hls::stream<T_DST> &out,
		T_DST const *const  mem,
		unsigned  const     size,
		unsigned           &oob_count,
		bool               &oob_irq
	) {
#pragma HLS pipeline II=EmbeddingSize+9 style=flp
#pragma HLS reset variable=rst

		if(oob_count != rst.oob_count_li) {
			rst.oob_count_int -= rst.oob_count_li;
			rst.oob_count_li   = oob_count;
		}
		if(!in0.empty()) {
			T_SRC const  x = in0.read();

			// Map out-of-bounds inputs to an offset of zero and increment counter
			bool  const  oob = x >= T_SRC(size);
			ap_uint<T_SRC::width+EmbeddingAlign> const  ofs =
				((oob? T_SRC(0) : x), ap_uint<EmbeddingAlign>(0));
			rst.oob_count_int += oob;

			// Stream lookup data (burst inferred)
			for(unsigned  i = 0; i < EmbeddingSize; i++) {
#pragma HLS pipeline II=1 style=flp
				out.write(mem[ofs+i]);
			}
		}
		oob_count =  rst.oob_count_int;
		oob_irq   = (rst.oob_count_int != 0);
	}

}; // LookupExt

} // namespace finn

/**
 * Lookup from external memory, free-function interface (compatibility
 * wrapper) of finn::LookupExt with one object per template instantiation.
 */
template <
	unsigned  EmbeddingSize,                            // Number of memory words per embedding
	unsigned  EmbeddingAlign = clog2(EmbeddingSize),    // Alignment of entries = number of word index bits
	typename  T_SRC,
	typename  T_DST
>
void StreamingLookup_ext(
	hls::stream<T_SRC> &in0,
	hls::stream<T_DST> &out,
	T_DST const *const  mem,
	unsigned  const     size,
	unsigned           &oob_count,
	bool               &oob_irq
) {
#pragma HLS inline
	static finn::LookupExt<EmbeddingSize, EmbeddingAlign, T_SRC, T_DST>  inst;
FINN_RESET(inst)
	inst.execute(in0, out, mem, size, oob_count, oob_irq);
}
#endif
