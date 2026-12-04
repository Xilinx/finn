/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Support package of the dot-product cores: DSP slice
 *		characterization and bitwidth inference.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 ***************************************************************************/

package dotp_pkg;

	//-----------------------------------------------------------------------
	// DSP Slice Characterization
	typedef enum { DSP48E1 = 1, DSP48E2 = 2, DSP58 = 3 }  dsp_version_e;

	// Width of the wide multiplier operand path (A, D and the pre-adder)
	function int unsigned a_width(input int unsigned  ver);
		return  25 + 2*(ver > 1);
	endfunction : a_width

	// Width of the narrow multiplier operand path (B)
	function int unsigned b_width(input int unsigned  ver);
		return  18 + 6*(ver > 2);
	endfunction : b_width

	// Width of the accumulation path (C, P)
	function int unsigned p_width(input int unsigned  ver);
		return  ver == DSP58? 58 : 48;
	endfunction : p_width

	// Device family of the fabric beside a DSP slice version, the FAMILY of the
	// compressor trees (finn-rtllib/arith/schedule_core.vhdl): 7-series
	// (CARRY4) with DSP48E1, UltraScale(+) (CARRY8) with DSP48E2, Versal
	// (LOOKAHEAD8) with DSP58.
	function int unsigned fabric_family(input int unsigned  ver);
		return  ver == DSP58? 1 : ver == DSP48E2? 2 : 0;
	endfunction : fabric_family

	// Number of results the lane-sliced core packs into the wide operand of
	// one DSP slice for a packed operand of x_width bits, see dotp.sv.
	function int unsigned lane_count(
		input int unsigned  ver,
		input int unsigned  x_width, input bit  x_signed, input bit  x_narrow,
		input int unsigned  y_width, input bit  y_signed
	);
		automatic int unsigned  aw = a_width(ver);
		automatic int unsigned  guard = x_signed? !x_narrow : 1;
		automatic int unsigned  lw = x_width + y_width - (x_signed || y_signed);
		return  aw < x_width + guard? 1 : 1 + (aw - guard - x_width) / lw;
	endfunction : lane_count

	// Latency of the lane-sliced core dotp from `last` to `vld`: four DSP
	// stages (B1/INMODE, AD/B2, M, P), the SIMD reduction and the lane
	// resolution.
	function int unsigned dotp_depth(input int unsigned  simd);
		return  4 + $clog2(simd) + (simd == 1) + 1;
	endfunction : dotp_depth

	// Latency of the INT8 core dotp_8sx9_dsp58 from `last` to `vld`: the
	// input stages of the chain segments, M, and P.
	function int unsigned dotp_8sx9_depth(input int unsigned  simd, input int unsigned  segmentlen);
		automatic int unsigned  chainlen = (simd+2)/3;
		automatic int unsigned  seglen = segmentlen == 0? chainlen : segmentlen;
		return  2 + (chainlen + seglen-1)/seglen;
	endfunction : dotp_8sx9_depth

	//-----------------------------------------------------------------------
	// Bitwidth Inference

	// Returns the minimum bitwidth for the faithful two's complement
	// representation of all numbers in the specified range.
	function int unsigned bitwidth(input longint  lo, input longint  hi);
		automatic int unsigned  w = 0;
		if(hi > 0)  w = $clog2(hi+1);
		if(lo < 0) begin
			automatic int unsigned  wn = 1 + $clog2(-lo);
			w = (w >= wn)? w+1 : wn;
		end
		return  w;
	endfunction : bitwidth

	// Returns the minimum bitwidth for the faithful two's complement
	// representation of the sum of n arguments constrained by their
	// individual bitwidth or range (for tighter bounding).
	function int unsigned sumwidth(
		input int unsigned  n,
		input int unsigned  arg_width, input longint  arg_lo = 0, input longint  arg_hi = 0
	);
		automatic int unsigned  w = $clog2(n) + arg_width;  // safe default
		if((arg_lo != 0) || (arg_hi != 0)) begin
			localparam longint  MAX_VALUE = (longint'(1)<<63)-1;

			// Optimize for restricted argument range
			automatic int unsigned  w0 = $clog2(n) + bitwidth(arg_lo, arg_hi);
			if((arg_width != 0) && (w0 > w)) begin
				$error("Specified range [%0d:%0d] doesn't fit into %0d bits.", arg_lo, arg_hi, arg_width);
				$finish;
			end
			w = w0;

			// Try to optimize further for full maximum products
			if((n < MAX_VALUE / arg_hi) && (n < MAX_VALUE / -arg_lo))  w = bitwidth(longint'(n)*arg_lo, longint'(n)*arg_hi);
		end
		return  w;
	endfunction : sumwidth

endpackage : dotp_pkg
