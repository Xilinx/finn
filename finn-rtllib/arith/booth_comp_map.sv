/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Radix-4 modified Booth partial-product generation for compression.
 * @author	Simon Gerber <simon.gerber@amd.com>
 * @reference	Z. Miao, X. Pottier, J. Bertels, W. Legiest, and
 *		I. Verbauwhede, "Area-Efficient LUT-Based Multipliers for
 *		AMD Versal FPGAs," ARITH, 2026.
 ***************************************************************************/

/**
 *
 * @description
 *	Recodes one NA x NB multiply with radix-4 modified Booth and emits its
 *	partial-product bit heap for a downstream compressor. Every heap bit is a
 *	5-input LUT function f(b_{2i+1}, b_{2i}, b_{2i-1}, a_j, a_{j-1}), so the
 *	output `o` is a single ready-to-use bit rail that drives the compressor's
 *	`in` port directly.
 *
 *	Geometry: operands are padded to even width (WA, WB); the multiplier gives
 *	WB/2 rows; each row spans WA+2 columns plus a correction bit and a single
 *	1. Signed operands fold their Baugh-Wooley sign constants into the heap, so
 *	the heap already sums to the signed product and absolute_term() is 0.
 *
 *	`o` is column-major: column c is o[base(c) +: height(c)], base(c) being the
 *	prefix sum of heights. Shape is queryable via columns() and height(col).
 */

module booth_comp_map #(
	int unsigned  NA,	// bit width of multiplicand (non-recoded)
	int unsigned  NB,	// bit width of multiplier   (recoded)
	bit  SIGNED_A,		// signed multiplicand
	bit  SIGNED_B,		// signed multiplier

	// Even-extended internal widths and derived heap geometry. Booth treats
	// both operands as signed, so an unsigned one gets a 0 sign bit (+1) then
	// rounds up to even width (radix-4 needs even widths).
	localparam int unsigned  PA    = SIGNED_A? 0 : 1,
	localparam int unsigned  PB    = SIGNED_B? 0 : 1,
	localparam int unsigned  WA    = (NA + PA) + ((NA + PA) % 2),  // multiplicand
	localparam int unsigned  WB    = (NB + PB) + ((NB + PB) % 2),  // multiplier -> WB/2 rows
	localparam int unsigned  NROWS = WB / 2,
	localparam int unsigned  NCOL  = WA + WB,
	localparam int unsigned  NM    = NROWS * (WA + 3) + 1    // total heap bits
)(
	// Input Operands
	input	logic [NA-1:0]  ia,	// Multiplicand
	input	logic [NB-1:0]  ib,	// Multiplier (recoded)

	// Fully-materialized bit heap (column-major layout)
	output	logic [NM-1:0]  o
);

	// Shared booth geometry helpers (columns/height/wa/wb/abs_term);
	// columns()/height() below wrap them.
	import compressor_pkg::*;

	//-----------------------------------------------------------------------
	// Heap-geometry helpers
	//
	// Row i writes a "main" bit in columns 2*i .. 2*i+WA+1. So column c is fed
	// by rows i in [bimin(c), bimax(c)], each contributing one bit at ordinal
	// (i - bimin(c)). On top of that, every even column 2*i<WB gets a
	// correction bit and column WA gets one extra 1.
	function automatic int bimin(input int c);
		return (c > int'(WA))? (c - int'(WA)) / 2 : 0;
	endfunction : bimin

	function automatic int bimax(input int c);
		automatic int v = c / 2;
		return (v > int'(NROWS) - 1)? int'(NROWS) - 1 : v;
	endfunction : bimax

	function automatic int bmaincount(input int c);
		automatic int lo = bimin(c);
		automatic int hi = bimax(c);
		return (hi >= lo)? (hi - lo + 1) : 0;
	endfunction : bmaincount

	function automatic int bcorrA(input int c);
		// One correction bit (OPB[c+1]) at each even column c = 2*i, i < NROWS.
		return ((c % 2 == 0) && (c / 2 < int'(NROWS)))? 1 : 0;
	endfunction : bcorrA

	// columns()/height() wrap the shared compressor_pkg functions; the local
	// bimin/bimax/bmaincount/bcorrA/bbase above remain as LUT-index helpers placing
	// output bits in the generate loops, related by
	// height(col) == bmaincount(col) + bcorrA(col) + (col==WA).
	function automatic int unsigned columns();
		return booth_columns(NA, NB, SIGNED_A, SIGNED_B);
	endfunction : columns

	function automatic int unsigned height(input int unsigned col);
		return booth_height(col, NA, NB, SIGNED_A, SIGNED_B);
	endfunction : height

	function automatic int bbase(input int c);
		automatic int s = 0;
		for(int k = 0; k < c; k++)  s += int'(height(k));
		return s;
	endfunction : bbase

	function automatic bit signed [NCOL-1:0] absolute_term();
		// The heap sums to (product + 2**NCOL). Truncating to NCOL bits drops
		// that carry (it is 0 mod 2**NCOL), so no correction is needed here.
		// Accumulation folds the -2**NCOL bias into the heap via the schedule.
		return '0;
	endfunction : absolute_term

	//-----------------------------------------------------------------------
	// Operand extension to even internal widths.
	uwire [WA-1:0]  opa = SIGNED_A? {{(WA-NA){ia[NA-1]}}, ia} : {{(WA-NA){1'b0}}, ia};
	uwire [WB-1:0]  opb = SIGNED_B? {{(WB-NB){ib[NB-1]}}, ib} : {{(WB-NB){1'b0}}, ib};

	//-----------------------------------------------------------------------
	// Row 0 (forced even WA => LUT6_2 226688CC268C268C for every j pair;
	// LUT5 7169170F sign bit at column WA; constant 1 at column WA+1).
	localparam int  R0_C0   = bbase(0);
	localparam int  R0_C1   = bbase(1);
	localparam int  R0_SIGN = bbase(WA);
	localparam int  R0_FIN  = bbase(WA + 1);

	// j = 0 (I2 hard-wired to 0: a_{-1} = 0)
	LUT6_2 #(.INIT(64'h226688CC268C268C)) lut_row0_j0 (
		.O6(o[R0_C1]),
		.O5(o[R0_C0]),
		.I0(opb[0]),
		.I1(opb[1]),
		.I2(1'b0),
		.I3(opa[0]),
		.I4(opa[1]),
		.I5(1'b1)
	);

	// j = 2, 4, ..., WA-2
	for(genvar j = 2; j < int'(WA); j = j + 2) begin : gen_row0
		localparam int  C_LO = bbase(j);
		localparam int  C_HI = bbase(j + 1);
		LUT6_2 #(.INIT(64'h226688CC268C268C)) lut (
			.O6(o[C_HI]),
			.O5(o[C_LO]),
			.I0(opb[0]),
			.I1(opb[1]),
			.I2(opa[j - 1]),
			.I3(opa[j]),
			.I4(opa[j + 1]),
			.I5(1'b1)
		);
	end : gen_row0

	// Row 0 sign bit at column WA
	LUT5 #(.INIT(32'h7169170F)) lut_row0_sign (
		.O (o[R0_SIGN]),
		.I0(1'b0),
		.I1(opb[0]),
		.I2(opb[1]),
		.I3(opa[WA - 1]),
		.I4(opa[WA - 1])
	);

	// Row 0 constant 1 at column WA+1
	assign  o[R0_FIN] = 1'b1;

	//-----------------------------------------------------------------------
	// Rows i = 1 .. NROWS-1
	//   j = 0        : LUT6_2 8E96E8F096F096F0 (cols 2i, 2i+1)
	//   j = 2..WA-1  : LUT5 8EE896F0 (even) / 8E96E8F0 (odd)
	//   j = WA       : LUT5 7169170F (sign)
	//   j = WA+1     : constant 1
	for(genvar i = 1; i < int'(NROWS); i = i + 1) begin : gen_rows
		localparam int  IDX_O5  = bbase(2 * i)          + (i - bimin(2 * i));
		localparam int  IDX_O6  = bbase(2 * i + 1)      + (i - bimin(2 * i + 1));
		localparam int  IDX_SGN = bbase(2 * i + WA)     + (i - bimin(2 * i + WA));
		localparam int  IDX_FIN = bbase(2 * i + WA + 1) + (i - bimin(2 * i + WA + 1));

		// j = 0
		LUT6_2 #(.INIT(64'h8E96E8F096F096F0)) lut_j0 (
			.O6(o[IDX_O6]),
			.O5(o[IDX_O5]),
			.I0(opb[2 * i - 1]),
			.I1(opb[2 * i]),
			.I2(opb[2 * i + 1]),
			.I3(opa[0]),
			.I4(opa[1]),
			.I5(1'b1)
		);

		// j = 2 .. WA-1 (body). An even column j and its odd partner j+1 share
		// 4 of their 5 inputs, so both PP bits fit one physical LUT6_2. The
		// HLUTNM attribute groups them (grp{j/2}_row{i}) to force that packing;
		// being hierarchical, it stays per-instance across SIMD lanes.
		for(genvar j = 2; j < int'(WA); j = j + 1) begin : gen_body
			localparam int  IDX_B = bbase(2 * i + j) + (i - bimin(2 * i + j));
			if(j % 2 == 0) begin : g_even
				(* HLUTNM = $sformatf("grp%0d_row%0d", j / 2, i) *)
				LUT5 #(.INIT(32'h8EE896F0)) lut (
					.O (o[IDX_B]),
					.I0(opb[2 * i - 1]),
					.I1(opb[2 * i]),
					.I2(opb[2 * i + 1]),
					.I3(opa[j]),
					.I4(opa[j - 1])
				);
			end : g_even
			else begin : g_odd
				(* HLUTNM = $sformatf("grp%0d_row%0d", j / 2, i) *)
				LUT5 #(.INIT(32'h8E96E8F0)) lut (
					.O (o[IDX_B]),
					.I0(opb[2 * i - 1]),
					.I1(opb[2 * i]),
					.I2(opb[2 * i + 1]),
					.I3(opa[j - 1]),
					.I4(opa[j])
				);
			end : g_odd
		end : gen_body

		// j = WA (sign)
		LUT5 #(.INIT(32'h7169170F)) lut_sign (
			.O (o[IDX_SGN]),
			.I0(opb[2 * i - 1]),
			.I1(opb[2 * i]),
			.I2(opb[2 * i + 1]),
			.I3(opa[WA - 1]),
			.I4(opa[WA - 1])
		);

		// j = WA+1 (constant 1)
		assign  o[IDX_FIN] = 1'b1;
	end : gen_rows

	//-----------------------------------------------------------------------
	// Corrections: OPB[2i+1] at each even column 2*i, and a single 1 at WA.
	for(genvar i = 0; i < int'(NROWS); i = i + 1) begin : gen_corrA
		localparam int  IDX_CA = bbase(2 * i) + bmaincount(2 * i);
		assign  o[IDX_CA] = opb[2 * i + 1];
	end : gen_corrA

	localparam int  IDX_CB = bbase(WA) + bmaincount(WA) + bcorrA(WA);
	assign  o[IDX_CB] = 1'b1;

endmodule : booth_comp_map
