/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Compressor tree netlist builder interpreting a compression schedule.
 * @author	Simon Gerber <simon.gerber@amd.com>
 * @reference	K. J. Hoßfeld, H. J. Damsgaard, J. Nurmi, M. Blott, and
 *		T. B. Preußer, "High-efficiency Compressor Trees for Latest
 *		AMD FPGAs," ACM TRETS, 2024. DOI: 10.1145/3645097
 *
 * @description
 *  Generic bit-matrix compressor: interprets a compression schedule from the
 *  elaboration-time producer (schedule_core.vhdl). The schedule is a flat
 *  int array; negative words are tags (encoded as -TAG-1), positive words
 *  are sig-pool indices.
 ***************************************************************************/

// The relative placement sets (HU_SET "p<slice>") are scoped by the
// hierarchical cell they sit in after synthesis, and FINN's IPs are flattened.
// Keeping each compressor a cell of its own keeps its sets apart from those
// of the other compressors of the same layer.
(* KEEP_HIERARCHY = "yes" *)
module compressor #(
	int unsigned  TARGET = 1,       // 0=SEVEN_SERIES, 1=VERSAL (compressor_pkg::target_e)
	int unsigned  INPUT_WIDTH = 1,
	int unsigned  IN2_WIDTH = 1,
	int unsigned  OUTPUT_WIDTH = 1,
	int unsigned  SCHEDULE_LEN = 1,
	int unsigned  SCHEDULE_CAP = SCHEDULE_LEN,   // words per chunk array (>= live LEN if SCHEDULE_NCH==1)
	int unsigned  SCHEDULE_NCH = 1,              // chunk arrays actually carrying the schedule
	int unsigned  SIG_POOL_SIZE = 1,
	// The schedule word stream, split over SCHEDULE_NCH chunks of SCHEDULE_CAP words
	// (see add_multi_comp.vhdl) and read back by sch().
	// Chunks past SCHEDULE_NCH are left at their one-word default and cost nothing.
	bit [32*SCHEDULE_CAP-1:0]  SCHEDULE0 = '0,
	bit [(SCHEDULE_NCH > 1? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE1 = '0,
	bit [(SCHEDULE_NCH > 2? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE2 = '0,
	bit [(SCHEDULE_NCH > 3? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE3 = '0,
	bit [(SCHEDULE_NCH > 4? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE4 = '0,
	bit [(SCHEDULE_NCH > 5? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE5 = '0,
	int unsigned  COMP_INPUT_WIDTH = 0,
	bit           ACCUMULATE = 0,
	bit           ENABLE = 0,
	int unsigned  RST_SIG = 0,
	int unsigned  EN_NEG_SIG = 0,
	int unsigned  PIPE_DEPTH = 0
)(
	input	wire logic                     clk,
	input	wire logic [INPUT_WIDTH-1:0]   in,
	input	wire logic [IN2_WIDTH-1:0]     in_2,
	input	wire logic                     rst,
	input	wire logic                     en_neg,
	input	wire logic                     en,
	output	logic [OUTPUT_WIDTH-1:0]  out
);
`default_nettype none

	// Tag constants, shared with the schedule producer (schedule_core.vhdl).
	import compressor_pkg::*;

	// Schedule word `i` of the flat stream, resolved across the chunk arrays.
	function automatic int sch(input int unsigned i);
		int unsigned  j = i % SCHEDULE_CAP;
		case(i / SCHEDULE_CAP)
		0:  return  SCHEDULE0[32*j +: 32];
		1:  return  SCHEDULE1[32*j +: 32];
		2:  return  SCHEDULE2[32*j +: 32];
		3:  return  SCHEDULE3[32*j +: 32];
		4:  return  SCHEDULE4[32*j +: 32];
		default:  return  SCHEDULE5[32*j +: 32];
		endcase
	endfunction

	// Signal pool.
	// sig[0] = const 0, sig[1..INPUT_WIDTH] = primary inputs,
	// sig[INPUT_WIDTH+1..] = complementary inputs (gates may overwrite these).
	logic [SIG_POOL_SIZE-1:0]  sig;

	assign	sig[0] = 1'b0;
	assign	sig[INPUT_WIDTH:1] = in;

	// Complementary inputs, indexed in parallel with the primary inputs.
	if(COMP_INPUT_WIDTH > 0) begin : gen_comp_inputs
		assign	sig[INPUT_WIDTH + COMP_INPUT_WIDTH : INPUT_WIDTH + 1] = in_2;
	end : gen_comp_inputs

	// Datapath enable, gating every TAG_REG/TAG_REG_LAYER flop. It must be honored
	// independently of ACCUMULATE: a pipelined non-accumulating core still carries
	// live data in those flops, and its consumer's valid tracking is en-gated too.
	logic  en_i;
	if(ENABLE) begin : gen_en
		assign	en_i = en;
	end : gen_en
	else begin : gen_no_en
		assign	en_i = 1'b1;
	end : gen_no_en

	if(ACCUMULATE) begin : gen_accum_ctrl
		assign	sig[RST_SIG]    = rst;
		assign	sig[EN_NEG_SIG] = en_neg;
	end : gen_accum_ctrl

	// Schedule interpreter.
	// Notation in the per-arm "Format:" comments: name = 1 word, name*k = k
	// words, (a,b)*k = the group repeated k times. Trailing placement words
	// (hu_set/bel_base, see place_field) are appended by the placer and omitted
	// from the layouts below.

	// Gate-absorption INIT pair: one LUT full-adds exactly two 2-input gates g1/g2
	// with carry-in to implement a row/column counter. swap picks which result rides
	// the carry-chain out (.hi, promoted one column up) vs the fabric out (.lo, stays
	// in-column): swap=0 (PredAdder, column counter) lo=sum,hi=carry; swap=1
	// (RippleSum, row counter) lo=carry,hi=sum. SinglePred uses no pair (its LUT2
	// INIT is the raw gate code).
	typedef struct {
		int  lo;
		int  hi;
	} pinit_t;

	function automatic pinit_t pred_init(input bit [3:0] g1, g2, input bit swap);
		pinit_t  r;
		int  lo = 0, hi = 0;
		bit  p1, p2, sm, cyv, lov, hiv;
		for(int i = 0; i < 32; i++) begin
			p1  = g1[i[1:0]];
			p2  = g2[i[3:2]];
			sm  = p1 ^ p2 ^ i[4];
			cyv = (p1 & p2) | (p1 & i[4]) | (p2 & i[4]);
			lov = swap? cyv : sm;
			hiv = swap? sm  : cyv;
			if(lov)  lo = lo | (1 << i);
			if(hiv)  hi = hi | (1 << i);
		end
		r.lo = lo;
		r.hi = hi;
		return  r;
	endfunction

	// Rebuild a cascade's per-column 64-bit LUT INITs into one LSB-first vector.
	// The schedule carries just the packed {swap, g2, g1} gate word per column;
	// pred_init() is pure, so regenerating the mask here is cheaper than storing
	// it - the INIT halves would cost two schedule words per column instead of one.
	// Width is a fixed upper bound; the caller slices it down to NUM_COLS*64.
	localparam int unsigned  MAX_PRED_COLS = 4;  // bump if a cascade exceeds 4 cols
	function automatic logic [MAX_PRED_COLS*64-1:0] pack_pred_inits(input int base, input int n);
		pack_pred_inits = '0;
		for(int c = 0; c < n; c++) begin
			automatic bit [8:0]  g = sch(base + c);
			automatic pinit_t    p = pred_init(g[3:0], g[7:4], g[8]);
			pack_pred_inits[c * 64 +: 64] = {p.hi, p.lo};
		end
	endfunction

	// Slice placement.
	// The placer appends each cascade's (hu_set, bel_base) pair(s) to the tail
	// of its entry: 2 words for a single/atom cascade, 4 for dual-rail (hu_a,
	// bel_a, hu_b, bel_b). hu = slice id, bel = BEL offset (A=0..H=7).
	// place_field reads word `which` of that trailing block.
	function automatic int place_field(input int e_idx, input int nfields,
	                                   input int which);
		place_field = sch(e_idx + sch(e_idx + 1) - nfields + which);
	endfunction

	// Walk the entries back-to-back: e is the tag word, stepped by each entry's
	// own LENGTH. The LENGTHs sum to SCHEDULE_LEN, so e always lands on a tag.
	for(genvar  e = 0; e < SCHEDULE_LEN; e += sch(e + 1)) begin : gen_entry
		localparam tag_e  TAG = tag_e'(-(sch(e) + 1));
		localparam int unsigned  i = e + 1;   // i+1 is the first payload word

		case(TAG)

			// Atom2 - [2] shape, 1 slot.
			// Format: [TAG, LENGTH, carry_in, in0, in1, sum_out, carry_out, SLICE, BEL0]
			TAG_ATOM2: begin : gen_atom2
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				if(TARGET == 1) begin : gen_versal
					localparam logic [63:0]  INIT = 64'heeee_8888_9999_6666;
					(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL0),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT)) lut (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(1'b0), .I3(1'b0), .I4(sig[sch(i + 1)]),
						.O51(sig[sch(i + 4)]), .O52(sig[sch(i + 5)]), .PROP()
					);
				end : gen_versal
				else begin : gen_7series
					uwire  di, s;
					LUT6_2 #(.INIT(64'h6666_6666_CCCC_CCCC)) lut (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(1'b0), .I3(1'b0), .I4(1'b0), .I5(1'b1),
						.O6(s), .O5(di)
					);
					MUXCY mux (.DI(di), .CI(sig[sch(i + 1)]), .S(s), .O(sig[sch(i + 5)]));
					XORCY xor_ (.LI(s), .CI(sig[sch(i + 1)]), .O(sig[sch(i + 4)]));
				end : gen_7series
			end

			// Atom14 - [4,1] shape, 2 slots.
			// Format: [TAG, LENGTH, carry_in, in0*4, in1, sum0_out, sum1_out, carry_out, SLICE, BEL0]
			TAG_ATOM14: begin : gen_atom14
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				if(TARGET == 1) begin : gen_versal
					localparam logic [63:0]  INIT_FIRST  = 64'hff96_9600_9669_6996;
					localparam logic [63:0]  INIT_SECOND = 64'hffe8_e800_e817_17e8;
					uwire  carry_mid;
					(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + 0),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT_FIRST)) lut0 (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 5)]),
						.I4(sig[sch(i + 1)]),
						.O51(sig[sch(i + 7)]), .O52(carry_mid), .PROP()
					);
					(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + 1),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT_SECOND)) lut1 (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 6)]),
						.I4(carry_mid),
						.O51(sig[sch(i + 8)]), .O52(sig[sch(i + 9)]), .PROP()
					);
				end : gen_versal
				else begin : gen_7series
					uwire  di0, s0, di1, s1, carry_mid;
					LUT6_2 #(.INIT(64'h6996_6996_FF00_FF00)) lut0 (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 5)]),
						.I4(1'b0), .I5(1'b1),
						.O6(s0), .O5(di0)
					);
					MUXCY mux0 (.DI(di0), .CI(sig[sch(i + 1)]), .S(s0), .O(carry_mid));
					XORCY xor0 (.LI(s0), .CI(sig[sch(i + 1)]), .O(sig[sch(i + 7)]));
					LUT6_2 #(.INIT(64'h17E8_17E8_FF00_FF00)) lut1 (
						.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
						.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 6)]),
						.I4(1'b0), .I5(1'b1),
						.O6(s1), .O5(di1)
					);
					MUXCY mux1 (.DI(di1), .CI(carry_mid), .S(s1), .O(sig[sch(i + 9)]));
					XORCY xor1 (.LI(s1), .CI(carry_mid), .O(sig[sch(i + 8)]));
				end : gen_7series
			end

			// Atom222 - [2,2,2] shape, 2 slots (Versal only).
			// first.O52 == sum1_out == second.I4 (one shared net sig[i+9]).
			// Format: [TAG, LENGTH, carry_in, in0*2, in1*2, in2*2,
			//          sum0_out, sum1_out, sum2_out, carry_out, SLICE, BEL0]
			TAG_ATOM222: begin : gen_atom222
				localparam logic [63:0]  INIT_FIRST  = 64'h9996_9666_f00f_0ff0;
				localparam logic [63:0]  INIT_SECOND = 64'he888_eee8_9666_9996;
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
				   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + 0),
				   DONT_TOUCH = "yes" *)
				LUT6CY #(.INIT(INIT_FIRST)) atom222_first (
					.I0(sig[sch(i + 4)]), .I1(sig[sch(i + 5)]),
					.I2(sig[sch(i + 2)]), .I3(sig[sch(i + 3)]),
					.I4(sig[sch(i + 1)]),
					.O51(sig[sch(i + 8)]), .O52(sig[sch(i + 9)]), .PROP()
				);
				(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
				   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + 1),
				   DONT_TOUCH = "yes" *)
				LUT6CY #(.INIT(INIT_SECOND)) atom222_second (
					.I0(sig[sch(i + 6)]), .I1(sig[sch(i + 7)]),
					.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 5)]),
					.I4(sig[sch(i + 9)]),
					.O51(sig[sch(i + 10)]), .O52(sig[sch(i + 11)]), .PROP()
				);
			end

			// Atom06 - [6] shape, 2 slots (7-Series only).
			// Format: [TAG, LENGTH, carry_in, in0..in5, sum0_out, sum1_out, carry_out, SLICE, BEL0]
			TAG_ATOM06: begin : gen_atom06
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				uwire  di0, s0, di1, s1, carry_mid;
				LUT6_2 #(.INIT(64'h6996_9669_9669_6996)) lut0 (
					.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
					.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 5)]),
					.I4(sig[sch(i + 6)]), .I5(sig[sch(i + 7)]),
					.O6(s0), .O5(di0)
				);
				MUXCY mux0 (.DI(di0), .CI(sig[sch(i + 1)]), .S(s0), .O(carry_mid));
				XORCY xor0 (.LI(s0), .CI(sig[sch(i + 1)]), .O(sig[sch(i + 8)]));
				LUT6_2 #(.INIT(64'h177E_7EE8_E8E8_E8E8)) lut1 (
					.I0(sig[sch(i + 2)]), .I1(sig[sch(i + 3)]),
					.I2(sig[sch(i + 4)]), .I3(sig[sch(i + 5)]),
					.I4(sig[sch(i + 6)]), .I5(1'b1),
					.O6(s1), .O5(di1)
				);
				MUXCY mux1 (.DI(di1), .CI(carry_mid), .S(s1), .O(sig[sch(i + 10)]));
				XORCY xor1 (.LI(s1), .CI(carry_mid), .O(sig[sch(i + 9)]));
			end

			// VersalPredAdder / RippleSumPredAdder - gate absorption via a LUT6CY
			// cascade. Both tags share one encoding.
			// Format: [TAG, LENGTH, num_cols, gates*num_cols, carry_in, comp_ofs,
			//          (in0, in1)*num_cols, sum*num_cols, carry_out]
			// The complementary rail is not stored: comp(s) = comp_ofs + s.
			TAG_VERSAL_GATE_ABS, TAG_RIPPLE_SUM_PRED_ADDER: begin : gen_pred_adder
				localparam int unsigned  NUM_COLS = sch(i + 1);
				localparam int  COMP_OFS      = sch(i + 3 + NUM_COLS);
				localparam int  BASE_IN       = i + 4 + NUM_COLS;
				localparam int  BASE_OUT      = BASE_IN + NUM_COLS * 2;
				localparam int  CARRY_OUT_IDX = BASE_OUT + NUM_COLS;

				localparam logic [NUM_COLS*64-1:0]  INITS = pack_pred_inits(i + 2, NUM_COLS);

				uwire [NUM_COLS-1:0]  in0, in1, in0_comp, in1_comp;
				logic [NUM_COLS-1:0]  sums;
				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_gather
					assign	in0[col]      = sig[sch(BASE_IN + col * 2)];
					assign	in1[col]      = sig[sch(BASE_IN + col * 2 + 1)];
					assign	in0_comp[col] = sig[COMP_OFS + sch(BASE_IN + col * 2)];
					assign	in1_comp[col] = sig[COMP_OFS + sch(BASE_IN + col * 2 + 1)];
				end : gen_gather

				// One LUT6CY per column folds two gates + carry; O52 -> next I4.
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				uwire [NUM_COLS:0]  carry;
				assign	carry[0] = sig[sch(i + 2 + NUM_COLS)];
				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_col
					(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + col),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INITS[col * 64 +: 64])) pred_lut (
						.I0(in0[col]), .I1(in0_comp[col]),
						.I2(in1[col]), .I3(in1_comp[col]), .I4(carry[col]),
						.O51(sums[col]), .O52(carry[col + 1]), .PROP()
					);
				end : gen_col
				assign	sig[sch(CARRY_OUT_IDX)] = carry[NUM_COLS];

				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_scatter
					assign	sig[sch(BASE_OUT + col)] = sums[col];
				end : gen_scatter
			end

			// MuxCYPredAdder / MuxCYRippleSum - 7-Series/UltraScale gate
			// absorption. Same encoding as the Versal pred-adder above, but on
			// LUT6_2 instead of LUT6CY. The INIT addressing lines up: O5=INIT[31:0]
			// (the sum), O6=INIT[63:32] with I5=1 (the carry), and the carry
			// ripples O6 -> next column's I4 over fabric (no CARRY4 here).
			// Format: [TAG, LENGTH, num_cols, gates*num_cols, carry_in, comp_ofs,
			//          (in0, in1)*num_cols, sum*num_cols, carry_out]
			// The complementary rail is not stored: comp(s) = comp_ofs + s.
			TAG_MUXCY_PRED_ADDER, TAG_MUXCY_RIPPLE_SUM: begin : gen_muxcy_pred_adder
				localparam int unsigned  NUM_COLS = sch(i + 1);
				localparam int  COMP_OFS      = sch(i + 3 + NUM_COLS);
				localparam int  BASE_IN       = i + 4 + NUM_COLS;
				localparam int  BASE_OUT      = BASE_IN + NUM_COLS * 2;
				localparam int  CARRY_OUT_IDX = BASE_OUT + NUM_COLS;

				localparam logic [NUM_COLS*64-1:0]  INITS = pack_pred_inits(i + 2, NUM_COLS);

				uwire [NUM_COLS-1:0]  in0, in1, in0_comp, in1_comp;
				logic [NUM_COLS-1:0]  sums;
				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_gather
					assign	in0[col]      = sig[sch(BASE_IN + col * 2)];
					assign	in1[col]      = sig[sch(BASE_IN + col * 2 + 1)];
					assign	in0_comp[col] = sig[COMP_OFS + sch(BASE_IN + col * 2)];
					assign	in1_comp[col] = sig[COMP_OFS + sch(BASE_IN + col * 2 + 1)];
				end : gen_gather

				uwire [NUM_COLS:0]  carry;
				assign	carry[0] = sig[sch(i + 2 + NUM_COLS)];
				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_col
					LUT6_2 #(.INIT(INITS[col * 64 +: 64])) pred_lut (
						.I0(in0[col]), .I1(in0_comp[col]),
						.I2(in1[col]), .I3(in1_comp[col]), .I4(carry[col]),
						.I5(1'b1),
						.O5(sums[col]), .O6(carry[col + 1])
					);
				end : gen_col
				assign	sig[sch(CARRY_OUT_IDX)] = carry[NUM_COLS];

				for(genvar  col = 0; col < NUM_COLS; col++) begin : gen_scatter
					assign	sig[sch(BASE_OUT + col)] = sums[col];
				end : gen_scatter
			end

			// TenSix - 10:6 counter (LUT6_2). Output shape [2,4]: 2 bits at col+0,
			// 4 at col+1, ordered [0][0],[0][1],[1][0..3] in the schedule.
			// Format: [TAG, LENGTH, in*10, out*6]
			TAG_TEN_SIX: begin : gen_ten_six
				ten_six ts (
					.in0(sig[sch(i + 1)]),
					.in1(sig[sch(i + 2)]),
					.in2(sig[sch(i + 3)]),
					.in3(sig[sch(i + 4)]),
					.in4(sig[sch(i + 5)]),
					.in5(sig[sch(i + 6)]),
					.in6(sig[sch(i + 7)]),
					.in7(sig[sch(i + 8)]),
					.in8(sig[sch(i + 9)]),
					.in9(sig[sch(i + 10)]),
					.o_00(sig[sch(i + 11)]),
					.o_01(sig[sch(i + 12)]),
					.o_10(sig[sch(i + 13)]),
					.o_11(sig[sch(i + 14)]),
					.o_12(sig[sch(i + 15)]),
					.o_13(sig[sch(i + 16)])
				);
			end

			// FiveTwo (5:2 counter) - 2x LUT6_2.
			// Format: [TAG, LENGTH, col0*5, col1*2, out0, out1_0, out1_1, out2]
			TAG_COMP25: begin : gen_comp25
				comp_five_two five_two (
					.col0({sig[sch(i + 5)], sig[sch(i + 4)], sig[sch(i + 3)],
					       sig[sch(i + 2)], sig[sch(i + 1)]}),
					.col1({sig[sch(i + 7)], sig[sch(i + 6)]}),
					.out0(sig[sch(i + 8)]),
					.out1_0(sig[sch(i + 9)]),
					.out1_1(sig[sch(i + 10)]),
					.out2(sig[sch(i + 11)])
				);
			end

			// SixThree (6:3 counter) - 3x LUT6, outputs are the popcount bits.
			// Format: [TAG, LENGTH, in*6, out0, out1, out2]
			TAG_COMP63: begin : gen_comp63
				comp_six_three six_three (
					.in({sig[sch(i + 6)], sig[sch(i + 5)], sig[sch(i + 4)],
					     sig[sch(i + 3)], sig[sch(i + 2)], sig[sch(i + 1)]}),
					.out0(sig[sch(i + 7)]),
					.out1(sig[sch(i + 8)]),
					.out2(sig[sch(i + 9)])
				);
			end

			// FA - full adder (LUT6_2): O5=carry, O6=sum.
			// Format: [TAG, LENGTH, in0, in1, in2, sum, carry]
			TAG_FA: begin : gen_fa
				comp_fa fa (
					.in0(sig[sch(i + 1)]),
					.in1(sig[sch(i + 2)]),
					.in2(sig[sch(i + 3)]),
					.sum(sig[sch(i + 4)]),
					.carry(sig[sch(i + 5)])
				);
			end

			// Result extraction.
			// Format: [TAG, LENGTH, width, sig*width]
			TAG_RESULT: begin : gen_result
				localparam int unsigned  WIDTH = sch(i + 1);
				for(genvar  j = 0; j < WIDTH; j++) begin : gen_out_bit
					assign	out[j] = sig[sch(i + 2 + WIDTH - 1 - j)];  // schedule MSB-first, out LSB-first
				end : gen_out_bit
			end

			// RippleSum - LUT6CY carry-chain cascade. Per lut:
			// O51=fa_carry(A4,A1,A0) -> sum, O52=fa_sum(A4,A1,A0) -> carry chain.
			// Format: [TAG, LENGTH, width, carry_in, (a, b)*width, carry_out, sums*width]
			TAG_RIPPLE_SUM: begin : gen_ripple_sum
				localparam int unsigned  WIDTH = sch(i + 1);
				localparam int  BASE_PAIRS = i + 3;
				localparam int  CARRY_OUT_IDX = BASE_PAIRS + WIDTH * 2;
				localparam int  BASE_SUMS = CARRY_OUT_IDX + 1;

				localparam logic [63:0]  INIT_RS = 64'h9999_6666_eeee_8888;  // O51=fa_carry, O52=fa_sum
				localparam int  SLICE = place_field(e, 2, 0);
				localparam int  BEL0  = place_field(e, 2, 1);
				uwire [WIDTH:0]  carry;
				assign	carry[0] = sig[sch(i + 2)];
				for(genvar  k = 0; k < WIDTH; k++) begin : gen_rs
					(* HU_SET = $sformatf("p%0d", SLICE), RLOC = $sformatf("X0Y%0d", SLICE),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL0 + k),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT_RS)) ripple_fa (
						.I0(sig[sch(BASE_PAIRS + k * 2 + 0)]),
						.I1(sig[sch(BASE_PAIRS + k * 2 + 1)]),
						.I2(1'b0), .I3(1'b0), .I4(carry[k]),
						.O51(sig[sch(BASE_SUMS + k)]), .O52(carry[k + 1]), .PROP()
					);
				end : gen_rs
				assign	sig[sch(CARRY_OUT_IDX)] = carry[WIDTH];
			end

			// DualRailRippleSum - two parallel LUT6CY carry-chains.
			// Format: [TAG, LENGTH, width, carry_in_top, carry_in_btm,
			//          top_in*(4*width), btm_in*width,
			//          carry_out_top, carry_btm, top_sums*width, btm_sums*width]
			TAG_DUAL_RAIL_RIPPLE_SUM: begin : gen_dual_rail_ripple_sum
				localparam int unsigned  WIDTH = sch(i + 1);
				localparam int  BASE_IN_TOP = i + 4;
				localparam int  BASE_IN_BTM = i + 4 + WIDTH * 4;
				localparam int  BASE_OUT = i + 4 + WIDTH * 5;

				uwire [4*WIDTH-1:0]  top_in;
				uwire [WIDTH-1:0]    btm_in;
				logic [WIDTH:0]      top_sums;
				logic [WIDTH-1:0]    btm_sums;
				for(genvar  p = 0; p < WIDTH; p++) begin : gen_gather
					assign	top_in[p * 4 + 0] = sig[sch(BASE_IN_TOP + p * 4 + 0)];
					assign	top_in[p * 4 + 1] = sig[sch(BASE_IN_TOP + p * 4 + 1)];
					assign	top_in[p * 4 + 2] = sig[sch(BASE_IN_TOP + p * 4 + 2)];
					assign	top_in[p * 4 + 3] = sig[sch(BASE_IN_TOP + p * 4 + 3)];
					assign	btm_in[p]         = sig[sch(BASE_IN_BTM + p)];
				end : gen_gather

				// Top and bottom chains sit in independent HU_SET groups
				// (p<top> / p<btm>) so they never get co-mingled in a slice.
				localparam logic [63:0]  INIT_TOP = 64'h9669_6996_ff96_9600;  // O51=fa_carry(A3,A4,fa_sum(A0,A1,A2)), O52=fa_sum(...)
				localparam logic [63:0]  INIT_BTM = 64'he817_17e8_ffe8_e800;  // O51=fa_carry(A3,A4,fa_carry(A0,A1,A2)), O52=fa_sum(...)
				localparam int  SLICE_TOP = place_field(e, 4, 0);
				localparam int  BEL_TOP   = place_field(e, 4, 1);
				localparam int  SLICE_BTM = place_field(e, 4, 2);
				localparam int  BEL_BTM   = place_field(e, 4, 3);
				uwire [WIDTH:0]  carry_top;
				uwire [WIDTH:0]  carry_btm;
				assign	carry_top[0] = sig[sch(i + 2)];
				assign	carry_btm[0] = sig[sch(i + 3)];
				for(genvar  p = 0; p < WIDTH; p++) begin : gen_drs
					(* HU_SET = $sformatf("p%0d", SLICE_TOP), RLOC = $sformatf("X0Y%0d", SLICE_TOP),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL_TOP + p),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT_TOP)) drs_top (
						.I0(top_in[p * 4 + 0]), .I1(top_in[p * 4 + 1]),
						.I2(top_in[p * 4 + 2]), .I3(top_in[p * 4 + 3]),
						.I4(carry_top[p]),
						.O51(top_sums[p + 1]), .O52(carry_top[p + 1]), .PROP()
					);
					(* HU_SET = $sformatf("p%0d", SLICE_BTM), RLOC = $sformatf("X0Y%0d", SLICE_BTM),
					   BEL = $sformatf("%c5LUT", 8'h41 + BEL_BTM + p),
					   DONT_TOUCH = "yes" *)
					LUT6CY #(.INIT(INIT_BTM)) drs_btm (
						.I0(top_in[p * 4 + 0]), .I1(top_in[p * 4 + 1]),  // shared with top
						.I2(top_in[p * 4 + 2]), .I3(btm_in[p]),
						.I4(carry_btm[p]),
						.O51(btm_sums[p]), .O52(carry_btm[p + 1]), .PROP()
					);
				end : gen_drs
				assign	sig[sch(BASE_OUT)] = carry_top[WIDTH];
				assign	top_sums[0]             = carry_btm[WIDTH];
				assign	sig[sch(BASE_OUT + 1)] = top_sums[0];
				for(genvar  p = 0; p < WIDTH; p++) begin : gen_scatter
					assign	sig[sch(BASE_OUT + 2 + p)]         = top_sums[p + 1];
					assign	sig[sch(BASE_OUT + 2 + WIDTH + p)] = btm_sums[p];
				end : gen_scatter
			end

			// Constant 1.
			// Format: [TAG, LENGTH, out]
			TAG_CONST: begin : gen_const
				assign	sig[sch(i + 1)] = 1'b1;
			end

			// 2-input gate (LUT2).
			// Format: [TAG, LENGTH, init, i0, i1, o]   (init = 4-bit truth table)
			TAG_GATE_LUT2: begin : gen_lut2
				localparam int  INIT_W = sch(i + 1);
				gate_lut2 #(.INIT(INIT_W[3:0])) lut2_inst (
					.i0(sig[sch(i + 2)]),
					.i1(sig[sch(i + 3)]),
					.o(sig[sch(i + 4)])
				);
			end

			// Quaternary adder (Versal). Arithmetic in adder_quad
			// (compressor_counters.sv). Gathers the four addends a,b,c,d (one bit
			// per column, weight 2^col) plus the 2-bit transfer t (5th bit of cols
			// 0,1), trailing zeros trimmed per input; scatters the num_cols+2 sum
			// bits back. Combinational - standalone and in the accumulator loop.
			// Format: [TAG, LENGTH, num_cols, Wa, Wb, Wc, Wd, num_luts, t0, t1,
			//          a[0..Wa-1], b[0..Wb-1], c[0..Wc-1], d[0..Wd-1],
			//          out[0..num_cols+1]]
			// TAG_QUATERNARY_ADDER_SPLIT shares this layout and only registers
			// adder_quad between its two LUT rows (ACC_KIND=2, the pre-adder folding
			// the residual heap into one row ahead of the accumulator).
			TAG_QUATERNARY_ADDER, TAG_QUATERNARY_ADDER_SPLIT: begin : gen_quaternary_adder
				localparam bit  SPLIT = (TAG == TAG_QUATERNARY_ADDER_SPLIT);
				localparam int unsigned  NUM_COLS = sch(i + 1);
				localparam int unsigned  Wa       = sch(i + 2);
				localparam int unsigned  Wb       = sch(i + 3);
				localparam int unsigned  Wc       = sch(i + 4);
				localparam int unsigned  Wd       = sch(i + 5);
				localparam int  A_BASE   = i + 9;
				localparam int  B_BASE   = A_BASE + Wa;
				localparam int  C_BASE   = B_BASE + Wb;
				localparam int  D_BASE   = C_BASE + Wc;
				localparam int  OUT_BASE = D_BASE + Wd;

				uwire [Wa-1:0]  a;
				uwire [Wb-1:0]  b;
				uwire [Wc-1:0]  c;
				uwire [Wd-1:0]  d;
				uwire [1:0]     t;
				uwire [NUM_COLS+1:0]  s;

				for(genvar  k = 0; k < Wa; k++) begin : gen_qap_gather_a
					assign	a[k] = sig[sch(A_BASE + k)];
				end : gen_qap_gather_a
				for(genvar  k = 0; k < Wb; k++) begin : gen_qap_gather_b
					assign	b[k] = sig[sch(B_BASE + k)];
				end : gen_qap_gather_b
				for(genvar  k = 0; k < Wc; k++) begin : gen_qap_gather_c
					assign	c[k] = sig[sch(C_BASE + k)];
				end : gen_qap_gather_c
				for(genvar  k = 0; k < Wd; k++) begin : gen_qap_gather_d
					assign	d[k] = sig[sch(D_BASE + k)];
				end : gen_qap_gather_d
				assign	t[0] = sig[sch(i + 7)];
				assign	t[1] = sig[sch(i + 8)];

				adder_quad #(.Wa(Wa), .Wb(Wb), .Wc(Wc), .Wd(Wd), .PIPE_MID(SPLIT)) aq (
					.clk, .en(en_i), .a(a), .b(b), .c(c), .d(d), .t(t), .s(s)
				);

				for(genvar  o = 0; o < NUM_COLS + 2; o++) begin : gen_qap_scatter
					assign	sig[sch(OUT_BASE + o)] = s[o];
				end : gen_qap_scatter
			end

			// Ternary adder (7-Series/UltraScale final adder). t0/t1 are the
			// column-0 transfer bits (weight 2**0), absorbed at the LSB.
			// Format: [TAG, LENGTH, num_cols, Wa, Wb, Wc, t0, t1,
			//          a[0..Wa-1], b[0..Wb-1], c[0..Wc-1], out[0..num_cols+1]]
			TAG_TERNARY_ADDER: begin : gen_ternary_adder
				localparam int unsigned  NUM_COLS = sch(i + 1);
				localparam int unsigned  Wa = sch(i + 2);
				localparam int unsigned  Wb = sch(i + 3);
				localparam int unsigned  Wc = sch(i + 4);
				localparam int  A_BASE = i + 7;
				localparam int  B_BASE = A_BASE + Wa;
				localparam int  C_BASE = B_BASE + Wb;
				localparam int  OUT_BASE = C_BASE + Wc;

				uwire [Wa > 0? Wa-1 : 0:0]  a;
				uwire [Wb > 0? Wb-1 : 0:0]  b;
				uwire [Wc > 0? Wc-1 : 0:0]  c;
				uwire [1:0]  t;
				uwire [NUM_COLS+1:0]  sum;

				for(genvar  k = 0; k < Wa; k++)  assign  a[k] = sig[sch(A_BASE + k)];
				for(genvar  k = 0; k < Wb; k++)  assign  b[k] = sig[sch(B_BASE + k)];
				for(genvar  k = 0; k < Wc; k++)  assign  c[k] = sig[sch(C_BASE + k)];
				assign	t = {sig[sch(i + 6)], sig[sch(i + 5)]};  // {t1, t0}

				ternary_adder #(.Wa(Wa), .Wb(Wb), .Wc(Wc)) ta (
					.a(a), .b(b), .c(c), .t(t), .s(sum)
				);

				for(genvar  o = 0; o < NUM_COLS + 2; o++) begin : gen_scatter
					assign	sig[sch(OUT_BASE + o)] = sum[o];
				end : gen_scatter
			end

			// Binary adder (2 addends, no transfers). Emitted twice by the split
			// accumulator (ACC_KIND=1): once feed-forward to fold the height-2
			// residual into one row, once in the feedback loop. Row 0 is present
			// in every live column, so max(Wa, Wb) == num_cols and the num_cols+1
			// sum bits cover the whole adder output.
			// Format: [TAG, LENGTH, num_cols, Wa, Wb, a[0..Wa-1], b[0..Wb-1],
			//          out[0..num_cols]]
			TAG_BINARY_ADDER: begin : gen_binary_adder
				localparam int unsigned  NUM_COLS = sch(i + 1);
				localparam int unsigned  Wa       = sch(i + 2);
				localparam int unsigned  Wb       = sch(i + 3);
				localparam int  A_BASE   = i + 4;
				localparam int  B_BASE   = A_BASE + Wa;
				localparam int  OUT_BASE = B_BASE + Wb;

				uwire [Wa-1:0]  a;
				uwire [Wb-1:0]  b;
				uwire [(Wa > Wb? Wa : Wb):0]  s;

				for(genvar  k = 0; k < Wa; k++) begin : gen_ba_gather_a
					assign	a[k] = sig[sch(A_BASE + k)];
				end : gen_ba_gather_a
				for(genvar  k = 0; k < Wb; k++) begin : gen_ba_gather_b
					assign	b[k] = sig[sch(B_BASE + k)];
				end : gen_ba_gather_b

				adder_bin #(.Wa(Wa), .Wb(Wb)) ab (.a(a), .b(b), .s(s));

				for(genvar  o = 0; o <= NUM_COLS; o++) begin : gen_ba_scatter
					assign	sig[sch(OUT_BASE + o)] = s[o];
				end : gen_ba_scatter
			end

			// Generic en-gated register (pipeline / accumulator).
			// Format: [TAG, LENGTH, has_rst, init, rst_sig, src, out]
			TAG_REG: begin : gen_reg
				localparam int  HAS_RST = sch(i + 1);
				localparam int  INIT_W = sch(i + 2);
				localparam logic  INIT_V = INIT_W[0];
				logic  Reg = INIT_V;
				always_ff @(posedge clk) begin
					if(en_i) begin
						if(HAS_RST != 0 && sig[sch(i + 3)])
							Reg <= INIT_V;
						else
							Reg <= sig[sch(i + 4)];
					end
				end
				assign	sig[sch(i + 5)] = Reg;
			end

			// TAG_REG_LAYER - a whole register layer (N flops sharing HAS_RST/
			// INIT/rst_sig) in one record, saving TAG_REG's 5 fixed words per bit.
			// Format: [TAG, LENGTH, has_rst, init, rst_sig, N, (src,out) x N].
			TAG_REG_LAYER: begin : gen_reg_layer
				localparam int    HAS_RST = sch(i + 1);
				localparam int    INIT_W  = sch(i + 2);
				localparam logic  INIT_V  = INIT_W[0];
				localparam int    RST_S   = sch(i + 3);
				localparam int    NREG    = sch(i + 4);
				for(genvar  r = 0; r < NREG; r++) begin : gen_bit
					logic  Reg = INIT_V;
					always_ff @(posedge clk) begin
						if(en_i) begin
							if(HAS_RST != 0 && sig[RST_S])
								Reg <= INIT_V;
							else
								Reg <= sig[sch(i + 5 + 2*r)];
						end
					end
					assign	sig[sch(i + 6 + 2*r)] = Reg;
				end : gen_bit
			end

			// TAG_STAGE_BOUNDARY - deferred pipeline register insertion point.
			// The schedule emits one boundary per compression stage.  The
			// Bresenham formula selects min(PIPE_DEPTH, NUM_STAGES) of them
			// for register insertion; the rest become wires.
			// Format: [TAG, LENGTH, STAGE_IDX, NUM_STAGES, N, (src,out) x N].
			TAG_STAGE_BOUNDARY: begin : gen_stage_boundary
				localparam int unsigned  STAGE_IDX  = sch(i + 1);
				localparam int unsigned  NUM_STAGES = sch(i + 2);
				localparam int unsigned  NREG       = sch(i + 3);
				localparam int unsigned  D = (PIPE_DEPTH < NUM_STAGES)? PIPE_DEPTH : NUM_STAGES;
				localparam bit  REG = (D > 0) && ((STAGE_IDX * D / NUM_STAGES) < ((STAGE_IDX + 1) * D / NUM_STAGES));
				for(genvar  r = 0; r < NREG; r++) begin : gen_bit
					if(REG) begin : genReg
						logic  Reg = 1'b0;
						always_ff @(posedge clk) begin
							if(en_i)  Reg <= sig[sch(i + 4 + 2*r)];
						end
						assign	sig[sch(i + 5 + 2*r)] = Reg;
					end : genReg
					else begin : genWire
						assign	sig[sch(i + 5 + 2*r)] = sig[sch(i + 4 + 2*r)];
					end : genWire
				end : gen_bit
			end

			// Reserved / never-emitted tags emit nothing.
			default: ;

		endcase
	end : gen_entry

`default_nettype wire
endmodule : compressor
