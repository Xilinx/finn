/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Counters and final adders of the compressor trees.
 * @author	Simon Gerber <simon.gerber@amd.com>
 * @reference	K. J. Hoßfeld, H. J. Damsgaard, J. Nurmi, M. Blott, and
 *		T. B. Preußer, "High-efficiency Compressor Trees for Latest
 *		AMD FPGAs," ACM TRETS, 2024. DOI: 10.1145/3645097
 ***************************************************************************/

// =============================================================================
// Fixed-shape LUT counters

// TenSix - 10:6 counter.
module ten_six (
	input  wire logic in0, in1, in2, in3, in4,
	input  wire logic in5, in6, in7, in8, in9,
	output logic o_00, o_01,             // col+0 bits
	output logic o_10, o_11, o_12, o_13  // col+1 bits
);
`default_nettype none
	LUT6_2 #(.INIT(64'hff96_9600_9669_6996)) lut1 (
		.I0(in0), .I1(in1), .I2(in2), .I3(in3), .I4(in4), .I5(1'b1),
		.O5(o_00), .O6(o_10)
	);
	LUT6_2 #(.INIT(64'hff96_9600_9669_6996)) lut2 (
		.I0(in5), .I1(in6), .I2(in7), .I3(in8), .I4(in9), .I5(1'b1),
		.O5(o_01), .O6(o_11)
	);
	LUT5 #(.INIT(32'heeee_8888)) lut3a (
		.I0(in0), .I1(in1), .I2(in5), .I3(in6), .I4(in2),
		.O(o_12)
	);
	LUT5 #(.INIT(32'hfff0_f000)) lut3b (
		.I0(in0), .I1(in1), .I2(in5), .I3(in6), .I4(in7),
		.O(o_13)
	);
`default_nettype wire
endmodule : ten_six

// FiveTwo (5:2 counter) - 2x LUT6_2.
module comp_five_two (
	input  wire logic [4:0] col0,
	input  wire logic [1:0] col1,
	output logic       out0,     // col shift
	output logic       out1_0,   // col shift+1
	output logic       out1_1,   // col shift+1
	output logic       out2      // col shift+2
);
`default_nettype none
	LUT6_2 #(.INIT(64'hff96_9600_9669_6996)) five_two_1 (
		.I0(col0[0]), .I1(col0[1]), .I2(col0[2]), .I3(col0[3]), .I4(col0[4]), .I5(1'b1),
		.O5(out0), .O6(out1_0)
	);
	LUT6_2 #(.INIT(64'hffe8_e800_e817_17e8)) five_two_2 (
		.I0(col0[0]), .I1(col0[1]), .I2(col0[2]), .I3(col1[0]), .I4(col1[1]), .I5(1'b1),
		.O5(out1_1), .O6(out2)
	);
`default_nettype wire
endmodule : comp_five_two

// SixThree (6:3 counter) - 3x LUT6 (popcount bits 0/1/2).
module comp_six_three (
	input  wire logic [5:0] in,
	output logic       out0,
	output logic       out1,
	output logic       out2
);
`default_nettype none
	LUT6 #(.INIT(64'h6996_9669_9669_6996)) six_three_1 (
		.O(out0),
		.I0(in[0]), .I1(in[1]), .I2(in[2]), .I3(in[3]), .I4(in[4]), .I5(in[5])
	);
	LUT6 #(.INIT(64'h8117_177e_177e_7ee8)) six_three_2 (
		.O(out1),
		.I0(in[0]), .I1(in[1]), .I2(in[2]), .I3(in[3]), .I4(in[4]), .I5(in[5])
	);
	LUT6 #(.INIT(64'hfee8_e880_e880_8000)) six_three_3 (
		.O(out2),
		.I0(in[0]), .I1(in[1]), .I2(in[2]), .I3(in[3]), .I4(in[4]), .I5(in[5])
	);
`default_nettype wire
endmodule : comp_six_three

// FA - full adder (LUT6_2): O5=carry, O6=sum.
module comp_fa (
	input  wire logic in0,
	input  wire logic in1,
	input  wire logic in2,
	output logic sum,
	output logic carry
);
`default_nettype none
	LUT6_2 #(.INIT(64'h9696_9696_e8e8_e8e8)) fa_lut (
		.I0(in0), .I1(in1), .I2(in2), .I3(1'b0), .I4(1'b0), .I5(1'b1),
		.O5(carry), .O6(sum)
	);
`default_nettype wire
endmodule : comp_fa

// =============================================================================

// Gate LUTs (data-dependent INIT)

// 2-input gate (LUT2).
module gate_lut2 #(
	logic [3:0]  INIT = 4'h0
) (
	input  wire logic i0,
	input  wire logic i1,
	output logic o
);
`default_nettype none
	LUT2 #(.INIT(INIT)) lut2_inst (.O(o), .I0(i0), .I1(i1));
`default_nettype wire
endmodule : gate_lut2


// ===========================================================================

// Ternary adder (7-Series/UltraScale final adder)
module ternary_adder #(
	int unsigned  Wa = 1,
	int unsigned  Wb = 1,
	int unsigned  Wc = 1,

	localparam int unsigned  MAX_AB = (Wa > Wb)? Wa : Wb,
	localparam int unsigned  W      = (MAX_AB > Wc)? MAX_AB : Wc
)(
	input  wire logic [Wa > 0? Wa-1 : 0:0] a,
	input  wire logic [Wb > 0? Wb-1 : 0:0] b,
	input  wire logic [Wc > 0? Wc-1 : 0:0] c,
	input  wire logic [1:0] t,    // Transfer bits (carry-ins for cols 0-1)
	output logic [W+1:0] s
);
`default_nettype none
	// Zero-extend operands to working width
	uwire [W-1:0]  a_ext, b_ext, c_ext;
	if(Wa > 0 && Wa < W)
		assign  a_ext = {{(W-Wa){1'b0}}, a};
	else if(Wa == W)
		assign  a_ext = a;
	else
		assign  a_ext = '0;

	if(Wb > 0 && Wb < W)
		assign  b_ext = {{(W-Wb){1'b0}}, b};
	else if(Wb == W)
		assign  b_ext = b;
	else
		assign  b_ext = '0;

	if(Wc > 0 && Wc < W)
		assign  c_ext = {{(W-Wc){1'b0}}, c};
	else if(Wc == W)
		assign  c_ext = c;
	else
		assign  c_ext = '0;

	// Ternary add via LUT6_2 generate/propagate + CARRY4 binary sum.
	localparam int unsigned  NL   = W + 1;          // LUT6_2 columns (incl. carry-out col)
	localparam int unsigned  NC4  = (NL + 3) / 4;   // CARRY4 blocks
	localparam int unsigned  WPAD = NC4 * 4;        // padded carry-chain width

	uwire [NL-1:0]  gen;   // O5 = fa_carry (majority) per column
	uwire [NL-1:0]  prop;  // O6 = fa_sum ^ LUT carry-in per column

	for(genvar col = 0; col < NL; col++) begin : gen_luts
		uwire  ai, bi, ci_bit, i3;
		assign  ai     = (col < W)? a_ext[col] : 1'b0;
		assign  bi     = (col < W)? b_ext[col] : 1'b0;
		assign  ci_bit = (col < W)? c_ext[col] : 1'b0;
		assign  i3     = (col == 0)? t[0] : gen[col-1];
		LUT6_2 #(.INIT(64'h69966996E8E8E8E8)) fa_lut (
			.I0(ai), .I1(bi), .I2(ci_bit), .I3(i3), .I4(1'b0), .I5(1'b1),
			.O5(gen[col]), .O6(prop[col])
		);
	end : gen_luts

	uwire [WPAD-1:0]  di_pad, s_pad, o_full, co_full;
	for(genvar col = 0; col < WPAD; col++) begin : gen_pad
		assign  di_pad[col] = (col >= NL)? 1'b0 :
		                      (col == 0)  ? t[0] : gen[col-1];
		assign  s_pad[col]  = (col >= NL)? 1'b0 : prop[col];
	end : gen_pad

	for(genvar blk = 0; blk < NC4; blk++) begin : gen_c4
		CARRY4 c4 (
			.CI    (blk == 0? 1'b0 : co_full[blk*4 - 1]),
			.CYINIT(blk == 0? t[1] : 1'b0),
			.DI    (di_pad[blk*4 +: 4]),
			.S     (s_pad[blk*4 +: 4]),
			.O     (o_full[blk*4 +: 4]),
			.CO    (co_full[blk*4 +: 4])
		);
	end : gen_c4

	for(genvar col = 0; col <= W; col++) begin : gen_out
		assign  s[col] = o_full[col];
	end : gen_out
	assign  s[W+1] = co_full[W];

`default_nettype wire
endmodule : ternary_adder


// ==============================================================================

// Quaternary adder
module adder_quad #(
	int unsigned  Wa = 1,
	int unsigned  Wb = 1,
	int unsigned  Wc = 1,
	int unsigned  Wd = 1,
	// Register between the two LUT rows, splitting the adder into two pipeline
	// stages of one LUT row + one carry chain each. The bottom row re-reads the
	// raw operands (I0/I1/I2), so a/b/c must be delayed with the top row's
	// output - hence ~4*W flops. clk/en are unused when PIPE_MID=0.
	bit           PIPE_MID = 0,
	// MAX_CD is also the first column where both c and d are zero, i.e. the
	// start of the 2-input tail.
	localparam int unsigned  MAX_AB = (Wa > Wb)? Wa : Wb,
	localparam int unsigned  MAX_CD = (Wc > Wd)? Wc : Wd,
	localparam int unsigned  W      = (MAX_AB > MAX_CD)? MAX_AB : MAX_CD
)(
	input   wire logic  clk,
	input   wire logic  en,
	input   wire logic [Wa > 0? Wa-1 : 0:0]  a,
	input   wire logic [Wb > 0? Wb-1 : 0:0]  b,
	input   wire logic [Wc > 0? Wc-1 : 0:0]  c,
	input   wire logic [Wd > 0? Wd-1 : 0:0]  d,
	input   wire logic [  1:0]  t,
	output  logic [W+1:0]  s
);
`default_nettype none

	localparam logic [63:0]  INIT_TOP = 64'hff96_9600_9669_6996;
	localparam logic [63:0]  INIT_BTM = 64'hffe8_e800_e817_17e8;
	localparam logic [63:0]  INIT_TOP_TRANSITION = 64'heeee_8888_9999_6666;
	localparam logic [63:0]  INIT_BTM_START_CHAIN = 64'hff66_6600_6699_9966;
	localparam logic [63:0]  INIT_BINARY_CHAIN = 64'h8ff8_0880_7887_8778;

	// Top row truncated at tail start + 1 transition; bottom row handles tail.
	// Guard: tail >= 2 columns required for savings; (MAX_CD + 2 <= W) avoids underflow.
	localparam int unsigned  TOP_LUTS = (MAX_CD + 2 <= W)? MAX_CD + 1 : W;

	if(W > 0) begin : gen_adder
		uwire [W-1:0]  a_ext, b_ext, c_ext, d_ext;
		assign  a_ext = (Wa > 0)? ((W > Wa)? {{(W-Wa){1'b0}}, a} : a) : '0;
		assign  b_ext = (Wb > 0)? ((W > Wb)? {{(W-Wb){1'b0}}, b} : b) : '0;
		assign  c_ext = (Wc > 0)? ((W > Wc)? {{(W-Wc){1'b0}}, c} : c) : '0;
		assign  d_ext = (Wd > 0)? ((W > Wd)? {{(W-Wd){1'b0}}, d} : d) : '0;

		// Two-row structure with LOOKAHEAD8 fast carries.
		uwire [W-1:0]  top_cy, top_prop, top_out;
		uwire [W-1:0]  bot_cy, bot_prop;

		// Bottom-row view of everything produced above the cut. With PIPE_MID the
		// bottom row (and s[0], which is a top-row output) run one cycle later, so
		// they must all see the registered copies or the rows would be skewed.
		uwire [W-1:0]  a_bot, b_bot, c_bot, top_out_bot;
		uwire          top_cy_last_bot, t1_bot;
		if(PIPE_MID) begin : gen_mid_reg
			logic [W-1:0]  AMid = 'x, BMid = 'x, CMid = 'x, TopOutMid = 'x;
			logic          TopCyLastMid = 'x, T1Mid = 'x;
			always_ff @(posedge clk) begin
				if(en) begin
					AMid         <= a_ext;
					BMid         <= b_ext;
					CMid         <= c_ext;
					TopOutMid    <= top_out;
					TopCyLastMid <= top_cy[TOP_LUTS-1];
					T1Mid        <= t[1];
				end
			end
			assign	a_bot           = AMid;
			assign	b_bot           = BMid;
			assign	c_bot           = CMid;
			assign	top_out_bot     = TopOutMid;
			assign	top_cy_last_bot = TopCyLastMid;
			assign	t1_bot          = T1Mid;
		end : gen_mid_reg
		else begin : gen_no_mid_reg
			assign	a_bot           = a_ext;
			assign	b_bot           = b_ext;
			assign	c_bot           = c_ext;
			assign	top_out_bot     = top_out;
			assign	top_cy_last_bot = top_cy[TOP_LUTS-1];
			assign	t1_bot          = t[1];
		end : gen_no_mid_reg

		// LOOKAHEAD8 output arrays (one per 8-LUT block)
		localparam int  NUM_LOOKAHEAD = (W + 7) / 8;
		uwire [NUM_LOOKAHEAD-1:0]  top_la_coutb, top_la_coutd, top_la_coutf, top_la_couth;
		uwire [NUM_LOOKAHEAD-1:0]  bot_la_coutb, bot_la_coutd, bot_la_coutf, bot_la_couth;

		// LOOKAHEAD8: fast carries for even positions >=2. Bottom row only if >=5 LUTs in block.
		for(genvar g = 0; g < NUM_LOOKAHEAD; g++) begin : gen_lookahead
			// Top row: always instantiate all blocks
			LOOKAHEAD8 #(
				.LOOKB("TRUE"),
				.LOOKD("TRUE"),
				.LOOKF("TRUE"),
				.LOOKH("TRUE")
			) top_la (
				.COUTB(top_la_coutb[g]),  // Fast carry for position g*8+1
				.COUTD(top_la_coutd[g]),  // Fast carry for position g*8+3
				.COUTF(top_la_coutf[g]),  // Fast carry for position g*8+5
				.COUTH(top_la_couth[g]),  // Fast carry for position g*8+7
				.CIN(g == 0? t[0] : top_la_couth[g-1]),  // Transfer bit or chain from previous block
				.CYA(g*8+0 < TOP_LUTS? top_cy[g*8+0] : 1'b0),
				.CYB(g*8+1 < TOP_LUTS? top_cy[g*8+1] : 1'b0),
				.CYC(g*8+2 < TOP_LUTS? top_cy[g*8+2] : 1'b0),
				.CYD(g*8+3 < TOP_LUTS? top_cy[g*8+3] : 1'b0),
				.CYE(g*8+4 < TOP_LUTS? top_cy[g*8+4] : 1'b0),
				.CYF(g*8+5 < TOP_LUTS? top_cy[g*8+5] : 1'b0),
				.CYG(g*8+6 < TOP_LUTS? top_cy[g*8+6] : 1'b0),
				.CYH(g*8+7 < TOP_LUTS? top_cy[g*8+7] : 1'b0),
				.PROPA(g*8+0 < TOP_LUTS? top_prop[g*8+0] : 1'b0),
				.PROPB(g*8+1 < TOP_LUTS? top_prop[g*8+1] : 1'b0),
				.PROPC(g*8+2 < TOP_LUTS? top_prop[g*8+2] : 1'b0),
				.PROPD(g*8+3 < TOP_LUTS? top_prop[g*8+3] : 1'b0),
				.PROPE(g*8+4 < TOP_LUTS? top_prop[g*8+4] : 1'b0),
				.PROPF(g*8+5 < TOP_LUTS? top_prop[g*8+5] : 1'b0),
				.PROPG(g*8+6 < TOP_LUTS? top_prop[g*8+6] : 1'b0),
				.PROPH(g*8+7 < TOP_LUTS? top_prop[g*8+7] : 1'b0)
			);

			if(g*8+4 < W) begin : gen_bot_lookahead
				LOOKAHEAD8 #(
					.LOOKB("TRUE"),
					.LOOKD("TRUE"),
					.LOOKF("TRUE"),
					.LOOKH("TRUE")
				) bot_la (
					.COUTB(bot_la_coutb[g]),
					.COUTD(bot_la_coutd[g]),
					.COUTF(bot_la_coutf[g]),
					.COUTH(bot_la_couth[g]),
					.CIN(g == 0? t1_bot : bot_la_couth[g-1]),  // Transfer bit or chain from previous block
					.CYA(g*8+0 < W? bot_cy[g*8+0] : 1'b0),
					.CYB(g*8+1 < W? bot_cy[g*8+1] : 1'b0),
					.CYC(g*8+2 < W? bot_cy[g*8+2] : 1'b0),
					.CYD(g*8+3 < W? bot_cy[g*8+3] : 1'b0),
					.CYE(g*8+4 < W? bot_cy[g*8+4] : 1'b0),
					.CYF(g*8+5 < W? bot_cy[g*8+5] : 1'b0),
					.CYG(g*8+6 < W? bot_cy[g*8+6] : 1'b0),
					.CYH(g*8+7 < W? bot_cy[g*8+7] : 1'b0),
					.PROPA(g*8+0 < W? bot_prop[g*8+0] : 1'b0),
					.PROPB(g*8+1 < W? bot_prop[g*8+1] : 1'b0),
					.PROPC(g*8+2 < W? bot_prop[g*8+2] : 1'b0),
					.PROPD(g*8+3 < W? bot_prop[g*8+3] : 1'b0),
					.PROPE(g*8+4 < W? bot_prop[g*8+4] : 1'b0),
					.PROPF(g*8+5 < W? bot_prop[g*8+5] : 1'b0),
					.PROPG(g*8+6 < W? bot_prop[g*8+6] : 1'b0),
					.PROPH(g*8+7 < W? bot_prop[g*8+7] : 1'b0)
				);
			end
			else begin : no_bot_lookahead
				assign  bot_la_coutb[g] = 1'b0;
				assign  bot_la_coutd[g] = 1'b0;
				assign  bot_la_coutf[g] = 1'b0;
				assign  bot_la_couth[g] = 1'b0;
			end
		end : gen_lookahead

		// Top row: asymmetric optimization (stops at TOP_LUTS, not W)
		for(genvar i = 0; i < TOP_LUTS; i++) begin : gen_top
			uwire  lut_carry_in;

			if(i == 0) begin : first
				assign  lut_carry_in = t[0];
			end
			else if(i % 2 == 1) begin : odd
				assign  lut_carry_in = top_cy[i-1];
			end
			else begin : even
				// Even >=2: fast carry from LOOKAHEAD8.
				// i=2->B, i=4->D, i=6->F, i=8->H (block 0), i=10->B (block 1), ...
				localparam int  LA_GROUP = (i - 2) / 8;
				localparam int  LA_OUT_SEL = ((i - 2) / 2) % 4;  // 0->B, 1->D, 2->F, 3->H
				assign  lut_carry_in = (LA_OUT_SEL == 0)? top_la_coutb[LA_GROUP] :
				                       (LA_OUT_SEL == 1)? top_la_coutd[LA_GROUP] :
				                       (LA_OUT_SEL == 2)? top_la_coutf[LA_GROUP] :
				                                           top_la_couth[LA_GROUP];
			end

			// Transition column: 2-input LUT where c=d=0.
			if(TOP_LUTS < W && i == MAX_CD) begin : transition_lut
				LUT6CY #(.INIT(INIT_TOP_TRANSITION)) top_lut (
					.O51(top_out[i]),
					.O52(top_cy[i]),
					.PROP(top_prop[i]),
					.I0(a_ext[i]),
					.I1(b_ext[i]),
					.I2(1'b0),  // c is zero at this position
					.I3(1'b0),  // d is zero at this position
					.I4(lut_carry_in)
				);
			end
			else begin : quaternary_lut
				LUT6CY #(.INIT(INIT_TOP)) top_lut (
					.O51(top_out[i]),
					.O52(top_cy[i]),
					.PROP(top_prop[i]),
					.I0(a_ext[i]),
					.I1(b_ext[i]),
					.I2(c_ext[i]),
					.I3(d_ext[i]),
					.I4(lut_carry_in)
				);
			end
		end : gen_top

		for(genvar i = TOP_LUTS; i < W; i++) begin : gen_top_unused
			assign  top_out[i] = 1'b0;
			assign  top_cy[i] = 1'b0;
			assign  top_prop[i] = 1'b0;
		end : gen_top_unused

		// Bottom row: quaternary until MAX_CD, then 2-input chain.
		for(genvar i = 0; i < W; i++) begin : gen_bot
			uwire  lut_carry_in;

			if(i == 0) begin : first
				assign  lut_carry_in = t1_bot;
			end
			else if(i % 2 == 1) begin : odd
				assign  lut_carry_in = bot_cy[i-1];
			end
			else begin : even
				localparam int  LA_GROUP = (i - 2) / 8;
				localparam int  LA_OUT_SEL = ((i - 2) / 2) % 4;  // 0->B, 1->D, 2->F, 3->H
				if(LA_GROUP*8+4 < W) begin : use_lookahead
					assign  lut_carry_in = (LA_OUT_SEL == 0)? bot_la_coutb[LA_GROUP] :
					                       (LA_OUT_SEL == 1)? bot_la_coutd[LA_GROUP] :
					                       (LA_OUT_SEL == 2)? bot_la_coutf[LA_GROUP] :
					                                           bot_la_couth[LA_GROUP];
				end
				else begin : use_ripple
					assign  lut_carry_in = bot_cy[i-1];
				end
			end

			if(i < MAX_CD) begin : quaternary_or_ternary
				// Positions 0..MAX_CD-1: full quaternary INIT. I3 takes the
				// next top LUT's O51 (valid: i+1 <= MAX_CD < TOP_LUTS when truncating,
				// or i+1 < W = TOP_LUTS otherwise).
				LUT6CY #(.INIT(INIT_BTM)) bot_lut (
					.O51(s[i+1]),
					.O52(bot_cy[i]),
					.PROP(bot_prop[i]),
					.I0(a_bot[i]),
					.I1(b_bot[i]),
					.I2(c_bot[i]),
					.I3((i+1 < TOP_LUTS)? top_out_bot[i+1] : top_cy_last_bot),
					.I4(lut_carry_in)
				);
			end
			else if(TOP_LUTS < W && i == MAX_CD) begin : start_chain
				// First tail column: inputs from column i+1, transition carry from top row.
				LUT6CY #(.INIT(INIT_BTM_START_CHAIN)) bot_lut (
					.O51(s[i+1]),
					.O52(bot_cy[i]),
					.PROP(bot_prop[i]),
					.I0((i+1 < W)? a_bot[i+1] : 1'b0),
					.I1((i+1 < W)? b_bot[i+1] : 1'b0),
					.I2(1'b0),
					.I3(top_cy_last_bot),  // = top_cy[MAX_CD], the transition carry
					.I4(lut_carry_in)
				);
			end
			else if(TOP_LUTS < W) begin : tail_chain
				// Remaining tail: 2-input chain, MSB inputs tied to 0.
				LUT6CY #(.INIT(INIT_BINARY_CHAIN)) bot_lut (
					.O51(s[i+1]),
					.O52(bot_cy[i]),
					.PROP(bot_prop[i]),
					.I0(a_bot[i]),
					.I1(b_bot[i]),
					.I2((i+1 < W)? a_bot[i+1] : 1'b0),
					.I3((i+1 < W)? b_bot[i+1] : 1'b0),
					.I4(lut_carry_in)
				);
			end
			else if(i+1 >= W || i == MAX_CD) begin : no_chain
				// Non-truncated (full-width top) path, last/first tail position:
				// can't use binary chain, so use quaternary INIT (degrades when c=d=0).
				LUT6CY #(.INIT(INIT_BTM)) bot_lut (
					.O51(s[i+1]),
					.O52(bot_cy[i]),
					.PROP(bot_prop[i]),
					.I0(a_bot[i]),
					.I1(b_bot[i]),
					.I2(c_bot[i]),
					.I3((i+1 < TOP_LUTS)? top_out_bot[i+1] : top_cy_last_bot),
					.I4(lut_carry_in)
				);
			end
			else begin : binary_chain
				// Non-truncated path interior tail: 2-input chain.
				LUT6CY #(.INIT(INIT_BINARY_CHAIN)) bot_lut (
					.O51(s[i+1]),
					.O52(bot_cy[i]),
					.PROP(bot_prop[i]),
					.I0(a_bot[i]),
					.I1(b_bot[i]),
					.I2(a_bot[i+1]),  // Next bit from a (guaranteed to exist)
					.I3(b_bot[i+1]),  // Next bit from b (guaranteed to exist)
					.I4(lut_carry_in)
				);
			end
		end : gen_bot

		assign  s[0] = top_out_bot[0];
		// s[1..W] already assigned in gen_bot
		assign  s[W+1] = bot_cy[W-1];
	end
	else begin : gen_zero
		// All inputs zero-width, output is just the transfers
		assign  s = {1'b0, t};
	end

`default_nettype wire
endmodule : adder_quad


// ==============================================================================

// Binary adder - 2 addends, one LUT row + one carry chain. Used by the split
// ("2-row") accumulator (ACC_KIND=1) twice: feed-forward to squeeze the
// height-2 residual into a single row, and inside the feedback loop to add
// that row to the accumulator. Behavioral on purpose - the target's native
// carry structure (Versal LUT6CY+LOOKAHEAD8, 7-Series CARRY4) is exactly what
// we want here, and inference picks it without a hand-built twin per family.
module adder_bin #(
	int unsigned  Wa = 1,
	int unsigned  Wb = 1
)(
	input   wire logic [Wa-1:0]  a,
	input   wire logic [Wb-1:0]  b,
	output  logic [(Wa > Wb? Wa : Wb):0]  s
);
`default_nettype none
	localparam int unsigned  W = (Wa > Wb)? Wa : Wb;

	assign	s = (W+1)'(a) + (W+1)'(b);

`default_nettype wire
endmodule : adder_bin
