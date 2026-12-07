/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Fabric dot products on compressor trees with absorbed bit products.
 * @author	Simon Gerber <simon.gerber@amd.com>
 * @reference	K. J. Hoßfeld, H. J. Damsgaard, J. Nurmi, M. Blott, and
 *		T. B. Preußer, "High-efficiency Compressor Trees for Latest
 *		AMD FPGAs," ACM TRETS, 2024. DOI: 10.1145/3645097
 *
 * @description
 *	PE dot products of SIMD products w[pe][i] * a[i], accumulated until
 *	`last`, each by one compressor tree that sums the bit products of all
 *	SIMD multiplications (compress_core.sv). The schedule comes from the
 *	cache read by compress_dotp.vhdl (finn.util.compressor_dotp): radix 2
 *	feeds the operand bits of every bit product (mul_comp_map) to the
 *	gate-absorbing first layer, radix-4 Booth the partial products of
 *	booth_comp_map. The accumulator restarts from the preload built into the
 *	schedule, the sign correction of the dot product. `zero` beats contribute
 *	nothing; the result of a dot product is valid PIPE cycles after `last`.
 *
 *	BIPOLAR: the products are the XNORs of 1-bit BIPOLAR operands (bit 1 for +1),
 *	the result their popcount.
 *
 *	FORCE_BEHAVIORAL replaces the trees by multiplications of the same
 *	latency for simulation.
 ***************************************************************************/

module compress_dotp_core import compressor_pkg::*; #(
	int unsigned  PE,
	int unsigned  SIMD,
	int unsigned  WW,	// weight width, the multiplicand
	int unsigned  AW,	// activation width
	bit  SW,	// signed weights
	bit  SA,	// signed activations
	int unsigned  ACCU_WIDTH,
	bit  BOOTH,
	bit  BIPOLAR = 0,	// XNOR popcount of 1-bit BIPOLAR operands
	int unsigned  TARGET,	// 1 = Versal, 0 = 7-series and UltraScale

	// Schedule and its metadata (compress_dotp.vhdl)
	int unsigned  SCHEDULE_LEN,
	int unsigned  SCHEDULE_CAP,
	int unsigned  SCHEDULE_NCH,
	bit [32*SCHEDULE_CAP-1:0]  SCHEDULE0,
	bit [(SCHEDULE_NCH > 1? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE1 = '0,
	bit [(SCHEDULE_NCH > 2? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE2 = '0,
	bit [(SCHEDULE_NCH > 3? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE3 = '0,
	bit [(SCHEDULE_NCH > 4? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE4 = '0,
	bit [(SCHEDULE_NCH > 5? 32*SCHEDULE_CAP : 32)-1:0]  SCHEDULE5 = '0,
	int unsigned  SIG_POOL_SIZE,
	int unsigned  INPUT_WIDTH,	// heap bits of SIMD products
	int unsigned  COMP_WIDTH,	// complement inputs, INPUT_WIDTH with absorption
	bit  ENABLE = 1,
	int unsigned  RST_SIG,
	int unsigned  EN_NEG_SIG,
	int unsigned  PIPE,	// last -> vld latency

	bit  FORCE_BEHAVIORAL = 0
)(
	input	logic  clk,
	input	logic  rst,
	input	logic  en,
	input	logic  last,
	input	logic  zero,	// a bubble: contributes nothing
	// flat vectors: the instantiating VHDL entity drives them
	input	logic [PE*SIMD*WW-1:0]  w_flat,
	input	logic [SIMD*AW-1:0]  a_flat,
	output	logic  vld,
	output	logic [PE*ACCU_WIDTH-1:0]  p_flat
);
`default_nettype none

	uwire [PE-1:0][SIMD-1:0][WW-1:0]  w = w_flat;
	uwire         [SIMD-1:0][AW-1:0]  a = a_flat;
	uwire signed [PE-1:0][ACCU_WIDTH-1:0]  p;
	assign	p_flat = p;

	// mul_comp_map takes the wider operand as its multiplicand.
	localparam bit  SWAPPED = AW > WW;
	localparam int unsigned  NA = SWAPPED? AW : WW;
	localparam int unsigned  NB = SWAPPED? WW : AW;
	localparam bit  SIGNED_A = SWAPPED? SA : SW;
	localparam bit  SIGNED_B = SWAPPED? SW : SA;
	localparam int unsigned  NCOLS = BOOTH? booth_columns(WW, AW, SW, SA) : mcm_columns(NA, NB, SIGNED_A, SIGNED_B);

	function automatic int unsigned col_height(input int unsigned  col);
		return  BOOTH? booth_height(col, WW, AW, SW, SA) : mcm_height(col, NA, NB, SIGNED_A, SIGNED_B);
	endfunction : col_height

	function automatic int unsigned heap_bits();
		automatic int unsigned  s = 0;
		for(int unsigned  c = 0; c < NCOLS; c++)  s += col_height(c);
		return  s;
	endfunction : heap_bits
	localparam int unsigned  NM = heap_bits();	// heap bits of one product

	initial begin
		if(SIMD*NM != INPUT_WIDTH) begin
			$error("%m: the schedule's %0d heap bits do not match %0d products of %0d bits.", INPUT_WIDTH, SIMD, NM);
			$finish;
		end
	end

	// last -> vld, en-gated as the datapath registers
	uwire  en_i = !ENABLE || en;
	if(PIPE == 0) begin : genVld
		assign	vld = en;
	end : genVld
	else begin : genVld
		logic [1:PIPE]  L = '0;
		always_ff @(posedge clk) begin
			if(rst)  L <= '0;
			else if(en_i) begin
				L[1] <= last;
				for(int unsigned  i = 2; i <= PIPE; i++)  L[i] <= L[i-1];
			end
		end
		assign	vld = L[PIPE];
	end : genVld

	if(FORCE_BEHAVIORAL) begin : genModel

		function automatic logic signed [ACCU_WIDTH-1:0] dotp(
			input logic [SIMD-1:0][WW-1:0]  ww,
			input logic [SIMD-1:0][AW-1:0]  aa
		);
			dotp = '0;
			for(int unsigned  i = 0; i < SIMD; i++)
				if(BIPOLAR)  dotp += (ww[i][0] == aa[i][0]);	// self-determined: XNOR of the bits
				else      dotp += $signed({SW && ww[i][WW-1], ww[i]}) * $signed({SA && aa[i][AW-1], aa[i]});
		endfunction : dotp

		for(genvar  pe = 0; pe < PE; pe++) begin : genPE
			uwire signed [ACCU_WIDTH-1:0]  contrib = zero? '0 : dotp(w[pe], a);
			uwire signed [ACCU_WIDTH-1:0]  sum;

			// Head mirrors the core's restart on rst or `last`.
			logic signed [ACCU_WIDTH-1:0]  Acc  = '0;
			logic  Head = 1;
			always_ff @(posedge clk) begin
				if(rst) begin
					Acc  <= '0;
					Head <= 1;
				end
				else if(en_i) begin
					Acc  <= sum;
					Head <= last;
				end
			end
			assign	sum = (Head? '0 : Acc) + contrib;

			// as the last -> vld chain, so that p and vld stay aligned
			if(PIPE == 0)  assign  p[pe] = sum;
			else begin : genDelay
				logic signed [ACCU_WIDTH-1:0]  P[1:PIPE] = '{ default: '0 };
				always_ff @(posedge clk) begin
					if(rst)  P <= '{ default: '0 };
					else if(en_i) begin
						P[1] <= sum;
						for(int unsigned  i = 2; i <= PIPE; i++)  P[i] <= P[i-1];
					end
				end
				assign	p[pe] = P[PIPE];
			end : genDelay
		end : genPE

	end : genModel
	else begin : genTrees

		for(genvar  pe = 0; pe < PE; pe++) begin : genPE
			uwire [ACCU_WIDTH-1:0]  sum;
			logic [INPUT_WIDTH-1:0]  heap;	// primary inputs, column-major over the lanes
			logic [(COMP_WIDTH > 0? COMP_WIDTH : 1)-1:0]  heap2;	// complements

			if(BOOTH) begin : genBooth
				uwire [NM-1:0]  o[SIMD];
				for(genvar  i = 0; i < SIMD; i++) begin : genMap
					booth_comp_map #(.NA(WW), .NB(AW), .SIGNED_A(SW), .SIGNED_B(SA)) map_i (
						.ia(w[pe][i]), .ib(a[i]), .o(o[i])
					);
				end : genMap
				always_comb begin
					automatic int unsigned  src[SIMD] = '{ default: 0 };
					automatic int unsigned  dst = 0;
					for(int unsigned  col = 0; col < NCOLS; col++)
						for(int unsigned  i = 0; i < SIMD; i++)
							for(int unsigned  row = 0; row < col_height(col); row++) begin
								heap[dst] = o[i][src[i]];
								src[i]++;
								dst++;
							end
				end
				assign	heap2 = '0;
			end : genBooth
			else begin : genRadix2
				uwire [NM-1:0]  oa[SIMD];
				uwire [NM-1:0]  ob[SIMD];
				for(genvar  i = 0; i < SIMD; i++) begin : genMap
					uwire [NA-1:0]  ia = SWAPPED? a[i] : w[pe][i];
					uwire [NB-1:0]  ib = SWAPPED? w[pe][i] : a[i];
					mul_comp_map #(.NA(NA), .NB(NB), .SIGNED_A(SIGNED_A), .SIGNED_B(SIGNED_B)) map_i (.ia, .ib);
					assign	oa[i] = map_i.oa;
					assign	ob[i] = map_i.ob;
				end : genMap
				// the gates read the multiplier bit as the primary, the multiplicand bit as its complement
				always_comb begin
					automatic int unsigned  src[SIMD] = '{ default: 0 };
					automatic int unsigned  dst = 0;
					for(int unsigned  col = 0; col < NCOLS; col++)
						for(int unsigned  i = 0; i < SIMD; i++)
							for(int unsigned  row = 0; row < col_height(col); row++) begin
								heap [dst] = ob[i][src[i]];
								heap2[dst] = oa[i][src[i]];
								src[i]++;
								dst++;
							end
				end
			end : genRadix2

			compressor #(
				.TARGET(TARGET),
				.INPUT_WIDTH(INPUT_WIDTH),
				.IN2_WIDTH(COMP_WIDTH > 0? COMP_WIDTH : 1),
				.OUTPUT_WIDTH(ACCU_WIDTH),
				.SCHEDULE_LEN(SCHEDULE_LEN),
				.SCHEDULE_CAP(SCHEDULE_CAP),
				.SCHEDULE_NCH(SCHEDULE_NCH),
				.SCHEDULE0(SCHEDULE0), .SCHEDULE1(SCHEDULE1), .SCHEDULE2(SCHEDULE2),
				.SCHEDULE3(SCHEDULE3), .SCHEDULE4(SCHEDULE4), .SCHEDULE5(SCHEDULE5),
				.SIG_POOL_SIZE(SIG_POOL_SIZE),
				.COMP_INPUT_WIDTH(COMP_WIDTH),
				.ACCUMULATE(1),
				.ENABLE(ENABLE),
				.RST_SIG(RST_SIG),
				.EN_NEG_SIG(EN_NEG_SIG)
			) core (
				.clk,
				.in(heap),
				.in_2(heap2),
				.rst(rst || last),
				.en_neg(rst || zero),
				.en,
				.out(sum)
			);
			assign	p[pe] = sum;
		end : genPE

	end : genTrees

`default_nettype wire
endmodule : compress_dotp_core
