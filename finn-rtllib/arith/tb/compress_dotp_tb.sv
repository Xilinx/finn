/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Testbench of compress_dotp: compressor trees against multiplications.
 *
 * @description
 *	Two compress_dotp instances read the same schedule from CACHE: the
 *	compressor trees and the behavioral model. Lane 0 of PE 0 enumerates
 *	every operand pair over the beats, the other lanes are random; random
 *	bubbles (zero) and stalls (en) interleave. Every result must match.
 *	The geometry comes in as generics (xelab -generic_top).
 ***************************************************************************/

module compress_dotp_tb #(
	int unsigned  FAMILY = 1,
	int unsigned  PE = 2,
	int unsigned  SIMD = 4,
	int unsigned  WW = 3,
	int unsigned  AW = 3,
	bit  SW = 1,
	bit  SA = 0,
	int unsigned  ACCU_WIDTH = 16,
	int unsigned  COMB_DEPTH = 0,
	int unsigned  ACC_KIND = 0,
	bit  BOOTH = 0,
	bit  BIPOLAR = 0,	// XNOR popcount of 1-bit BIPOLAR operands
	int unsigned  PRELOAD = 0,
	int unsigned  SF = 3,	// beats per dot product
	int unsigned  DOTS = 64,
	string  CACHE = "dotp.idx"
);

	localparam int unsigned  PAIRS = 1 << (WW + AW);

	logic  clk = 0;
	always #5ns clk = !clk;

	logic  rst = 1;
	logic  en = 0;
	logic  last = 0;
	logic  zero = 1;
	logic [PE*SIMD*WW-1:0]  w = '0;
	logic [SIMD*AW-1:0]  a = '0;

	uwire  vld[2];
	uwire [PE*ACCU_WIDTH-1:0]  p[2];
	for(genvar  m = 0; m < 2; m++) begin : genDut
		compress_dotp #(
			.FAMILY(FAMILY), .PE(PE), .SIMD(SIMD), .WW(WW), .AW(AW), .SW(SW), .SA(SA),
			.ACCU_WIDTH(ACCU_WIDTH), .COMB_DEPTH(COMB_DEPTH), .ACC_KIND(ACC_KIND), .BOOTH(BOOTH), .BIPOLAR(BIPOLAR),
			.ENABLE(1), .PRELOAD(PRELOAD), .CACHE(CACHE), .FORCE_BEHAVIORAL(m)
		) dut (
			.clk, .rst, .en, .last, .zero, .w, .a,
			.vld(vld[m]), .p(p[m])
		);
	end : genDut
	uwire  vld_t = vld[0];
	uwire  vld_m = vld[1];
	uwire [PE*ACCU_WIDTH-1:0]  p_t = p[0];
	uwire [PE*ACCU_WIDTH-1:0]  p_m = p[1];

	int unsigned  Checks = 0;
	int unsigned  Errors = 0;
	always_ff @(posedge clk) begin
		if(!rst && en) begin
			assert(vld_t == vld_m) else begin
				$error("vld differs: trees %0b, model %0b", vld_t, vld_m);
				Errors <= Errors + 1;
			end
			if(vld_t) begin
				Checks <= Checks + 1;
				assert(p_t == p_m) else begin
					$error("result %0d: trees %h, model %h", Checks, p_t, p_m);
					Errors <= Errors + 1;
				end
			end
		end
	end

	initial begin
		automatic int unsigned  k = 0;	// beat counter of the enumerating lane
		repeat(4) @(posedge clk);
		rst <= 0;
		en <= 1;
		for(int unsigned  d = 0; d < DOTS; d++) begin
			for(int unsigned  b = 0; b < SF; b++) begin
				// stalls and bubbles before the beat
				while($urandom_range(0, 7) == 0) begin
					en <= 0;
					zero <= $urandom();
					@(posedge clk);
					en <= 1;
				end
				while($urandom_range(0, 5) == 0) begin
					zero <= 1;
					last <= 0;
					w <= $urandom();
					@(posedge clk);
				end
				zero <= 0;
				last <= (b == SF-1);
				for(int unsigned  i = 0; i < PE*SIMD*WW; i++)  w[i] <= $urandom();
				for(int unsigned  i = 0; i < SIMD*AW; i++)  a[i] <= $urandom();
				w[WW-1:0] <= k % (1 << WW);
				a[AW-1:0] <= (k >> WW) % (1 << AW);
				k++;
				@(posedge clk);
			end
		end
		zero <= 1;
		last <= 0;
		repeat(32) @(posedge clk);
		if(k < PAIRS)  $error("only %0d of %0d operand pairs enumerated", k, PAIRS);
		if(Checks != DOTS)  $error("%0d of %0d results seen", Checks, DOTS);
		if(Errors == 0 && Checks == DOTS)  $display("RESULT PASS: %0d results, %0d beats", Checks, k);
		else  $display("RESULT FAIL: %0d errors in %0d results", Errors, Checks);
		$finish;
	end

endmodule : compress_dotp_tb
