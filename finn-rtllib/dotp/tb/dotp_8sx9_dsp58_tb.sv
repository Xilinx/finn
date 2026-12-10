/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Testbench for the DSP58 INT8 dot-product core dotp_8sx9_dsp58.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @author	Nikolaos Kavvadias <nikolaos.kavvadias@amd.com>
 * @details
 *	Broadcast and per-PE activations, chains of one to seven slices in one
 *	or several segments, behavioral model and DSP58 primitive, with random
 *	enable gaps, zeroed cycles and accumulation lengths. The accumulators
 *	are compared modulo 2**ACCU_WIDTH. Prints a final RESULT line.
 ***************************************************************************/

module dotp_8sx9_dsp58_tb;
`default_nettype none

	localparam int unsigned  ROUNDS = 217;

	localparam int unsigned  TEST_COUNT = 9;
	localparam bit           BROADCAST [TEST_COUNT] = '{ 1, 0, 1, 1, 1, 1, 0, 1, 0 };
	localparam int unsigned  PE        [TEST_COUNT] = '{ 2, 2, 1, 3, 1, 4, 3, 2, 2 };
	localparam int unsigned  SIMD      [TEST_COUNT] = '{ 3, 3, 6, 1, 9,16, 7,18, 5 };
	localparam int unsigned  SEGMENTLEN[TEST_COUNT] = '{ 0, 0, 0, 0, 1, 2, 1, 3, 0 };
	localparam int unsigned  A_WIDTH   [TEST_COUNT] = '{ 4, 4, 8, 9, 4, 8, 8, 8, 6 };
	localparam int unsigned  W_WIDTH   [TEST_COUNT] = '{ 4, 4, 8, 8, 2, 8, 8, 8, 5 };
	localparam int unsigned  ACCU_WIDTH[TEST_COUNT] = '{20,20,24,20,18,24,24,26,19 };
	localparam bit           A_SIGNED  [TEST_COUNT] = '{ 0, 1, 0, 1, 0, 0, 1, 0, 1 };
	localparam bit           BEHAVIORAL[TEST_COUNT] = '{ 1, 1, 1, 1, 1, 0, 0, 0, 0 };

	//-----------------------------------------------------------------------
	// Global Control
	logic  clk = 0;
	always #5ns clk = !clk;
	logic  rst = 1;
	initial begin
		repeat(16) @(posedge clk);
		rst <= 0;
	end

	int unsigned  Errors = 0;
	int unsigned  TotalChecks = 0;
	bit [TEST_COUNT-1:0]  done = '0;
	always_comb begin
		if(&done) begin
			if(Errors == 0)  $display("RESULT PASS checks=%0d", TotalChecks);
			else             $display("RESULT FAIL errors=%0d", Errors);
			$finish;
		end
	end

	//-----------------------------------------------------------------------
	// Parallel Test Instantiation
	for(genvar  t = 0; t < TEST_COUNT; t++) begin : genTests
		localparam int unsigned  P  = PE[t];
		localparam int unsigned  S  = SIMD[t];
		localparam int unsigned  AW = A_WIDTH[t];
		localparam int unsigned  WW = W_WIDTH[t];
		localparam int unsigned  CW = ACCU_WIDTH[t];
		localparam bit  BC = BROADCAST[t];
		localparam bit  AS = A_SIGNED[t];
		localparam int unsigned  ACTIVATION_ELEMENTS = (BC? 1 : P) * S;
		typedef logic signed [CW-1:0]  accu_t;

		// DUT
		logic  en;
		logic  last;
		logic  zero;
		logic [P*S-1:0][WW-1:0]  w;
		logic [ACTIVATION_ELEMENTS-1:0][AW-1:0]  a;
		uwire  vld;
		uwire [P-1:0][CW-1:0]  p;
		dotp_8sx9_dsp58 #(
			.ACTIVATION_BROADCASTING(BC),
			.PE(P), .SIMD(S),
			.ACTIVATION_WIDTH(AW), .WEIGHT_WIDTH(WW), .ACCU_WIDTH(CW),
			.SIGNED_ACTIVATIONS(AS),
			.SEGMENTLEN(SEGMENTLEN[t]),
			.FORCE_BEHAVIORAL(BEHAVIORAL[t])
		) dut (
			.clk, .rst, .en,
			.last, .zero, .w, .a,
			.vld, .p
		);

		// Input Feed
		accu_t [P-1:0]  Q[$];
		int unsigned  Checks = 0;
		initial begin
			en = 0;
			last = 'x;
			zero = 'x;
			w = 'x;
			a = 'x;
			@(posedge clk iff !rst);

			repeat(ROUNDS) begin
				automatic accu_t [P-1:0]  pp = '{ default: '0 };
				do begin
					en <= 0;
					last <= 'x;
					zero <= 'x;
					w <= 'x;
					a <= 'x;
					if($urandom()%31 != 0) begin
						en <= 1;
						if($urandom()%19 == 0)  zero <= 1;
						else begin
							automatic logic [P*S-1:0][WW-1:0]  ww;
							automatic logic [ACTIVATION_ELEMENTS-1:0][AW-1:0]  aa;
							void'(std::randomize(ww, aa));
							for(int unsigned  pe = 0; pe < P; pe++) begin
								for(int unsigned  s = 0; s < S; s++) begin
									automatic logic [AW-1:0]  av = aa[BC? s : pe*S + s];
									pp[pe] += $signed(ww[pe*S + s]) * $signed({AS && av[AW-1], av});
								end
							end
							zero <= 0;
							w <= ww;
							a <= aa;
						end
						last <= $urandom() % 137 == 0;
					end
					@(posedge clk);
				end
				while(!en || !last);
				Q.push_back(pp);
			end
			en <= 1;
			last <=  0;
			zero <= 'x;
			w <= 'x;
			a <= 'x;
			repeat(20) @(posedge clk);

			if(Q.size != 0) begin
				$error("Test #%0d: Missing %0d outputs.", t, Q.size);
				Errors++;
			end
			if(Checks != ROUNDS) begin
				$error("Test #%0d: Unexpected number of checks: %0d instead of %0d.", t, Checks, ROUNDS);
				Errors++;
			end
			TotalChecks += Checks;
			done[t] = 1;
		end

		// Output Checker
		initial forever begin
			@(posedge clk);
			if(!rst && en && vld) begin
				if(Q.size == 0) begin
					$error("Test #%0d: Spurious output.", t);
					Errors++;
				end
				else begin
					automatic accu_t [P-1:0]  exp = Q.pop_front();
					if(p !== exp) begin
						$error("Test #%0d: Output mismatch %0p instead of %0p.", t, p, exp);
						Errors++;
					end
				end
				Checks++;
			end
		end

	end : genTests

`default_nettype wire
endmodule : dotp_8sx9_dsp58_tb
