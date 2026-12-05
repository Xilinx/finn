/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Testbench for the lane-sliced dot-product core dotp.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @author	Nikolaos Kavvadias <nikolaos.kavvadias@amd.com>
 * @details
 *	Runs dense configurations (signed weights packed, activations broadcast)
 *	and pixel-lane configurations (signed or unsigned activations packed,
 *	signed weights broadcast) side by side, each with random enable gaps,
 *	zeroed cycles and accumulation lengths, against a reference model that
 *	avoids accumulator overflows. Prints a final RESULT line.
 *
 *	The configurations are plain arrays: xsim mis-evaluates runtime member
 *	selects of struct localparam arrays.
 ***************************************************************************/

module dotp_tb;
`default_nettype none

	localparam bit  FORCE_BEHAVIORAL = 0;
	localparam int unsigned  ROUNDS = 217;

	localparam int unsigned  TEST_COUNT = 19;
	//                                                dense (FinnLib)                 | pixel lanes
	localparam int unsigned  VERSION   [TEST_COUNT] = '{ 1, 1, 1,  2, 2, 3,  3,  3, 3,  1, 2, 3, 3, 2, 1, 2, 3, 1, 2 };
	localparam int unsigned  LANES     [TEST_COUNT] = '{ 4, 7, 6,  2, 8, 3, 10,  3, 2,  3, 4, 5, 2, 3, 7, 4, 1, 1, 6 };
	localparam int unsigned  SIMD      [TEST_COUNT] = '{ 3, 5, 4,  2, 4, 2,  5,  1,10,  1, 3, 2, 9, 4, 5, 2, 7, 1, 3 };
	localparam int unsigned  X_WIDTH   [TEST_COUNT] = '{ 4, 4, 3, 15, 4, 2,  2,  2, 7,  4, 4, 4, 8, 8, 2, 3, 6, 9, 5 };
	localparam int unsigned  Y_WIDTH   [TEST_COUNT] = '{ 4, 3, 5, 10, 4, 4,  2, 20, 8,  4, 4, 4, 8, 8, 3, 3, 4, 4, 5 };
	localparam int unsigned  ACCU_WIDTH[TEST_COUNT] = '{16,15, 8, 40,18,17, 17, 25,23, 16,18,16,24,22,10,10,16,15,17 };
	localparam bit           X_SIGNED  [TEST_COUNT] = '{ 1, 1, 1,  1, 1, 1,  1,  1, 1,  0, 0, 1, 0, 1, 0, 0, 1, 0, 0 };
	localparam bit           X_NARROW  [TEST_COUNT] = '{ 1, 0, 0,  0, 0, 1,  1,  1, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	localparam bit           Y_SIGNED  [TEST_COUNT] = '{ 0, 1, 0,  1, 0, 1,  1,  0, 0,  1, 1, 1, 1, 1, 1, 0, 1, 1, 1 };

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
		localparam int unsigned  L  = LANES[t];
		localparam int unsigned  S  = SIMD[t];
		localparam int unsigned  XW = X_WIDTH[t];
		localparam int unsigned  YW = Y_WIDTH[t];
		localparam int unsigned  AW = ACCU_WIDTH[t];
		localparam bit  XS = X_SIGNED[t];
		localparam bit  XN = X_NARROW[t];
		localparam bit  YS = Y_SIGNED[t];
		localparam longint  ACC_MAX =  (longint'(1) << (AW-1)) - 1;
		localparam longint  ACC_MIN = -(longint'(1) << (AW-1));

		function automatic longint xval(input logic [XW-1:0]  v);
			return  XS? longint'($signed(v)) : longint'(v);
		endfunction : xval
		function automatic longint yval(input logic [YW-1:0]  v);
			return  YS? longint'($signed(v)) : longint'(v);
		endfunction : yval

		// DUT
		logic  en;
		logic  last;
		logic  zero;
		logic [L-1:0][S-1:0][XW-1:0]  x;
		logic        [S-1:0][YW-1:0]  y;
		uwire  vld;
		uwire signed [L-1:0][AW-1:0]  p;
		dotp #(
			.VERSION(VERSION[t]),
			.LANES(L), .SIMD(S),
			.X_WIDTH(XW), .Y_WIDTH(YW), .ACCU_WIDTH(AW),
			.X_SIGNED(XS), .X_NARROW(XN), .Y_SIGNED(YS),
			.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
		) dut (
			.clk, .rst, .en,
			.last, .zero, .x, .y,
			.vld, .p
		);

		// Input Feed
		longint  Q[$][L];
		int unsigned  Checks = 0;
		initial begin
			en = 0;
			last = 'x;
			zero = 'x;
			x = 'x;
			y = 'x;
			@(posedge clk iff !rst);

			repeat(ROUNDS) begin
				// zeroed by a loop: xsim 2024.2 leaves an automatic longint array
				// sized by a generate-scope parameter uninitialized by '{ default: 0 }
				automatic longint  pp[L];
				for(int unsigned  l = 0; l < L; l++)  pp[l] = 0;
				do begin
					en <= 0;
					last <= 'x;
					zero <= 'x;
					x <= 'x;
					y <= 'x;
					if($urandom()%31 != 0) begin
						en <= 1;
						if($urandom()%19 == 0)  zero <= 1;
						else begin
							automatic logic [L-1:0][S-1:0][XW-1:0]  xx;
							automatic logic        [S-1:0][YW-1:0]  yy;
							void'(std::randomize(xx, yy));
							for(int unsigned  l = 0; l < L; l++) begin
								for(int unsigned  s = 0; s < S; s++) begin
									automatic longint  p0;
									if(XS && XN && (xx[l][s] == {1'b1, {(XW-1){1'b0}}}))  xx[l][s]++;
									p0 = pp[l] + xval(xx[l][s]) * yval(yy[s]);
									if((p0 < ACC_MIN) || (ACC_MAX < p0))  xx[l][s] = 0;
									else  pp[l] = p0;
								end
							end
							zero <= 0;
							x <= xx;
							y <= yy;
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
			x <= 'x;
			y <= 'x;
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
					automatic longint  exp[L] = Q.pop_front();
					for(int unsigned  l = 0; l < L; l++) begin
						if(longint'($signed(p[l])) != exp[l]) begin
							$error("Test #%0d: Output mismatch in lane %0d: %0d instead of %0d.", t, l, longint'($signed(p[l])), exp[l]);
							Errors++;
						end
					end
				end
				Checks++;
			end
		end

	end : genTests

`default_nettype wire
endmodule : dotp_tb
