/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Testbench for the pipelined multi-input adder dotp_add_multi.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @details
 *	Unsigned and range-bounded signed addends, trees shallower and deeper
 *	than the requested pipeline depth, with random enable gaps. Prints a
 *	final RESULT line. The compressor trees are selected through the
 *	generics of the testbench (xelab -generic_top), which needs the VHDL
 *	sources of finn-rtllib/arith and unisims_ver.
 ***************************************************************************/

module dotp_add_multi_tb #(
	bit  COMPRESSOR = 0,
	int unsigned  FAMILY = 1,	// COMPRESSOR: 0 = 7-series, 1 = Versal, 2 = UltraScale(+)
	string  CACHE = "",	// COMPRESSOR: schedule cache index, "" = compute
	bit  FORCE_BEHAVIORAL = 0	// COMPRESSOR: the plain sum instead of the trees
);
`default_nettype none

	localparam int unsigned  ROUNDS = 137;

	localparam int unsigned  TEST_COUNT = 7;
	localparam int unsigned  N         [TEST_COUNT] = '{    3,    5,  7,  1, 16,  4,  9 };
	localparam int unsigned  DEPTH     [TEST_COUNT] = '{    2,    3,  4,  3,  4,  2,  1 };
	localparam int unsigned  ARG_WIDTH [TEST_COUNT] = '{    8,   12,  6,  8,  4, 16,  2 };
	localparam int           ARG_LO    [TEST_COUNT] = '{    0, -100,  0,  0, -8,  0, -1 };
	localparam int           ARG_HI    [TEST_COUNT] = '{    0,  100,  0,  0,  7,  0,  1 };
	localparam bit           RESET_ZERO[TEST_COUNT] = '{    1,    1,  0,  1,  1,  1,  1 };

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
		localparam int unsigned  NN = N[t];
		localparam int unsigned  D  = DEPTH[t];
		localparam int unsigned  AW = ARG_WIDTH[t];
		localparam int  LO = ARG_LO[t];
		localparam int  HI = ARG_HI[t];
		localparam bit  SIGNED = LO < 0;
		localparam int unsigned  RANGE = ((LO == 0) && (HI == 0))? 1 << AW : HI - LO + 1;
		localparam int unsigned  SUM_WIDTH = dotp_pkg::sumwidth(NN, AW, LO, HI);
		typedef logic [AW-1:0]  arg_t;
		typedef logic [SUM_WIDTH-1:0]  sum_t;

		// DUT
		logic  en;
		arg_t  arg[NN];
		uwire sum_t  sum;
		dotp_add_multi #(
			.N(NN), .DEPTH(D),
			.ARG_WIDTH(AW), .ARG_LO(LO), .ARG_HI(HI),
			.RESET_ZERO(RESET_ZERO[t]),
			.COMPRESSOR(COMPRESSOR), .FAMILY(FAMILY), .CACHE(CACHE),
			.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
		) dut (
			.clk, .rst, .en,
			.arg, .sum
		);

		// Stimulus with a reference delay line of DEPTH enabled cycles
		sum_t  Q[D+1] = '{ default: 'x };
		int unsigned  Checks = 0;
		initial begin
			arg = '{ default: 'x };
			en  = 0;
			@(posedge clk iff !rst);

			repeat(ROUNDS) begin
				automatic arg_t  aa[NN];
				automatic sum_t  s = 0;

				while($urandom() % 7 == 0)  @(posedge clk);
				en <= 1;
				foreach(aa[i]) begin
					aa[i] = AW'(LO + int'($urandom() % RANGE));
					s += SIGNED? SUM_WIDTH'($signed(aa[i])) : SUM_WIDTH'(aa[i]);
				end
				Q <= { Q[1:D], s };

				arg <= aa;
				@(posedge clk);
				en <= 0;
			end

			repeat(D+1) begin
				while($urandom() % 11 == 0)  @(posedge clk);
				en <= 1;
				Q <= { Q[1:D], sum_t'('x) };
				@(posedge clk);
				en <= 0;
			end
			@(posedge clk);

			if(Checks != ROUNDS) begin
				$error("Test #%0d: Unexpected number of checks: %0d instead of %0d.", t, Checks, ROUNDS);
				Errors++;
			end
			TotalChecks += Checks;
			done[t] = 1;
		end

		// Checker
		initial forever begin
			@(posedge clk);
			if(en && (Q[0] !== 'x)) begin
				if(sum !== Q[0]) begin
					$error("Test #%0d: Output mismatch %0x instead of %0x.", t, sum, Q[0]);
					Errors++;
				end
				Checks++;
			end
		end

	end : genTests

`default_nettype wire
endmodule : dotp_add_multi_tb
