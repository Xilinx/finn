/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Self-checking testbench of delay.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  Drives every configuration (depth and storage style) with random steps,
 *  in bursts and with gaps, and compares against a reference queue: after
 *  the k-th step, odat must equal the input of step k-DEPTH+1, and it must
 *  not change between steps. Also checks a chain of two delays against one
 *  of the summed depth and the passthrough of DEPTH = 0.
 *****************************************************************************/

module delay_tb;

	localparam int unsigned  W = 12;
	localparam int unsigned  STEPS = 3000;

	// Plain arrays: xsim 2024.2 misreads struct and string localparam arrays
	// at runtime (elaboration is fine), which made the checks vacuous.
	localparam int unsigned  N_CFG = 17;
	localparam int unsigned  DEPTHS[N_CFG] = '{
		1, 2, 3, 17, 33, 34, 257, 258, 600,
		5, 64, 100,
		4, 5, 37, 1000,
		40
	};
	localparam string  STYLES[N_CFG] = '{
		"auto", "auto", "auto", "auto", "auto", "auto", "auto", "auto", "auto",
		"distributed", "distributed", "distributed",
		"block", "block", "block", "block",
		"shift"
	};

	logic  clk = 0;
	always #5ns clk = !clk;
	logic  rst = 1;

	logic  step;
	logic [W-1:0]  idat;
	uwire [W-1:0]  odat[N_CFG];

	for(genvar  i = 0; i < N_CFG; i++) begin : genDut
		delay_line #(.DEPTH(DEPTHS[i]), .DATA_WIDTH(W), .RAM_STYLE(STYLES[i])) dut (
			.clk, .rst, .step, .idat, .odat(odat[i])
		);
	end : genDut

	// passthrough
	uwire [W-1:0]  odat0;
	delay_line #(.DEPTH(0), .DATA_WIDTH(W)) dut0 (.clk, .rst, .step, .idat, .odat(odat0));

	// a chain of 3 + 37 (block) against one of depth 40 (shift, DEPTHS[16])
	uwire [W-1:0]  chain_mid;
	uwire [W-1:0]  chain_out;
	delay_line #(.DEPTH(3), .DATA_WIDTH(W)) chain0 (.clk, .rst, .step, .idat, .odat(chain_mid));
	delay_line #(.DEPTH(37), .DATA_WIDTH(W), .RAM_STYLE("block")) chain1 (.clk, .rst, .step, .idat(chain_mid), .odat(chain_out));

	initial begin
		automatic logic [W-1:0]  hist[$];	// inputs of all steps, oldest first
		automatic logic [W-1:0]  prev[N_CFG];
		automatic int unsigned  errors = 0;
		automatic int unsigned  checks = 0;
		automatic int unsigned  k = 0;

		step = 0;
		idat = 'x;
		repeat(4) @(posedge clk);
		rst <= 0;
		@(posedge clk);

		while(k < STEPS) begin
			// bursts of steps and gaps of random lengths
			automatic int unsigned  burst = $urandom_range(1, 12);
			automatic int unsigned  gap = $urandom_range(0, 3);
			repeat(burst) begin
				step <= 1;
				idat <= $urandom;
				@(posedge clk);
				#1ps;
				hist.push_back(idat);	// the value taken at this step
				k++;
				foreach(DEPTHS[i]) begin
					if(k >= DEPTHS[i]) begin
						automatic logic [W-1:0]  exp = hist[k - DEPTHS[i]];
						checks++;
						if(odat[i] !== exp) begin
							errors++;
							if(errors < 10)  $error("config %0d (DEPTH %0d) at step %0d: %h, expected %h", i, DEPTHS[i], k, odat[i], exp);
						end
					end
					prev[i] = odat[i];
				end
				if(odat0 !== idat) begin
					errors++;
					if(errors < 10)  $error("DEPTH 0 at step %0d: %h, expected %h", k, odat0, idat);
				end
				if(k >= 40 && chain_out !== odat[16]) begin
					errors++;
					if(errors < 10)  $error("chain 3+37 at step %0d: %h, expected %h", k, chain_out, odat[16]);
				end
			end
			step <= 0;
			idat <= 'x;
			repeat(gap) begin
				@(posedge clk);
				#1ps;
				foreach(DEPTHS[i])
					if(odat[i] !== prev[i]) begin
						errors++;
						if(errors < 10)  $error("config %0d (DEPTH %0d) changed without a step", i, DEPTHS[i]);
					end
			end
		end

		if(errors == 0)  $display("DELAY_TB PASS: %0d configurations, %0d steps, %0d output checks", N_CFG + 2, STEPS, checks);
		else             $display("DELAY_TB FAIL: %0d errors", errors);
		$finish;
	end

endmodule : delay_tb
