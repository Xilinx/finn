/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Equivalence testbench of dotp_axi against mvu_vvu_axi.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @details
 *	Runs mvu_vvu_axi (finn-rtllib/mvu) and dotp_mvu_axi, the composition of
 *	dotp_axi with the same activation replay and output reordering, side by
 *	side on the configurations of FINN's mvu_axi_tb (T0-T20) and vvu_axi_tb
 *	plus pumped ones. Both receive the same data, each through its own
 *	stream drivers, and both outputs are checked against a reference model
 *	that avoids accumulator overflows.
 *	 - Random mode: random gaps on the inputs, random output backpressure.
 *	 - Full-rate mode: no gaps and no backpressure. The cycle of every
 *	   output beat is recorded for both. TH = 1 must be cycle-identical.
 *	   TH > 1 must be cycle-identical in the first frame and must not finish
 *	   later: mvu_vvu_axi drains its pipeline after every frame and blocks
 *	   the inputs meanwhile, dotp_axi flushes on the zeros between tiles
 *	   without blocking.
 *	Prints a CYCLES line per configuration and a final RESULT line.
 *
 *	The configurations are plain arrays: xsim mis-evaluates runtime member
 *	selects of struct localparam arrays.
 ***************************************************************************/

module dotp_mvu_tb;
`default_nettype none

	localparam int unsigned  ROUNDS = 12;

	//  0-20: mvu_axi_tb T0-T20
	// 21-22: vvu_axi_tb (behavioral, segment length 1), a PE-parallel VVU
	// 23-25: pumped dense and VVU
	localparam int unsigned  TEST_COUNT = 26;
	localparam bit           IS_MVU [TEST_COUNT] = '{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  0, 0,  1, 1, 0 };
	localparam int unsigned  VERSION[TEST_COUNT] = '{ 2, 2, 2, 2, 2, 2, 2, 2, 1, 1,  3, 3, 3, 3, 3, 3, 2, 2, 2, 3, 3,  3, 3,  2, 3, 3 };
	localparam int unsigned  MH     [TEST_COUNT] = '{ 4, 4, 4, 4, 4, 6, 4, 4, 4, 4, 16, 4,16, 6, 4, 6, 4, 8,18,16, 4,  4, 8,  6, 4, 8 };
	localparam int unsigned  MW     [TEST_COUNT] = '{ 4, 4, 2, 2, 4, 3, 2, 2, 2, 4, 48, 2,48, 3, 2, 3, 2, 8,32,16,18, 25, 9,  8,10, 9 };
	localparam int unsigned  PE     [TEST_COUNT] = '{ 2, 1, 2, 1, 2, 2, 2, 2, 2, 2,  4, 2, 4, 2, 2, 2, 2, 2, 3, 4, 2,  1, 4,  3, 2, 4 };
	localparam int unsigned  SIMD   [TEST_COUNT] = '{ 2, 1, 1, 1, 2, 1, 1, 1, 1, 2,  6, 1, 6, 1, 1, 1, 2, 2, 1,16,18,  1, 3,  4, 5, 3 };
	localparam int unsigned  WW     [TEST_COUNT] = '{ 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,  8, 8, 8, 4, 8, 8, 4, 4, 4, 8, 8,  4, 4,  4, 8, 4 };
	localparam int unsigned  AW     [TEST_COUNT] = '{ 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,  8, 8, 8, 4, 8, 8, 4, 4, 4, 8, 8,  4, 6,  4, 8, 4 };
	localparam int unsigned  ACCU   [TEST_COUNT] = '{16,16,16,16,16,16,16,16,16,16, 24,24,24,16,24,24,16,16,16,24,24, 13,20, 18,24,16 };
	localparam bit           SA     [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,  0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,  1, 0,  1, 0, 1 };
	localparam bit           NW     [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0,  0, 0, 0 };
	localparam int unsigned  TH     [TEST_COUNT] = '{ 1, 1, 2, 2, 2, 3, 2, 2, 2, 1,  1, 2, 2, 3, 2, 3, 2, 2, 3, 1, 1,  1, 1,  1, 1, 1 };
	localparam int unsigned  WSIMD  [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,  0, 0,  0, 0, 0 };
	localparam int unsigned  SEGLEN [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 0,  0, 0, 0 };
	localparam bit           BEHAV  [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 0,  0, 0, 0 };
	localparam bit           PUMPED [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0,  1, 1, 1 };

	//-----------------------------------------------------------------------
	// Global Control
	logic  clk = 0;
	always #5ns clk = !clk;
	// rising edges aligned with clk as from a clocking wizard
	logic  clk2x = 1;
	always #2.5ns clk2x = !clk2x;
	logic  rst = 1;
	initial begin
		repeat(16) @(posedge clk);
		rst <= 0;
	end
	int unsigned  Cycle = 0;
	always_ff @(posedge clk)  Cycle <= Cycle + 1;

	int unsigned  Errors = 0;
	int unsigned  TotalChecks = 0;
	bit [TEST_COUNT-1:0][1:0]  done = '0;
	always_comb begin
		if(&done) begin
			if(Errors == 0)  $display("RESULT PASS checks=%0d", TotalChecks);
			else             $display("RESULT FAIL errors=%0d", Errors);
			$finish;
		end
	end
	initial begin
		#5ms;
		$error("Timeout with tests done: %b", done);
		$display("RESULT FAIL timeout");
		$finish;
	end

	//-----------------------------------------------------------------------
	// Test Instantiation: configuration t in mode m (0: random, 1: full rate)
	for(genvar  t = 0; t < TEST_COUNT; t++) begin : genTests
		localparam bit  MVU = IS_MVU[t];
		localparam int unsigned  P   = PE[t];
		localparam int unsigned  S   = SIMD[t];
		localparam int unsigned  T   = TH[t];
		localparam int unsigned  SF  = MW[t] / S;
		localparam int unsigned  NF  = MH[t] / P;
		localparam int unsigned  WS  = (T > 1) && (WSIMD[t] > 0)? WSIMD[t] : P*S;
		localparam int unsigned  NWB = (T > 1)? P*S/WS : 1;
		localparam int unsigned  WWD = WW[t];
		localparam int unsigned  AWD = AW[t];
		localparam int unsigned  CW  = ACCU[t];
		localparam int unsigned  IN_W  = (MVU? 1 : P) * S * AWD;
		localparam int unsigned  WS_W  = WS * WWD;
		localparam int unsigned  OUT_W = P * CW;
		// activation rows: the TH vectors of a tile (MVU) or the channels (VVU)
		localparam int unsigned  ROWS = MVU? T : MH[t];
		localparam int unsigned  OUT_BEATS = ROUNDS * (MVU? T*NF : NF);
		localparam longint  ACC_MAX =  (longint'(1) << (CW-1)) - 1;
		localparam longint  ACC_MIN = -(longint'(1) << (CW-1));

		function automatic longint aval(input logic [AWD-1:0]  v);
			return  SA[t]? longint'($signed(v)) : longint'(v);
		endfunction : aval

		// Stimulus and reference as beat queues
		logic [IN_W -1:0]  AQ[$];
		logic [WS_W -1:0]  WQ[$];
		logic [OUT_W-1:0]  OQ[$];
		initial begin
			repeat(ROUNDS) begin
				automatic logic [AWD-1:0]  act[ROWS][MW[t]];
				automatic logic [WWD-1:0]  wgt[MH[t]][MW[t]];
				automatic longint  acc[ROWS][MH[t]];
				foreach(act[r, k])  act[r][k] = $urandom();
				foreach(wgt[h, k])  wgt[h][k] = $urandom();
				foreach(acc[r, h])  acc[r][h] = 0;

				// weights corrected for narrowness and against overflows
				for(int unsigned  h = 0; h < MH[t]; h++) begin
					for(int unsigned  k = 0; k < MW[t]; k++) begin
						automatic longint  p0[ROWS];
						automatic bit  ovf = 0;
						if(NW[t] && (wgt[h][k] == {1'b1, {(WWD-1){1'b0}}}))  wgt[h][k]++;
						for(int unsigned  r = 0; r < ROWS; r++) begin
							if(MVU || (r == h)) begin
								p0[r] = acc[r][h] + longint'($signed(wgt[h][k])) * aval(act[r][k]);
								ovf |= (p0[r] < ACC_MIN) || (ACC_MAX < p0[r]);
							end
						end
						if(ovf)  wgt[h][k] = 0;
						else begin
							for(int unsigned  r = 0; r < ROWS; r++) begin
								if(MVU || (r == h))  acc[r][h] = p0[r];
							end
						end
					end
				end

				// Activation beats
				if(MVU) begin
					for(int unsigned  v = 0; v < T; v++) begin
						for(int unsigned  sf = 0; sf < SF; sf++) begin
							automatic logic [S-1:0][AWD-1:0]  beat;
							for(int unsigned  s = 0; s < S; s++)  beat[s] = act[v][sf*S + s];
							AQ.push_back(beat);
						end
					end
				end
				else begin
					for(int unsigned  nf = 0; nf < NF; nf++) begin
						for(int unsigned  sf = 0; sf < SF; sf++) begin
							automatic logic [S-1:0][P-1:0][AWD-1:0]  beat;
							for(int unsigned  s = 0; s < S; s++) begin
								for(int unsigned  pe = 0; pe < P; pe++)  beat[s][pe] = act[nf*P + pe][sf*S + s];
							end
							AQ.push_back(beat);
						end
					end
				end

				// Weight beats: tiles in (nf, sf) order, NWB beats of WS weights each
				for(int unsigned  nf = 0; nf < NF; nf++) begin
					for(int unsigned  sf = 0; sf < SF; sf++) begin
						automatic logic [P-1:0][S-1:0][WWD-1:0]  tile;
						automatic logic [P*S*WWD-1:0]  flat;
						for(int unsigned  pe = 0; pe < P; pe++) begin
							for(int unsigned  s = 0; s < S; s++)  tile[pe][s] = wgt[nf*P + pe][sf*S + s];
						end
						flat = tile;
						for(int unsigned  k = 0; k < NWB; k++)  WQ.push_back(flat[k*WS_W +: WS_W]);
					end
				end

				// Output beats in FINN's layout (vector-major for TH > 1)
				for(int unsigned  v = 0; v < (MVU? T : 1); v++) begin
					for(int unsigned  nf = 0; nf < NF; nf++) begin
						automatic logic [P-1:0][CW-1:0]  beat;
						for(int unsigned  pe = 0; pe < P; pe++)  beat[pe] = acc[MVU? v : nf*P + pe][nf*P + pe];
						OQ.push_back(beat);
					end
				end
			end
		end

		for(genvar  m = 0; m < 2; m++) begin : genModes
			localparam bit  FULL = m;

			// Output beat cycles of both DUTs (0: mvu_vvu_axi, 1: dotp_mvu_axi)
			int unsigned  OCycle[2][$];
			bit [1:0]  ddone = '0;

			for(genvar  d = 0; d < 2; d++) begin : genDuts
				localparam int unsigned  WS_W_BA  = (WS_W  + 7)/8 * 8;
				localparam int unsigned  IN_W_BA  = (IN_W  + 7)/8 * 8;
				localparam int unsigned  OUT_W_BA = (OUT_W + 7)/8 * 8;
				logic [WS_W_BA-1:0]  wdat;
				logic  wvld;
				uwire  wrdy;
				logic [IN_W_BA-1:0]  idat;
				logic  ivld;
				uwire  irdy;
				uwire [OUT_W_BA-1:0]  odat;
				uwire  ovld;
				logic  ordy;

				if(d == 0) begin : genRef
					mvu_vvu_axi #(
						.IS_MVU(MVU), .VERSION(VERSION[t]),
						.MW(MW[t]), .MH(MH[t]), .PE(P), .SIMD(S), .SEGMENTLEN(SEGLEN[t]),
						.ACTIVATION_WIDTH(AWD), .WEIGHT_WIDTH(WWD), .ACCU_WIDTH(CW),
						.NARROW_WEIGHTS(NW[t]), .SIGNED_ACTIVATIONS(SA[t]),
						.TH(T), .WSIMD(WS),
						.PUMPED_COMPUTE(PUMPED[t]), .FORCE_BEHAVIORAL(BEHAV[t])
					) dut (
						.ap_clk(clk), .ap_clk2x(clk2x), .ap_rst_n(!rst),
						.s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
						.s_axis_input_tdata  (idat), .s_axis_input_tvalid  (ivld), .s_axis_input_tready  (irdy),
						.m_axis_output_tdata (odat), .m_axis_output_tvalid (ovld), .m_axis_output_tready (ordy)
					);
				end : genRef
				else begin : genNew
					dotp_mvu_axi #(
						.IS_MVU(MVU), .VERSION(VERSION[t]),
						.MW(MW[t]), .MH(MH[t]), .PE(P), .SIMD(S), .SEGMENTLEN(SEGLEN[t]),
						.ACTIVATION_WIDTH(AWD), .WEIGHT_WIDTH(WWD), .ACCU_WIDTH(CW),
						.NARROW_WEIGHTS(NW[t]), .SIGNED_ACTIVATIONS(SA[t]),
						.TH(T), .WSIMD(WS),
						.PUMPED_COMPUTE(PUMPED[t]), .FORCE_BEHAVIORAL(BEHAV[t])
					) dut (
						.ap_clk(clk), .ap_clk2x(clk2x), .ap_rst_n(!rst),
						.s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
						.s_axis_input_tdata  (idat), .s_axis_input_tvalid  (ivld), .s_axis_input_tready  (irdy),
						.m_axis_output_tdata (odat), .m_axis_output_tvalid (ovld), .m_axis_output_tready (ordy)
					);
				end : genNew

				// Activation Feed
				initial begin
					idat = 'x; ivld = 0;
					@(posedge clk iff !rst);
					#1ps;
					for(int unsigned  i = 0; i < AQ.size; i++) begin
						if(!FULL)  while($urandom()%19 == 0) @(posedge clk);
						idat <= AQ[i]; ivld <= 1;
						@(posedge clk iff irdy);
						idat <= 'x; ivld <= 0;
					end
				end

				// Weight Feed
				initial begin
					wdat = 'x; wvld = 0;
					@(posedge clk iff !rst);
					#1ps;
					for(int unsigned  i = 0; i < WQ.size; i++) begin
						if(!FULL)  while($urandom()%23 == 0) @(posedge clk);
						wdat <= WQ[i]; wvld <= 1;
						@(posedge clk iff wrdy);
						wdat <= 'x; wvld <= 0;
					end
				end

				// Output Checker
				initial begin
					automatic int unsigned  n = 0;
					ordy = FULL;
					@(posedge clk iff !rst);
					while(n < OUT_BEATS) begin
						if(!FULL) begin
							// No sustained backpressure: the output queue of mvu_vvu_axi
							// overflows under it for single-beat accumulations, see
							// dotp_axi and dotp_axi_tb.
							while(($urandom() % 59) == 0) @(posedge clk);
							ordy <= 1;
						end
						@(posedge clk iff ovld);
						if(!FULL)  ordy <= 0;
						begin
							automatic logic [OUT_W-1:0]  got = odat[OUT_W-1:0];
							automatic logic [OUT_W-1:0]  exp = OQ[n];
							if(got !== exp) begin
								$error("Test #%0d.%0d DUT %0d: Output #%0d mismatch %h instead of %h.", t, m, d, n, got, exp);
								Errors++;
							end
						end
						OCycle[d].push_back(Cycle);
						n++;
					end
					repeat(50) @(posedge clk);
					if(ovld) begin
						$error("Test #%0d.%0d DUT %0d: Spurious output.", t, m, d);
						Errors++;
					end
					TotalChecks += n;
					ddone[d] = 1;
				end
			end : genDuts

			// Cycle comparison at full rate
			initial begin
				wait(&ddone);
				if(FULL) begin
					automatic int unsigned  equal = 0;
					automatic int unsigned  equal_first = 0;	// within the first frame
					foreach(OCycle[0][i]) begin
						equal += OCycle[0][i] == OCycle[1][i];
						if(i < OUT_BEATS/ROUNDS)  equal_first += OCycle[0][i] == OCycle[1][i];
					end
					$display(
						"CYCLES t=%0d th=%0d first=%0d/%0d last=%0d/%0d equal=%0d/%0d",
						t, T, OCycle[0][0], OCycle[1][0], OCycle[0][$], OCycle[1][$], equal, OUT_BEATS
					);
					if(T == 1? equal != OUT_BEATS : (equal_first != OUT_BEATS/ROUNDS) || (OCycle[1][$] > OCycle[0][$])) begin
						$error("Test #%0d: Output timing differs from mvu_vvu_axi.", t);
						Errors++;
					end
				end
				done[t][m] = 1;
			end
		end : genModes

	end : genTests

`default_nettype wire
endmodule : dotp_mvu_tb
