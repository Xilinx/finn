/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Testbench for the dot-product AXI-Stream wrapper dotp_axi.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @author	Nikolaos Kavvadias <nikolaos.kavvadias@amd.com>
 * @details
 *	Untiled configurations: dense (broadcast activations), per-channel
 *	(VVU) and pixel lanes, on all DSP generations, with fixed or random
 *	accumulation lengths (tlast) and pumped compute. Tiled configurations
 *	(TH > 1) feed one weight tile in WSIMD-wide beats per step of TH
 *	activation vectors. Random gaps on all streams and random output
 *	backpressure. The geometries of the former FINN MVU and VVU testbenches
 *	(T0-T20 and the VVU cases) are included with SF = MW/SIMD steps per dot
 *	product; their NF replay and output reordering belong to the producer
 *	and consumer of the streams (the DotProd composition, dotprod.sv).
 *	Prints a final RESULT line.
 *
 *	The configurations are plain arrays: xsim mis-evaluates runtime member
 *	selects of struct localparam arrays.
 ***************************************************************************/

module dotp_axi_tb;
`default_nettype none

	localparam bit  FORCE_BEHAVIORAL = 0;
	localparam int unsigned  ROUNDS = 217;

	//-----------------------------------------------------------------------
	// Untiled Configurations
	//  0- 8: FinnLib dense, random lengths
	//  9-14: former MVU testbench T0, T1, T9, T10, T19, T20
	// 15-16: former VVU testbench 5x5 window, a PE-parallel VVU
	// 17-18: pumped dense
	// 19-28: pixel lanes (LANES > 1 or per channel off DSP58), INT8 sidestep, pumped
	localparam int unsigned  TEST_COUNT = 29;
	localparam int unsigned  U_VERSION[TEST_COUNT] = '{ 1, 1, 1, 2, 2, 3, 3, 3, 3,  2, 2, 1, 3, 3, 3,  3, 3,  2, 3,  1, 2, 3, 2, 3, 3, 1, 2, 3, 1 };
	localparam int unsigned  U_PE     [TEST_COUNT] = '{ 4, 7, 6, 2, 8, 3,10, 3, 2,  2, 1, 2, 4, 4, 2,  1, 4,  3, 2,  2, 3, 2, 1, 2, 2, 1, 2, 2, 3 };
	localparam int unsigned  U_SIMD   [TEST_COUNT] = '{ 3, 5, 4, 2, 4, 2, 5, 1,10,  2, 1, 2, 6,16,18,  1, 3,  4, 5,  1, 3, 2, 9, 9, 3, 1, 4, 5, 2 };
	localparam int unsigned  U_LANES  [TEST_COUNT] = '{ 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1,  1, 1,  1, 1,  3, 4, 5, 2, 2, 4, 1, 3, 2, 7 };
	localparam int unsigned  U_WW     [TEST_COUNT] = '{ 4, 4, 3,15, 4, 2, 2, 2, 7,  4, 4, 4, 8, 8, 8,  4, 4,  4, 8,  4, 4, 4, 8, 8, 4, 4, 4, 8, 3 };
	localparam int unsigned  U_AW     [TEST_COUNT] = '{ 4, 3, 5,10, 4, 4, 2,20, 8,  4, 4, 4, 8, 8, 8,  4, 6,  4, 8,  4, 4, 4, 8, 8, 4, 4, 4, 8, 2 };
	localparam int unsigned  U_ACCU   [TEST_COUNT] = '{16,15, 8,40,18,17,17,25,23, 16,16,16,24,24,24, 13,20, 18,24, 16,18,16,24,24,16,15,18,24,10 };
	localparam bit           U_SA     [TEST_COUNT] = '{ 0, 1, 0, 1, 0, 1, 1, 0, 0,  0, 0, 0, 0, 0, 0,  1, 0,  1, 0,  0, 0, 1, 0, 0, 0, 1, 0, 1, 0 };
	localparam bit           U_NW     [TEST_COUNT] = '{ 1, 0, 0, 0, 0, 1, 1, 1, 0,  0, 0, 0, 0, 0, 0,  0, 0,  0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	localparam bit           U_BC     [TEST_COUNT] = '{ 1, 1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1,  0, 0,  1, 1,  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	localparam int unsigned  U_SF     [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0,  2, 4, 2, 8, 1, 1, 25, 3,  0, 0,  9, 0, 0, 3, 0, 5, 9, 0, 0, 0 };
	localparam bit           U_PUMPED [TEST_COUNT] = '{ 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0,  0, 0,  1, 1,  0, 0, 0, 0, 0, 0, 0, 1, 1, 0 };

	//-----------------------------------------------------------------------
	// Tiled Configurations (TH > 1)
	//  0- 5: FinnLib, random lengths
	//  6-20: former MVU testbench T2-T8, T11-T18
	localparam int unsigned  TILED_COUNT = 21;
	localparam int unsigned  T_VERSION[TILED_COUNT] = '{ 2, 2, 1, 3, 3, 2,  2, 2, 2, 2, 2, 2, 1, 3, 3, 3, 3, 3, 2, 2, 2 };
	localparam int unsigned  T_PE     [TILED_COUNT] = '{ 3, 4, 2, 3, 2, 5,  2, 1, 2, 2, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 3 };
	localparam int unsigned  T_SIMD   [TILED_COUNT] = '{ 1, 4, 3, 6, 4, 2,  1, 1, 2, 1, 1, 1, 1, 1, 6, 1, 1, 1, 2, 2, 1 };
	localparam int unsigned  T_WW     [TILED_COUNT] = '{ 4, 4, 4, 8, 6, 8,  4, 4, 4, 4, 4, 4, 4, 8, 8, 4, 8, 8, 4, 4, 4 };
	localparam int unsigned  T_AW     [TILED_COUNT] = '{ 4, 4, 3, 8, 9, 8,  4, 4, 4, 4, 4, 4, 4, 8, 8, 4, 8, 8, 4, 4, 4 };
	localparam int unsigned  T_ACCU   [TILED_COUNT] = '{20,22,20,24,26,26, 16,16,16,16,16,16,16,24,24,16,24,24,16,16,16 };
	localparam bit           T_SA     [TILED_COUNT] = '{ 0, 1, 0, 1, 1, 0,  0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 };
	localparam bit           T_NW     [TILED_COUNT] = '{ 0, 0, 1, 0, 1, 0,  0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
	localparam int unsigned  T_TH     [TILED_COUNT] = '{ 3, 2, 4, 2, 3, 2,  2, 2, 2, 3, 2, 2, 2, 2, 2, 3, 2, 3, 2, 2, 3 };
	localparam int unsigned  T_WSIMD  [TILED_COUNT] = '{ 1, 8, 6, 9, 4,10,  2, 1, 4, 2, 2, 2, 2, 2,24, 2, 2, 2, 4, 4, 1 };
	localparam int unsigned  T_SF     [TILED_COUNT] = '{ 0, 0, 0, 0, 0, 0,  2, 2, 2, 3, 2, 2, 2, 2, 8, 3, 2, 3, 1, 4,32 };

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

	int unsigned  Errors = 0;
	int unsigned  TotalChecks = 0;
	bit [TEST_COUNT -1:0]  done  = '0;
	bit [TILED_COUNT-1:0]  tdone = '0;
	always_comb begin
		if(&done && &tdone) begin
			if(Errors == 0)  $display("RESULT PASS checks=%0d", TotalChecks);
			else             $display("RESULT FAIL errors=%0d", Errors);
			$finish;
		end
	end

	//-----------------------------------------------------------------------
	// Untiled Test Instantiation
	for(genvar  t = 0; t < TEST_COUNT; t++) begin : genTests
		localparam int unsigned  PE   = U_PE[t];
		localparam int unsigned  SIMD = U_SIMD[t];
		localparam int unsigned  L    = U_LANES[t];
		localparam int unsigned  WW   = U_WW[t];
		localparam int unsigned  AW   = U_AW[t];
		localparam int unsigned  CW   = U_ACCU[t];
		localparam bit  SA = U_SA[t];
		localparam bit  NW = U_NW[t];
		localparam bit  BC = U_BC[t];
		localparam int unsigned  SF = U_SF[t];
		localparam int unsigned  ACT_ELEMENTS = BC? SIMD : L*SIMD*PE;
		localparam int unsigned  OUT_ROWS = BC? PE : L*PE;
		localparam longint  ACC_MAX =  (longint'(1) << (CW-1)) - 1;
		localparam longint  ACC_MIN = -(longint'(1) << (CW-1));

		function automatic longint aval(input logic [AW-1:0]  v);
			return  SA? longint'($signed(v)) : longint'(v);
		endfunction : aval

		// DUT
		localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = (PE*SIMD*WW + 7)/8 * 8;
		localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (ACT_ELEMENTS*AW + 7)/8 * 8;
		localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (OUT_ROWS*CW + 7)/8 * 8;
		logic [WEIGHT_STREAM_WIDTH_BA-1:0]  wdat;
		logic  wvld;
		uwire  wrdy;
		logic [INPUT_STREAM_WIDTH_BA-1:0]  idat;
		logic  ilst;
		logic  ivld;
		uwire  irdy;
		uwire [OUTPUT_STREAM_WIDTH_BA-1:0]  odat;
		uwire  ovld;
		logic  ordy;
		dotp_axi #(
			.VERSION(U_VERSION[t]),
			.ACTIVATION_BROADCASTING(BC),
			.PE(PE), .SIMD(SIMD), .LANES(L),
			.WEIGHT_WIDTH(WW), .ACTIVATION_WIDTH(AW), .ACCU_WIDTH(CW),
			.SIGNED_ACTIVATIONS(SA), .NARROW_WEIGHTS(NW),
			.PUMPED_COMPUTE(U_PUMPED[t]),
			.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
		) dut (
			.ap_clk(clk), .ap_clk2x(clk2x), .ap_rst_n(!rst),
			.s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
			.s_axis_input_tdata  (idat), .s_axis_input_tvalid  (ivld), .s_axis_input_tready  (irdy), .s_axis_input_tlast(ilst),
			.m_axis_output_tdata (odat), .m_axis_output_tvalid (ovld), .m_axis_output_tready (ordy)
		);

		// Input Feed
		longint  Q[$][OUT_ROWS];
		int unsigned  Checks = 0;
		initial begin
			wdat = 'x; wvld = 0;
			idat = 'x; ivld = 0; ilst = 'x;
			@(posedge clk iff !rst);

			repeat(ROUNDS) begin
				// zeroed by a loop: xsim 2024.2 leaves an automatic longint array
				// sized by a generate-scope parameter uninitialized by '{ default: 0 }
				automatic longint  pp[OUT_ROWS];
				automatic bit  last = 0;
				automatic int unsigned  step = 0;
				for(int unsigned  r = 0; r < OUT_ROWS; r++)  pp[r] = 0;
				while(!last) begin
					automatic logic [PE-1:0][SIMD-1:0][WW-1:0]  ww;
					automatic logic [ACT_ELEMENTS-1:0][AW-1:0]  aa;
					while($urandom()%31 == 0) @(posedge clk);

					// Determine a valid Input Continuation
					void'(std::randomize(ww, aa));
					for(int unsigned  pe = 0; pe < PE; pe++) begin
						for(int unsigned  s = 0; s < SIMD; s++) begin
							automatic longint  p0[OUT_ROWS] = pp;
							automatic bit  ovf = 0;
							if(NW && (ww[pe][s] == {1'b1, {(WW-1){1'b0}}}))  ww[pe][s]++;
							for(int unsigned  l = 0; l < (BC? 1 : L); l++) begin
								// per channel: activations are ordered (lane, simd, pe)
								automatic int unsigned  r = BC? pe : l*PE + pe;
								automatic longint  a = aval(aa[BC? s : (l*SIMD + s)*PE + pe]);
								p0[r] += longint'($signed(ww[pe][s])) * a;
								ovf |= (p0[r] < ACC_MIN) || (ACC_MAX < p0[r]);
							end
							if(ovf)  ww[pe][s] = 0;
							else  pp = p0;
						end
					end
					step++;
					last = SF? step == SF : $urandom() % 137 == 0;

					// Feed
					wdat <= ww; wvld <= 1;
					idat <= aa; ivld <= 1; ilst <= last;
					@(posedge clk iff wrdy);
					wdat <= 'x; wvld <= 0;
					idat <= 'x; ivld <= 0; ilst <= 'x;
				end
				Q.push_back(pp);
			end
			repeat(100) @(posedge clk);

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
		initial begin
			ordy = 0;
			@(posedge clk iff !rst);

			forever begin
				// occasional bursts of backpressure fill the output queues
				if(($urandom() % 13) == 0)  repeat($urandom() % 32) @(posedge clk);
				while(($urandom() % 59) == 0) @(posedge clk);

				ordy <= 1;
				@(posedge clk iff ovld);
				ordy <= 0;

				if(Q.size == 0) begin
					$error("Test #%0d: Spurious output.", t);
					Errors++;
				end
				else begin
					automatic longint  exp[OUT_ROWS] = Q.pop_front();
					for(int unsigned  r = 0; r < OUT_ROWS; r++) begin
						automatic longint  p = longint'($signed(odat[r*CW +: CW]));
						if(p != exp[r]) begin
							$error("Test #%0d: Output mismatch in row %0d: %0d instead of %0d.", t, r, p, exp[r]);
							Errors++;
						end
					end
				end
				Checks++;
			end
		end

	end : genTests

	//-----------------------------------------------------------------------
	// Tiled Test Instantiation: TH interleaved input vectors per weight tile
	for(genvar  t = 0; t < TILED_COUNT; t++) begin : genTiled
		localparam int unsigned  PE    = T_PE[t];
		localparam int unsigned  SIMD  = T_SIMD[t];
		localparam int unsigned  TH    = T_TH[t];
		localparam int unsigned  WSIMD = T_WSIMD[t];
		localparam int unsigned  NWB   = PE*SIMD/WSIMD;
		localparam int unsigned  WW    = T_WW[t];
		localparam int unsigned  AW    = T_AW[t];
		localparam int unsigned  CW    = T_ACCU[t];
		localparam bit  SA = T_SA[t];
		localparam bit  NW = T_NW[t];
		localparam int unsigned  MAX_SF = 6;
		typedef logic signed [CW-1:0]  accu_t;
		typedef logic [PE-1:0][SIMD-1:0][WW-1:0]  tile_t;

		// DUT
		localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = (WSIMD*WW + 7)/8 * 8;
		localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (SIMD*AW + 7)/8 * 8;
		localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (PE*CW + 7)/8 * 8;
		logic [WEIGHT_STREAM_WIDTH_BA-1:0]  wdat;
		logic  wvld;
		uwire  wrdy;
		logic [INPUT_STREAM_WIDTH_BA-1:0]  idat;
		logic  ilst;
		logic  ivld;
		uwire  irdy;
		uwire [OUTPUT_STREAM_WIDTH_BA-1:0]  odat;
		uwire  ovld;
		logic  ordy;
		dotp_axi #(
			.VERSION(T_VERSION[t]),
			.ACTIVATION_BROADCASTING(1),
			.PE(PE), .SIMD(SIMD),
			.WEIGHT_WIDTH(WW), .ACTIVATION_WIDTH(AW), .ACCU_WIDTH(CW),
			.SIGNED_ACTIVATIONS(SA), .NARROW_WEIGHTS(NW),
			.TH(TH), .WSIMD(WSIMD),
			.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
		) dut (
			.ap_clk(clk), .ap_clk2x(1'bx), .ap_rst_n(!rst),
			.s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
			.s_axis_input_tdata  (idat), .s_axis_input_tvalid  (ivld), .s_axis_input_tready  (irdy), .s_axis_input_tlast(ilst),
			.m_axis_output_tdata (odat), .m_axis_output_tvalid (ovld), .m_axis_output_tready (ordy)
		);

		// Stimulus and Reference: ROUNDS tiles, each of a random number of
		// steps with one weight tile and TH activation vectors per step
		tile_t  WQ[$];
		logic [SIMD*AW-1:0]  AQ[$];
		bit  LQ[$];
		accu_t [PE-1:0]  Q[$];
		int unsigned  Checks = 0;
		initial begin
			for(int unsigned  r = 0; r < ROUNDS; r++) begin
				automatic accu_t [TH-1:0][PE-1:0]  pp = '{ default: '0 };
				automatic int unsigned  sf = T_SF[t]? T_SF[t] : 1 + $urandom()%MAX_SF;
				for(int unsigned  s = 0; s < sf; s++) begin
					automatic tile_t  ww;
					void'(std::randomize(ww));
					if(NW) begin
						for(int unsigned  pe = 0; pe < PE; pe++) begin
							for(int unsigned  simd = 0; simd < SIMD; simd++) begin
								if(ww[pe][simd] == {1'b1, {(WW-1){1'b0}}})  ww[pe][simd]++;
							end
						end
					end
					WQ.push_back(ww);
					for(int unsigned  th = 0; th < TH; th++) begin
						automatic logic [SIMD-1:0][AW-1:0]  aa;
						void'(std::randomize(aa));
						AQ.push_back(aa);
						LQ.push_back(s == sf-1);
						for(int unsigned  pe = 0; pe < PE; pe++) begin
							for(int unsigned  simd = 0; simd < SIMD; simd++) begin
								pp[th][pe] += $signed(ww[pe][simd]) * $signed({SA && aa[simd][AW-1], aa[simd]});
							end
						end
					end
				end
				for(int unsigned  th = 0; th < TH; th++)  Q.push_back(pp[th]);
			end
		end

		// Weight Feed: NWB beats of WSIMD weights per tile, lowest first
		initial begin
			wdat = 'x; wvld = 0;
			@(posedge clk iff !rst);
			while(WQ.size > 0) begin
				automatic logic [$bits(tile_t)-1:0]  ww = WQ.pop_front();
				for(int unsigned  k = 0; k < NWB; k++) begin
					while($urandom()%23 == 0) @(posedge clk);
					wdat <= ww[k*WSIMD*WW +: WSIMD*WW];
					wvld <= 1;
					@(posedge clk iff wrdy);
					wdat <= 'x; wvld <= 0;
				end
			end
		end

		// Activation Feed
		initial begin
			idat = 'x; ivld = 0; ilst = 'x;
			@(posedge clk iff !rst);
			while(AQ.size > 0) begin
				automatic logic [SIMD*AW-1:0]  aa = AQ.pop_front();
				automatic bit  ll = LQ.pop_front();
				while($urandom()%31 == 0) @(posedge clk);
				idat <= aa; ilst <= ll; ivld <= 1;
				@(posedge clk iff irdy);
				idat <= 'x; ilst <= 'x; ivld <= 0;
			end
			repeat(200) @(posedge clk);

			if(Q.size != 0) begin
				$error("Tiled test #%0d: Missing %0d outputs.", t, Q.size);
				Errors++;
			end
			if(Checks != ROUNDS*TH) begin
				$error("Tiled test #%0d: Unexpected number of checks: %0d instead of %0d.", t, Checks, ROUNDS*TH);
				Errors++;
			end
			TotalChecks += Checks;
			tdone[t] = 1;
		end

		// Output Checker
		initial begin
			ordy = 0;
			@(posedge clk iff !rst);

			forever begin
				automatic accu_t [PE-1:0]  p;

				// occasional bursts of backpressure fill the output queues
				if(($urandom() % 13) == 0)  repeat($urandom() % 32) @(posedge clk);
				while(($urandom() % 59) == 0) @(posedge clk);

				ordy <= 1;
				@(posedge clk iff ovld);
				ordy <= 0;

				p = odat[PE*CW-1:0];
				if(Q.size == 0) begin
					$error("Tiled test #%0d: Spurious output.", t);
					Errors++;
				end
				else begin
					automatic accu_t [PE-1:0]  exp = Q.pop_front();
					if(p !== exp) begin
						$error("Tiled test #%0d: Output mismatch %0p instead of %0p.", t, p, exp);
						Errors++;
					end
				end
				Checks++;
			end
		end

	end : genTiled

`default_nettype wire
endmodule : dotp_axi_tb
