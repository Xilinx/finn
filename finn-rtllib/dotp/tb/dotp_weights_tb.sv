/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Composition testbench: a weight server feeding dotp_axi.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @details
 *	The weight server is the wrapper FINN generates from its template, with
 *	its contents (init file, input stream or external memory image) packed
 *	by finn.util.weight_layout. The testbench reads the logical weight
 *	matrix W[PHASES][ROWS][K] (w.dat) and checks every output of dotp_axi
 *	against its own matrix products of W with random activations, which
 *	it streams in the order the dot-product engine expects:
 *	 - per frame PASSES passes over the matrix, each of PHASES groups of
 *	   TH*LANES vectors, group g in phase g % PHASES;
 *	 - per group the NF neuron folds, each of SF beats ending in tlast, the
 *	   TH vectors of a tile interleaved (dense) or the LANES pixels of a
 *	   channel side by side in one beat (depthwise).
 *	A wrong tile order, element order or bit encoding of the server's
 *	contents thus shows as output mismatches.
 *
 *	Servers (SERVER):
 *	 0: memstream, init file init.dat (PUMPED: on ap_clk2x);
 *	 1: dynamic_load, input stream dyn.dat fed once per frame;
 *	 2: fetch_weights, external memory image ddr.dat behind an AXI memory
 *	    model with random latency and gaps, layer 1 of 2 requested per frame.
 *	Random gaps on the activations and output backpressure. Prints a final
 *	RESULT line.
 ***************************************************************************/

module dotp_weights_tb #(
	int unsigned  SERVER = 0,

	int unsigned  PHASES = 1,
	int unsigned  ROWS = 8,
	int unsigned  K = 12,
	bit  DEPTHWISE = 0,
	int unsigned  PE = 2,
	int unsigned  SIMD = 3,
	int unsigned  TH = 1,
	int unsigned  WSIMD = PE*SIMD,
	int unsigned  LANES = 1,
	int unsigned  WEIGHT_WIDTH = 4,
	int unsigned  VERSION = 2,

	int unsigned  PASSES = 2,
	int unsigned  FRAMES = 2,
	bit  PUMPED = 0,

	int unsigned  DYN_BEATS = 1,	// dynamic_load: input beats per frame
	int unsigned  DATA_BITS = 256,	// fetch_weights: bus width
	int unsigned  DDR_WORDS = 1	// fetch_weights: bus words of the image
);
`default_nettype none

	localparam int unsigned  ACTIVATION_WIDTH = 4;
	localparam int unsigned  ACCU_WIDTH = 24;

	localparam int unsigned  NF = ROWS / PE;
	localparam int unsigned  SF = K / SIMD;
	localparam int unsigned  GROUP = TH * LANES;
	localparam int unsigned  GROUPS = PASSES * PHASES;	// per frame
	localparam int unsigned  A_ROWS = DEPTHWISE? ROWS : 1;
	localparam int unsigned  ACT_ELEMS = DEPTHWISE? LANES*SIMD*PE : SIMD;
	localparam int unsigned  OUT_ROWS = DEPTHWISE? LANES*PE : PE;
	localparam int unsigned  OUT_BEATS = FRAMES * GROUPS * NF * (DEPTHWISE? 1 : TH);

	localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = ((TH > 1? WSIMD : PE*SIMD)*WEIGHT_WIDTH + 7)/8 * 8;
	localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (ACT_ELEMS*ACTIVATION_WIDTH + 7)/8 * 8;
	localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (OUT_ROWS*ACCU_WIDTH + 7)/8 * 8;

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

	// Logical weight matrix
	logic [WEIGHT_WIDTH-1:0]  Wm[PHASES*ROWS*K];
	initial $readmemh("w.dat", Wm);
	function automatic longint wval(input int unsigned  p, input int unsigned  r, input int unsigned  k);
		return  longint'($signed(Wm[(p*ROWS + r)*K + k]));
	endfunction : wval

	//-----------------------------------------------------------------------
	// Weight Server
	uwire [WEIGHT_STREAM_WIDTH_BA-1:0]  wdat;
	uwire  wvld;
	uwire  wrdy;
	if(SERVER == 0) begin : genMemstream
		dut_memstream_wrapper server (
			.ap_clk(clk), .ap_clk2x(clk2x), .ap_rst_n(!rst),
			.s_axilite_AWVALID(0), .s_axilite_AWPROT('0), .s_axilite_AWADDR('0), .s_axilite_AWREADY(),
			.s_axilite_WVALID(0), .s_axilite_WDATA('0), .s_axilite_WSTRB('0), .s_axilite_WREADY(),
			.s_axilite_BREADY(1), .s_axilite_BVALID(), .s_axilite_BRESP(),
			.s_axilite_ARVALID(0), .s_axilite_ARPROT('0), .s_axilite_ARADDR('0), .s_axilite_ARREADY(),
			.s_axilite_RREADY(1), .s_axilite_RVALID(), .s_axilite_RRESP(), .s_axilite_RDATA(),
			.s_axis_0_tvalid(0), .s_axis_0_tdata('0), .s_axis_0_tready(),
			.m_axis_0_tready(wrdy), .m_axis_0_tvalid(wvld), .m_axis_0_tdata(wdat)
		);
	end : genMemstream
	else if(SERVER == 1) begin : genDynload
		localparam int unsigned  DYN_WIDTH_BA = (PE*WEIGHT_WIDTH + 7)/8 * 8;
		logic [PE*WEIGHT_WIDTH-1:0]  Dyn[DYN_BEATS];
		initial $readmemh("dyn.dat", Dyn);

		logic [DYN_WIDTH_BA-1:0]  ddat;
		logic  dvld;
		uwire  drdy;
		dut_dynamic_load_wrapper server (
			.ap_clk(clk), .ap_rst_n(!rst),
			.s_axis_0_TDATA(ddat), .s_axis_0_TVALID(dvld), .s_axis_0_TREADY(drdy),
			.m_axis_0_TDATA(wdat), .m_axis_0_TVALID(wvld), .m_axis_0_TREADY(wrdy)
		);
		initial begin
			ddat = 'x;
			dvld = 0;
			@(posedge clk iff !rst);
			repeat(FRAMES) begin
				for(int unsigned  i = 0; i < DYN_BEATS; i++) begin
					while($urandom()%7 == 0) @(posedge clk);
					ddat <= Dyn[i];
					dvld <= 1;
					@(posedge clk iff drdy);
					ddat <= 'x;
					dvld <= 0;
				end
			end
		end
	end : genDynload
	else begin : genFetchWeights
		localparam int unsigned  BUS_BYTES = DATA_BITS/8;
		logic [DATA_BITS-1:0]  Ddr[DDR_WORDS];
		initial $readmemh("ddr.dat", Ddr);

		// Layer index per frame: always layer 1, behind a layer 0 of other weights
		logic  xvld;
		uwire  xrdy;
		initial begin
			xvld = 0;
			@(posedge clk iff !rst);
			repeat(FRAMES) begin
				xvld <= 1;
				@(posedge clk iff xrdy);
				xvld <= 0;
			end
		end

		// AXI memory model: read bursts in order, random latency and gaps
		uwire [63:0]  araddr;
		uwire [ 7:0]  arlen;
		uwire [ 2:0]  arsize;
		uwire [ 1:0]  arburst;
		uwire  arvalid;
		logic  arready;
		logic [DATA_BITS-1:0]  rdata;
		logic  rlast;
		logic  rvalid;
		uwire  rready;

		typedef struct {
			longint unsigned  addr;
			int unsigned  len;
		} burst_t;
		burst_t  Bursts[$];
		initial begin
			arready = 0;
			@(posedge clk iff !rst);
			forever begin
				arready <= ($urandom()%4 != 0);
				@(posedge clk);
				if(arvalid && arready) begin
					if(arsize != $clog2(BUS_BYTES) || arburst != 1 || araddr % BUS_BYTES != 0) begin
						$error("Unsupported AXI read: addr=%0h size=%0d burst=%0d", araddr, arsize, arburst);
						$stop;
					end
					Bursts.push_back('{ addr: araddr, len: arlen+1 });
				end
			end
		end
		initial begin
			rdata = 'x;
			rlast = 'x;
			rvalid = 0;
			forever begin
				automatic burst_t  b;
				@(posedge clk iff Bursts.size() > 0);
				repeat($urandom()%8) @(posedge clk);
				b = Bursts.pop_front();
				for(int unsigned  i = 0; i < b.len; i++) begin
					automatic longint unsigned  a = b.addr/BUS_BYTES + i;
					while($urandom()%5 == 0) @(posedge clk);
					if(a >= DDR_WORDS) begin
						$error("Read beyond the image: word %0d of %0d", a, DDR_WORDS);
						$stop;
					end
					rdata <= Ddr[a];
					rlast <= (i == b.len-1);
					rvalid <= 1;
					@(posedge clk iff rready);
					rdata <= 'x;
					rlast <= 'x;
					rvalid <= 0;
				end
			end
		end

		dut_fetch_weights_wrapper server (
			.ap_clk(clk), .ap_rst_n(!rst),
			.out_done(),
			.axi_mm_araddr(araddr), .axi_mm_arburst(arburst), .axi_mm_arcache(), .axi_mm_arid(),
			.axi_mm_arlen(arlen), .axi_mm_arlock(), .axi_mm_arprot(), .axi_mm_arsize(arsize),
			.axi_mm_arready(arready), .axi_mm_arvalid(arvalid),
			.axi_mm_awaddr(), .axi_mm_awburst(), .axi_mm_awcache(), .axi_mm_awid(), .axi_mm_awlen(),
			.axi_mm_awlock(), .axi_mm_awprot(), .axi_mm_awsize(), .axi_mm_awready(0), .axi_mm_awvalid(),
			.axi_mm_rdata(rdata), .axi_mm_rid('0), .axi_mm_rlast(rlast), .axi_mm_rresp('0),
			.axi_mm_rready(rready), .axi_mm_rvalid(rvalid),
			.axi_mm_wdata(), .axi_mm_wlast(), .axi_mm_wstrb(), .axi_mm_wready(0), .axi_mm_wvalid(),
			.axi_mm_bid('0), .axi_mm_bresp('0), .axi_mm_bready(), .axi_mm_bvalid(0),
			.in_idx0_V_tvalid(xvld), .in_idx0_V_tready(xrdy), .in_idx0_V_tdata(16'd1),
			.out0_V_tvalid(wvld), .out0_V_tready(wrdy), .out0_V_tdata(wdat)
		);
	end : genFetchWeights

	//-----------------------------------------------------------------------
	// DUT
	logic [ACT_ELEMS-1:0][ACTIVATION_WIDTH-1:0]  idat;
	logic  ivld;
	logic  ilst;
	uwire  irdy;
	uwire [OUTPUT_STREAM_WIDTH_BA-1:0]  odat;
	uwire  ovld;
	logic  ordy;
	dotp_axi #(
		.VERSION(VERSION),
		.ACTIVATION_BROADCASTING(!DEPTHWISE),
		.PE(PE), .SIMD(SIMD), .LANES(LANES),
		.ACTIVATION_WIDTH(ACTIVATION_WIDTH), .WEIGHT_WIDTH(WEIGHT_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
		.SIGNED_ACTIVATIONS(1),
		.TH(TH), .WSIMD(WSIMD)
	) dut (
		.ap_clk(clk), .ap_clk2x(clk2x), .ap_rst_n(!rst),
		.s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
		.s_axis_input_tdata(idat), .s_axis_input_tvalid(ivld), .s_axis_input_tready(irdy), .s_axis_input_tlast(ilst),
		.m_axis_output_tdata(odat), .m_axis_output_tvalid(ovld), .m_axis_output_tready(ordy)
	);

	//-----------------------------------------------------------------------
	// Activation Feed and Reference
	longint  Q[$][OUT_ROWS];
	bit  Fed = 0;
	initial begin
		idat = 'x;
		ivld = 0;
		ilst = 'x;
		@(posedge clk iff !rst);

		repeat(FRAMES) begin
			for(int unsigned  g = 0; g < GROUPS; g++) begin
				automatic int unsigned  phase = g % PHASES;
				automatic int  a[GROUP][A_ROWS][K];
				foreach(a[v, r, k])  a[v][r][k] = int'($urandom()%16) - 8;

				// expected outputs: per neuron fold the TH interleaved vectors or the LANES pixels
				for(int unsigned  nf = 0; nf < NF; nf++) begin
					for(int unsigned  t = 0; t < (DEPTHWISE? 1 : TH); t++) begin
						automatic longint  y[OUT_ROWS];
						for(int unsigned  o = 0; o < OUT_ROWS; o++) begin
							automatic int unsigned  pe = o % PE;
							automatic int unsigned  v = DEPTHWISE? o / PE : t;
							automatic int unsigned  r = nf*PE + pe;
							y[o] = 0;
							for(int unsigned  k = 0; k < K; k++)  y[o] += wval(phase, r, k) * a[v][DEPTHWISE? r : 0][k];
						end
						Q.push_back(y);
					end
				end

				for(int unsigned  nf = 0; nf < NF; nf++) begin
					for(int unsigned  sf = 0; sf < SF; sf++) begin
						for(int unsigned  t = 0; t < (DEPTHWISE? 1 : TH); t++) begin
							automatic logic [ACT_ELEMS-1:0][ACTIVATION_WIDTH-1:0]  x;
							for(int unsigned  s = 0; s < SIMD; s++) begin
								if(!DEPTHWISE)  x[s] = a[t][0][sf*SIMD + s];
								else begin
									// (lane, simd, pe), PE minor
									for(int unsigned  l = 0; l < LANES; l++) begin
										for(int unsigned  pe = 0; pe < PE; pe++)  x[(l*SIMD + s)*PE + pe] = a[l][nf*PE + pe][sf*SIMD + s];
									end
								end
							end
							while($urandom()%11 == 0) @(posedge clk);
							idat <= x;
							ivld <= 1;
							ilst <= (sf == SF-1);
							@(posedge clk iff irdy);
							idat <= 'x;
							ivld <= 0;
							ilst <= 'x;
						end
					end
				end
			end
		end
		Fed = 1;
	end

	//-----------------------------------------------------------------------
	// Output Checker
	int unsigned  Errors = 0;
	int unsigned  Checks = 0;
	initial begin
		ordy = 0;
		@(posedge clk iff !rst);

		while(Checks < OUT_BEATS) begin
			automatic int unsigned  wait_cycles = 0;
			while(($urandom() % 9) == 0) @(posedge clk);

			ordy <= 1;
			do begin
				@(posedge clk);
				wait_cycles++;
			end while(!ovld && (wait_cycles < 100000));
			ordy <= 0;
			if(!ovld) begin
				$error("Timeout after %0d of %0d outputs.", Checks, OUT_BEATS);
				Errors++;
				break;
			end

			if(Q.size() == 0) begin
				$error("Spurious output.");
				Errors++;
			end
			else begin
				automatic longint  exp[OUT_ROWS] = Q.pop_front();
				for(int unsigned  o = 0; o < OUT_ROWS; o++) begin
					automatic longint  p = longint'($signed(odat[o*ACCU_WIDTH +: ACCU_WIDTH]));
					if(p != exp[o]) begin
						if(Errors < 10)  $error("Output %0d, row %0d: %0d instead of %0d.", Checks, o, p, exp[o]);
						Errors++;
					end
				end
			end
			Checks++;
		end

		// no surplus outputs
		ordy <= 1;
		repeat(200) begin
			@(posedge clk);
			if(ovld) begin
				$error("Surplus output.");
				Errors++;
			end
		end
		if(!Fed) begin
			$error("Activations not consumed.");
			Errors++;
		end

		if(Errors == 0)  $display("RESULT PASS checks=%0d", Checks);
		else             $display("RESULT FAIL errors=%0d", Errors);
		$finish;
	end

`default_nettype wire
endmodule : dotp_weights_tb
