/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	AXI-Stream wrapper of the dot-product cores.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @author	Nikolaos Kavvadias <nikolaos.kavvadias@amd.com>
 * @details
 *	Consumes one weight beat with every activation beat and accumulates the
 *	products of an activation beat into the dot products until the beat
 *	marked by tlast. The accumulation length is thus set by the producer of
 *	the activation stream (e.g. an input_gen replaying the activations for
 *	every neuron fold) and not by this module.
 *
 *	Dense (ACTIVATION_BROADCASTING = 1):
 *	 - activation beat: SIMD elements, broadcast to all PE;
 *	 - weight beat: PE x SIMD, PE-major;
 *	 - output beat: PE results.
 *	Per channel (ACTIVATION_BROADCASTING = 0, depthwise):
 *	 - activation beat: LANES x SIMD x PE elements (lane-major, PE minor), the
 *	   SIMD taps of PE channels for LANES adjacent output pixels;
 *	 - weight beat: PE x SIMD, the taps of the PE channels, shared by the lanes;
 *	 - output beat: LANES x PE results (lane-major, PE minor).
 *
 *	Compute cores:
 *	 - The lane-sliced core dotp packs the PE weights (dense) or the LANES
 *	   pixel activations of a channel (per channel) into the wide operand of
 *	   a DSP slice and broadcasts the activation or the channel weight,
 *	   respectively, on its narrow operand. This maps to all DSP generations.
 *	 - On DSP58, operands of up to 8x9 bits sidestep to the INT8 mode
 *	   (dotp_8sx9_dsp58), 3 MACs per slice along SIMD, if it takes no more
 *	   slices than the lane packing.
 *
 *	Tiling (TH > 1, dense only):
 *	 - TH consecutive activation vectors share one PE x SIMD weight tile,
 *	   which is fed once (in PE*SIMD/WSIMD beats of WSIMD weights) and
 *	   replayed TH times internally. The activation stream carries the TH
 *	   vectors of each tile step consecutively, and tlast is asserted on all
 *	   TH beats of the final step of an accumulation.
 *	 - Outputs leave in compute order: TH consecutive results per tile, one
 *	   for each interleaved activation vector.
 *
 *	Pumped compute (PUMPED_COMPUTE, TH = 1): the cores run on ap_clk2x, which
 *	must be phase-aligned with ap_clk, and process the SIMD elements of a
 *	beat in two halves.
 ***************************************************************************/

module dotp_axi import dotp_pkg::*; #(
	int unsigned  VERSION = 1,	// DSP slice: 1 = DSP48E1, 2 = DSP48E2, 3 = DSP58
	bit  ACTIVATION_BROADCASTING,

	int unsigned  PE,
	int unsigned  SIMD,
	int unsigned  LANES = 1,	// output pixels per beat, per-channel mode only
	int unsigned  SEGMENTLEN = 0,	// DSP58 INT8 chain segment length, 0: whole chain

	int unsigned  ACTIVATION_WIDTH,
	int unsigned  WEIGHT_WIDTH,
	int unsigned  ACCU_WIDTH,
	bit  NARROW_WEIGHTS     = 0,
	bit  SIGNED_ACTIVATIONS = 0,

	int unsigned  TH = 1,	// tile height: activation vectors sharing a weight tile
	int unsigned  WSIMD = PE*SIMD,	// weight stream parallelism (TH > 1 only)
	int unsigned  N_DCPL_STAGES = 2,	// weight output decoupling stages (TH > 1 only)

	bit  PUMPED_COMPUTE = 0,	// not meaningful for SIMD < 2, nor supported with TH > 1
	bit  COMPRESSOR = 0,	// compressor trees for the fabric additions of the lane-sliced core
	string  CACHE = "",	// COMPRESSOR: schedule cache index
	bit  COMPRESSOR_BEHAVIORAL = 0,	// COMPRESSOR: a plain sum in place of the trees (simulation only)
	// Fabric dot products (compress_dotp) in place of the DSP cores. The
	// schedule's key is passed through to the cache lookup; FABRIC_DEPTH is
	// its latency, computed by FINN with the schedule.
	bit  FABRIC = 0,
	int unsigned  FABRIC_FAMILY = 1,
	int unsigned  FABRIC_DEPTH = 1,
	int unsigned  FABRIC_COMB_DEPTH = 0,
	int unsigned  FABRIC_ACC_KIND = 0,
	bit  FABRIC_BOOTH = 0,
	bit  FABRIC_BIPOLAR = 0,	// XNOR popcount of 1-bit BIPOLAR operands (bit 1 for +1)
	int unsigned  FABRIC_PRELOAD = 0,
	string  FABRIC_CACHE = "",
	bit  FORCE_BEHAVIORAL = 0,

	// Safely deducible parameters
	localparam int unsigned  ACT_ROWS = ACTIVATION_BROADCASTING? 1 : LANES*PE,
	localparam int unsigned  OUT_ROWS = ACTIVATION_BROADCASTING? PE : LANES*PE,
	localparam int unsigned  WEIGHT_STREAM_WIDTH    = (TH > 1? WSIMD : PE*SIMD) * WEIGHT_WIDTH,
	localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = (WEIGHT_STREAM_WIDTH + 7)/8 * 8,
	localparam int unsigned  INPUT_STREAM_WIDTH     = ACT_ROWS * SIMD * ACTIVATION_WIDTH,
	localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (INPUT_STREAM_WIDTH  + 7)/8 * 8,
	localparam int unsigned  OUTPUT_STREAM_WIDTH    = OUT_ROWS * ACCU_WIDTH,
	localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (OUTPUT_STREAM_WIDTH + 7)/8 * 8
)(
	// Global Control
	input	logic  ap_clk,
	input	logic  ap_clk2x,	// synchronous, double-speed clock; only used for PUMPED_COMPUTE
	input	logic  ap_rst_n,

	// Weight Stream
	input	logic [WEIGHT_STREAM_WIDTH_BA-1:0]  s_axis_weights_tdata,
	input	logic  s_axis_weights_tvalid,
	output	logic  s_axis_weights_tready,

	// Input Stream
	input	logic [INPUT_STREAM_WIDTH_BA-1:0]  s_axis_input_tdata,
	input	logic  s_axis_input_tvalid,
	input	logic  s_axis_input_tlast,
	output	logic  s_axis_input_tready,

	// Output Stream
	output	logic [OUTPUT_STREAM_WIDTH_BA-1:0]  m_axis_output_tdata,
	output	logic  m_axis_output_tvalid,
	input	logic  m_axis_output_tready
);
`default_nettype none

	//=== Core Selection ====================================================
	localparam int unsigned  DSP_SIMD = (SIMD + PUMPED_COMPUTE) / (1 + PUMPED_COMPUTE);
	localparam int unsigned  CHAINLEN = (DSP_SIMD+2)/3;

	// Results packed into one slice by the lane-sliced core
	localparam int unsigned  NUM_LANES = ACTIVATION_BROADCASTING?
		lane_count(VERSION, WEIGHT_WIDTH, 1, NARROW_WEIGHTS, ACTIVATION_WIDTH, SIGNED_ACTIVATIONS) :
		lane_count(VERSION, ACTIVATION_WIDTH, SIGNED_ACTIVATIONS, 0, WEIGHT_WIDTH, 1);
	localparam bit  INT8_FIT = (VERSION == DSP58) && (WEIGHT_WIDTH <= 8) && (ACTIVATION_WIDTH + !SIGNED_ACTIVATIONS <= 9);
	localparam bit  IS_INT8 = !FABRIC && INT8_FIT && (ACTIVATION_BROADCASTING?
		NUM_LANES <= 3 :
		LANES * CHAINLEN <= (LANES + NUM_LANES-1)/NUM_LANES * DSP_SIMD
	);
	localparam int unsigned  CORE_PIPELINE_DEPTH =
		FABRIC?  FABRIC_DEPTH :
		IS_INT8? dotp_8sx9_depth(DSP_SIMD, SEGMENTLEN) : dotp_depth(DSP_SIMD);

	//=== Parameter Validation ==============================================
	initial begin
		if(!(VERSION inside { DSP48E1, DSP48E2, DSP58 })) begin
			$error("%m: VERSION=%0d is not a supported DSP version.", VERSION);
			$finish;
		end
		if(IS_INT8) begin
			if(SEGMENTLEN > CHAINLEN) begin
				$error("%m: Segment length of %0d exceeds chain length of %0d.", SEGMENTLEN, CHAINLEN);
				$finish;
			end
		end
		if(ACTIVATION_BROADCASTING && (LANES != 1)) begin
			$error("%m: Pixel lanes (LANES=%0d) need per-channel activations.", LANES);
			$finish;
		end
		if(LANES == 0) begin
			$error("%m: LANES must be non-zero.");
			$finish;
		end
		if(PUMPED_COMPUTE && (SIMD == 1)) begin
			$error("%m: Clock pumping an input of SIMD=1 is not meaningful.");
			$finish;
		end
		if(TH == 0) begin
			$error("%m: TH must be non-zero.");
			$finish;
		end
		if(FABRIC_BIPOLAR && (!FABRIC || (WEIGHT_WIDTH != 1) || (ACTIVATION_WIDTH != 1) || SIGNED_ACTIVATIONS)) begin
			$error("%m: An XNOR popcount (FABRIC_BIPOLAR) takes 1-bit BIPOLAR operands on the fabric.");
			$finish;
		end
		if(FABRIC && ((TH > 1) || PUMPED_COMPUTE)) begin
			$error("%m: The fabric dot product supports neither tiling nor pumped compute.");
			$finish;
		end
		if(TH > 1) begin
			if(!ACTIVATION_BROADCASTING) begin
				$error("%m: Tiling (TH>1) needs activation broadcasting.");
				$finish;
			end
			if(PUMPED_COMPUTE) begin
				$error("%m: PUMPED_COMPUTE not supported with TH>1.");
				$finish;
			end
			if((PE*SIMD) % WSIMD != 0) begin
				$error("%m: PE*SIMD (%0d) must be a multiple of WSIMD (%0d).", PE*SIMD, WSIMD);
				$finish;
			end
			if((PE*SIMD)/WSIMD > TH) begin
				$error("%m: Weight tile of %0d beats cannot be refilled within TH=%0d beats.", (PE*SIMD)/WSIMD, TH);
				$finish;
			end
		end
	end

	uwire  rst = !ap_rst_n;

	//=== Input Unflattening ================================================
	// Rows of activations: one for dense, row l*PE + pe for lane l of channel pe.
	typedef logic [PE      -1:0][SIMD-1:0][WEIGHT_WIDTH    -1:0]  w_t;
	typedef logic [ACT_ROWS-1:0][SIMD-1:0][ACTIVATION_WIDTH-1:0]  a_t;

	uwire a_t  amat;
	uwire  alast = s_axis_input_tlast;
	uwire  avld = s_axis_input_tvalid;
	uwire  ardy;
	assign	s_axis_input_tready = ardy;
	if(1) begin : blkActRows
		// stream order: (l, s, pe), PE minor
		uwire [LANES-1:0][SIMD-1:0][ACT_ROWS/LANES-1:0][ACTIVATION_WIDTH-1:0]  aflat = s_axis_input_tdata[INPUT_STREAM_WIDTH-1:0];
		for(genvar  l = 0; l < LANES; l++) begin : genLanes
			for(genvar  r = 0; r < ACT_ROWS/LANES; r++) begin : genRows
				for(genvar  s = 0; s < SIMD; s++) begin : genSIMD
					assign	amat[l*(ACT_ROWS/LANES) + r][s] = aflat[l][s][r];
				end : genSIMD
			end : genRows
		end : genLanes
	end : blkActRows

	//=== Weight Path =======================================================
	uwire w_t  wmat;
	uwire  wvld;
	uwire  wrdy;
	if(TH == 1) begin : genWeightDirect
		assign	wmat = s_axis_weights_tdata[WEIGHT_STREAM_WIDTH-1:0];
		assign	wvld = s_axis_weights_tvalid;
		assign	s_axis_weights_tready = wrdy;
	end : genWeightDirect
	else begin : genWeightTile
		dotp_weights_tile #(
			.WEIGHT_WIDTH(WEIGHT_WIDTH),
			.SIMD(SIMD), .PE(PE),
			.TH(TH), .WSIMD(WSIMD),
			.N_DCPL_STAGES(N_DCPL_STAGES)
		) tile (
			.clk(ap_clk), .rst,
			.ivld(s_axis_weights_tvalid), .irdy(s_axis_weights_tready), .idat(s_axis_weights_tdata[WEIGHT_STREAM_WIDTH-1:0]),
			.ovld(wvld), .ordy(wrdy), .odat(wmat)
		);
	end : genWeightTile

	//=== Flow Control Bracket around Compute Core ==========================
	uwire  idle;	// TH = 1: output backpressure lock
	uwire  en;	// TH > 1: output register slice ready
	if(TH == 1) begin : genFlowUntiled
		assign	ardy = !idle && wvld;
		assign	wrdy = !idle && avld;
	end : genFlowUntiled
	else begin : genFlowTiled
		assign	ardy = en && wvld;
		assign	wrdy = en && avld;
	end : genFlowTiled

	//=== Conditionally Pumped DSP Compute ==================================
	typedef logic [OUT_ROWS-1:0][ACCU_WIDTH-1:0]  p_t;
	uwire  ovld;
	uwire p_t  odat;
	if(1) begin : blkDsp
		typedef logic [PE      -1:0][DSP_SIMD-1:0][WEIGHT_WIDTH    -1:0]  dsp_w_t;
		typedef logic [ACT_ROWS-1:0][DSP_SIMD-1:0][ACTIVATION_WIDTH-1:0]  dsp_a_t;

		uwire  dsp_last;
		uwire  dsp_zero;
		uwire  dsp_en;
		uwire dsp_w_t  dsp_w;
		uwire dsp_a_t  dsp_a;

		uwire  dsp_vld;
		uwire p_t  dsp_p;

		if(TH > 1) begin : genTiledCompute
			// The interleaved accumulators advance only on valid data (istb)
			// within a tile, i.e. between its first beat and the TH beats of
			// its final step marked by tlast. Between tiles all accumulators
			// are cleared, so that the pipeline keeps running on zero inputs
			// there, which flushes the results of the last tile without a
			// dedicated drain phase.
			uwire  istb = avld && wvld;

			// signed end-of-period counter over the TH beats of a step
			logic signed [$clog2(TH-1):0]  ThCnt = TH-2;
			uwire  th_last = ThCnt[$left(ThCnt)];
			logic  InTile = 0;
			always_ff @(posedge ap_clk) begin
				if(rst) begin
					ThCnt  <= TH-2;
					InTile <= 0;
				end
				else if(en && istb) begin
					ThCnt  <= ThCnt + (th_last? TH-1 : -1);
					InTile <= !(alast && th_last);
				end
			end

			assign	dsp_en   = en && (istb || !InTile);
			assign	dsp_zero = !istb;
			assign	dsp_last = alast && istb;
			assign	dsp_w = wmat;
			assign	dsp_a = amat;

			assign	ovld = dsp_vld && dsp_en;
			assign	odat = dsp_p;
		end : genTiledCompute
		else if(!PUMPED_COMPUTE) begin : genUnpumpedCompute
			assign	dsp_en   = 1;
			assign	dsp_zero = idle || !wvld || !avld;
			assign	dsp_last = alast && !dsp_zero;
			assign	dsp_w = wmat;
			assign	dsp_a = amat;

			assign	ovld = dsp_vld;
			assign	odat = dsp_p;
		end : genUnpumpedCompute
		else begin : genPumpedCompute

			// The input for a slow cycle is split across two fast cycles along the SIMD dimension.
			//	- Both fast cycles are controlled by the same enable state.
			//	- A zero cycle is duplicated across both fast cycles.
			//	- The last flag must be restricted to the second fast cycle.
			//                ┌─────┐     ┌─────┐     ┌─────┐     ┌─────┐     ┌─────┐
			//  ap_clk      ──┘     └─────┘     └─────┘     └─────┘     └─────┘     └
			//              ──┐
			//  rst           └──────────────────────────────────────────────────────
			//                ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌──┐  ┌
			//  ap_clk2x    ──┘  └──┘  └──┘  └──┘  └──┘  └──┘  └──┘  └──┘  └──┘  └──┘
			//                      ┌─────┐     ┌─────┐     ┌─────┐     ┌─────┐     ┌
			//  Active      ────────┘     └─────┘     └─────┘     └─────┘     └─────┘
			//
			//              ─────────────\ /─────────\ /─────────\ /─────────\ /─────
			//  Data (slow)    XXX        X {Hi0,Lo0} X {Hi1,Lo1} X {Hi2,Lo2} X {Hi3,
			//              ─────────────/ \─────────/ \─────────/ \─────────/ \─────
			//                                        ┌───────────┐
			//  Last (slow) ──────────────────────────┘           └──────────────────
			//              ───────────────────\ /───\ /───\ /───\ /───\ /───\ /───\
			//  Data (fast)    XXX              X Lo0 X Hi0 X Lo1 X Hi1 X Lo2 X Hi2 X
			//              ───────────────────/ \───/ \───/ \───/ \───/ \───/ \───/
			//                                                    ┌─────┐
			//  Last (fast) ──────────────────────────────────────┘     └────────────

			// Identify second fast cycle just before active slow clock edge
			logic  Active = 0;
			always_ff @(posedge ap_clk2x) begin
				if(rst)  Active <= 0;
				else     Active <= !Active;
			end

			dsp_w_t  W = 'x;
			for(genvar  pe = 0; pe < PE; pe++) begin : genPERegW
				uwire [2*DSP_SIMD-1:0][WEIGHT_WIDTH-1:0]  w;
				for(genvar  i =    0; i <       SIMD; i++)  assign  w[i] = wmat[pe][i];
				for(genvar  i = SIMD; i < 2*DSP_SIMD; i++)  assign  w[i] = 0;

				always_ff @(posedge ap_clk2x) begin
					if(rst)  W[pe] <= 'x;
					else     W[pe] <= w[(Active? DSP_SIMD : 0) +: DSP_SIMD];
				end
			end : genPERegW

			dsp_a_t  A = 'x;
			for(genvar  r = 0; r < ACT_ROWS; r++) begin : genRowRegA
				uwire [2*DSP_SIMD-1:0][ACTIVATION_WIDTH-1:0]  a;
				for(genvar  i =    0; i <       SIMD; i++)  assign  a[i] = amat[r][i];
				for(genvar  i = SIMD; i < 2*DSP_SIMD; i++)  assign  a[i] = 0;

				always_ff @(posedge ap_clk2x) begin
					if(rst)  A[r] <= 'x;
					else     A[r] <= a[(Active? DSP_SIMD : 0) +: DSP_SIMD];
				end
			end : genRowRegA

			logic  Zero = 1;
			logic  Last = 0;
			always_ff @(posedge ap_clk2x) begin
				if(rst) begin
					Zero <= 1;
					Last <= 0;
				end
				else begin
					automatic logic  zero = idle || !wvld || !avld;
					Zero <= zero;
					Last <= alast && !zero && Active;
				end
			end

			assign	dsp_en   = 1;
			assign	dsp_last = Last;
			assign	dsp_zero = Zero;
			assign	dsp_w = W;
			assign	dsp_a = A;

			// Since no two consecutive last cycles will ever be asserted on the input,
			// valid outputs will also always be spaced by, at least, one other cycle.
			// We can always hold a captured output for two cycles to allow the slow
			// clock to pick it up.
			logic  Vld = 0;
			p_t    P = 'x;
			always_ff @(posedge ap_clk2x) begin
				if(rst) begin
					Vld <= 0;
					P   <= 'x;
				end
				else begin
					if(dsp_vld)  P <= dsp_p;
					Vld <= dsp_vld || (Vld && !Active);
				end
			end
			assign	ovld = Vld;
			assign	odat = P;

		end : genPumpedCompute

		uwire  core_clk = PUMPED_COMPUTE? ap_clk2x : ap_clk;
		if(FABRIC) begin : genFabric
			// Compressor trees on the fabric, the schedule from FABRIC_CACHE.
			if(ACTIVATION_BROADCASTING) begin : genDense
				compress_dotp #(
					.FAMILY(FABRIC_FAMILY), .PE(PE), .SIMD(DSP_SIMD),
					.WW(WEIGHT_WIDTH), .AW(ACTIVATION_WIDTH), .SW(!FABRIC_BIPOLAR), .SA(SIGNED_ACTIVATIONS),
					.ACCU_WIDTH(ACCU_WIDTH), .COMB_DEPTH(FABRIC_COMB_DEPTH), .ACC_KIND(FABRIC_ACC_KIND),
					.BOOTH(FABRIC_BOOTH), .BIPOLAR(FABRIC_BIPOLAR), .ENABLE(1), .PRELOAD(FABRIC_PRELOAD), .CACHE(FABRIC_CACHE),
					.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL || COMPRESSOR_BEHAVIORAL)
				) core (
					.clk(core_clk), .rst, .en(dsp_en),
					.last(dsp_last), .zero(dsp_zero), .w(dsp_w), .a(dsp_a[0]),
					.vld(dsp_vld), .p(dsp_p)
				);
			end : genDense
			else begin : genPixelLanes
				// Per channel: the activations of its LANES pixels take the
				// place of the weights, the weight of the channel is broadcast.
				uwire [PE-1:0]  vld;
				for(genvar  pe = 0; pe < PE; pe++) begin : genChannels
					uwire [LANES-1:0][DSP_SIMD-1:0][ACTIVATION_WIDTH-1:0]  x;
					uwire [LANES-1:0][ACCU_WIDTH-1:0]  p;
					for(genvar  l = 0; l < LANES; l++) begin : genLanes
						assign	x[l] = dsp_a[l*PE + pe];
						assign	dsp_p[l*PE + pe] = p[l];
					end : genLanes
					compress_dotp #(
						.FAMILY(FABRIC_FAMILY), .PE(LANES), .SIMD(DSP_SIMD),
						.WW(ACTIVATION_WIDTH), .AW(WEIGHT_WIDTH), .SW(SIGNED_ACTIVATIONS), .SA(!FABRIC_BIPOLAR),
						.ACCU_WIDTH(ACCU_WIDTH), .COMB_DEPTH(FABRIC_COMB_DEPTH), .ACC_KIND(FABRIC_ACC_KIND),
						.BOOTH(FABRIC_BOOTH), .BIPOLAR(FABRIC_BIPOLAR), .ENABLE(1), .PRELOAD(FABRIC_PRELOAD), .CACHE(FABRIC_CACHE),
						.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL || COMPRESSOR_BEHAVIORAL)
					) core (
						.clk(core_clk), .rst, .en(dsp_en),
						.last(dsp_last), .zero(dsp_zero), .w(x), .a(dsp_w[pe]),
						.vld(vld[pe]), .p
					);
				end : genChannels
				assign	dsp_vld = vld[0];
			end : genPixelLanes
		end : genFabric
		else if(IS_INT8) begin : genINT8
			// Per channel, the rows carry their own activations and a copy of
			// the weights of their channel.
			uwire [OUT_ROWS-1:0][DSP_SIMD-1:0][WEIGHT_WIDTH-1:0]  w;
			for(genvar  r = 0; r < OUT_ROWS; r++) begin : genRows
				assign	w[r] = dsp_w[r % PE];
			end : genRows
			dotp_8sx9_dsp58 #(
				.ACTIVATION_BROADCASTING(ACTIVATION_BROADCASTING),
				.PE(OUT_ROWS), .SIMD(DSP_SIMD),
				.WEIGHT_WIDTH(WEIGHT_WIDTH), .ACTIVATION_WIDTH(ACTIVATION_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
				.SIGNED_ACTIVATIONS(SIGNED_ACTIVATIONS),
				.SEGMENTLEN(SEGMENTLEN),
				.TH(TH),
				.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
			) core (
				.clk(core_clk), .rst, .en(dsp_en),
				.last(dsp_last), .zero(dsp_zero), .w, .a(dsp_a),
				.vld(dsp_vld), .p(dsp_p)
			);
		end : genINT8
		else if(ACTIVATION_BROADCASTING) begin : genDense
			// The weights of the PE output channels are packed, the activations broadcast.
			dotp #(
				.VERSION(VERSION),
				.LANES(PE), .SIMD(DSP_SIMD),
				.X_WIDTH(WEIGHT_WIDTH), .Y_WIDTH(ACTIVATION_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
				.X_SIGNED(1), .X_NARROW(NARROW_WEIGHTS), .Y_SIGNED(SIGNED_ACTIVATIONS),
				.TH(TH),
				.COMPRESSOR(COMPRESSOR), .CACHE(CACHE), .COMPRESSOR_BEHAVIORAL(COMPRESSOR_BEHAVIORAL),
				.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
			) core (
				.clk(core_clk), .rst, .en(dsp_en),
				.last(dsp_last), .zero(dsp_zero), .x(dsp_w), .y(dsp_a[0]),
				.vld(dsp_vld), .p(dsp_p)
			);
		end : genDense
		else begin : genPixelLanes
			// One core per channel: the activations of its LANES pixels are
			// packed, the weight of the channel is broadcast.
			uwire [PE-1:0]  vld;
			for(genvar  pe = 0; pe < PE; pe++) begin : genChannels
				uwire [LANES-1:0][DSP_SIMD-1:0][ACTIVATION_WIDTH-1:0]  x;
				uwire signed [LANES-1:0][ACCU_WIDTH-1:0]  p;
				for(genvar  l = 0; l < LANES; l++) begin : genLanes
					assign	x[l] = dsp_a[l*PE + pe];
					assign	dsp_p[l*PE + pe] = p[l];
				end : genLanes
				dotp #(
					.VERSION(VERSION),
					.LANES(LANES), .SIMD(DSP_SIMD),
					.X_WIDTH(ACTIVATION_WIDTH), .Y_WIDTH(WEIGHT_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
					.X_SIGNED(SIGNED_ACTIVATIONS), .X_NARROW(0), .Y_SIGNED(1),
					.COMPRESSOR(COMPRESSOR), .CACHE(CACHE), .COMPRESSOR_BEHAVIORAL(COMPRESSOR_BEHAVIORAL),
					.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
				) core (
					.clk(core_clk), .rst, .en(dsp_en),
					.last(dsp_last), .zero(dsp_zero), .x, .y(dsp_w[pe]),
					.vld(vld[pe]), .p
				);
			end : genChannels
			assign	dsp_vld = vld[0];
		end : genPixelLanes

	end : blkDsp

	//=== Output Path =======================================================
	if(TH == 1) begin : blkOutput
		assign	en = 1;

		// The lock is released as soon as the queue is empty, even while OReg is
		// still blocked. The inputs accepted from then on until the lock is set
		// again by the first queued result are CORE_PIPELINE_DEPTH + 2, all of
		// them results for single-beat accumulations. (The former MVU AXI
		// wrapper sized the queue one entry short and overflowed under
		// sustained backpressure.)
		// This could be divided by a guaranteed minimum output interval, e.g. MW/SIMD.
		localparam int unsigned  MAX_IN_FLIGHT = CORE_PIPELINE_DEPTH + 1;

		// Output queue catching every result: an SRL without initializer or reset
		(* SHREG_EXTRACT = "YES" *)
		p_t  OBuf[0:MAX_IN_FLIGHT];
		always_ff @(posedge ap_clk) begin
			if(ovld)  OBuf <= { odat, OBuf[0:MAX_IN_FLIGHT-1] };
		end

		logic signed [$clog2(MAX_IN_FLIGHT+1):0]  OPtr = '1;	// -1 | 0, 1, ..., MAX_IN_FLIGHT
		logic  OVld  =  0;
		p_t    OReg  = 'x;
		logic  OLock =  0;	// lock upon backpressure (second entry into queue)
		always_ff @(posedge ap_clk) begin
			if(rst) begin
				OPtr  <= '1;
				OVld  <=  0;
				OReg  <= 'x;
				OLock <=  0;
			end
			else begin
				automatic logic  push = ovld;
				automatic logic  pop  = (m_axis_output_tready || !OVld) && !OPtr[$left(OPtr)];
				assert(pop || !push || (OPtr < $signed(MAX_IN_FLIGHT))) else begin
					$error("%m: Overflowing output queue.");
				end
				OPtr <= OPtr + $signed(push == pop? 0 : push? 1 : -1);

				if(OPtr[$left(OPtr)])                   OLock <= 0;
				else if(OVld && !m_axis_output_tready)  OLock <= 1;

				if(m_axis_output_tready || !OVld) begin
					OVld <= !OPtr[$left(OPtr)];
					OReg <= OBuf[OPtr[$left(OPtr)-1:0]];
				end
			end
		end
		assign	idle = OLock;

		assign	m_axis_output_tvalid = OVld;
		assign	m_axis_output_tdata = { {(OUTPUT_STREAM_WIDTH_BA-OUTPUT_STREAM_WIDTH){OReg[OUT_ROWS-1][ACCU_WIDTH-1]}}, OReg };

	end : blkOutput
	else begin : blkOutputTiled
		// Output register slice with a side-step register A taking the one
		// result in flight when B is blocked; A.rdy stalls the core (en).
		// It drives all outputs from registers and keeps `en` independent
		// of the external ready.
		struct packed {
			logic  rdy;
			p_t    dat;
		}  A = '{ rdy: 1, default: 'x };
		struct packed {
			logic  vld;
			p_t    dat;
		}  B = '{ vld: 0, default: 'x };

		assign	en = A.rdy;
		assign	idle = 0;
		uwire  b_load = !B.vld || m_axis_output_tready;

		always_ff @(posedge ap_clk) begin
			if(rst) begin
				A <= '{ rdy: 1, default: 'x };
				B <= '{ vld: 0, default: 'x };
			end
			else begin
				if(A.rdy)  A.dat <= odat;
				A.rdy <= (A.rdy && !ovld) || b_load;

				if(b_load) begin
					B <= '{
						vld: ovld || !A.rdy,
						dat: A.rdy? odat : A.dat
					};
				end
			end
		end
		assign	m_axis_output_tvalid = B.vld;
		assign	m_axis_output_tdata = { {(OUTPUT_STREAM_WIDTH_BA-OUTPUT_STREAM_WIDTH){B.dat[OUT_ROWS-1][ACCU_WIDTH-1]}}, B.dat };

	end : blkOutputTiled

`default_nettype wire
endmodule : dotp_axi
