/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	DotProd layer: the composition around the dot-product kernel.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @details
 *	The stages of a matrix-vector product or convolution, each present only
 *	if the layer needs it:
 *
 *	  [crop] -> [pad] -> input_gen | window | colbuf_window -> dotp_axi -> [input_gen] -> [crop]
 *
 *	 - Input crop and pad: frames of IH x IW positions with C channels in
 *	   elements of E channels; the crop removes the negative pads of a
 *	   transposed convolution, the pad stage adds zeros.
 *	 - Read nest: input_gen replays the padded frame (FM_SIZE elements) along
 *	   the loop nest DIMS/COEFS; the dot product completes (tlast) with the
 *	   joint completion of the levels selected by LAST_MASK. With LANES > 1
 *	   (depthwise), it serves LANES taps LANE_COEF elements apart per beat
 *	   from banks (NB ... CAP, finn.util.taps).
 *	 - Window (WINDOW): instead of the read nest, the window core serves
 *	   KH x WIN_G kernel positions of E channels per beat (LANES output
 *	   pixels for DEPTHWISE), each window WIN_NF times in S = KW/WIN_G
 *	   beats. A width split cuts each beat into WIN_R dot-product beats,
 *	   lowest elements first; every (S*WIN_R)-th beat completes a dot
 *	   product. With WIN_FOLD, the C/E channel folds of a pixel are
 *	   adjacent columns of E channels: the window sees a feature map C/E
 *	   times as wide, and KW and SW count these columns. With WIN_COLBUF
 *	   (dense, WIN_FOLD), the column buffers of colbuf_window serve the
 *	   windows from memory instead of the window core's tap registers.
 *	 - Dot products: dotp_axi, dense or per channel (DEPTHWISE) with LANES
 *	   pixel lanes, TH tiling; weights from s_axis_weights.
 *	 - Output reorder: input_gen over elements of PE results (R_*), taking
 *	   R_I elements per beat; it brings TH tiles, pixel lanes and the
 *	   phase blocks of a transposed convolution into NHWC order.
 *	 - Output crop: of the OH x OW positions (OCF folds of PE results).
 *	The generator, finn.custom_op.fpgadataflow.rtl.dotprod_rtl, derives all
 *	parameters from the layer's lowering.
 ***************************************************************************/

module dotprod #(
	// dot products
	int unsigned  VERSION = 1,	// DSP slice: 1 = DSP48E1, 2 = DSP48E2, 3 = DSP58
	bit  DEPTHWISE = 0,
	int unsigned  PE,
	int unsigned  SIMD,
	int unsigned  LANES = 1,
	int unsigned  TH = 1,
	int unsigned  WSIMD = PE*SIMD,
	int unsigned  SEGMENTLEN = 0,
	int unsigned  ACTIVATION_WIDTH,
	int unsigned  WEIGHT_WIDTH,
	int unsigned  ACCU_WIDTH,
	bit  NARROW_WEIGHTS = 0,
	bit  SIGNED_ACTIVATIONS = 0,
	bit  PUMPED_COMPUTE = 0,	// the dot products run on ap_clk2x
	bit  COMPRESSOR = 0,	// compressor trees for the fabric additions, see dotp_add_multi
	string  CACHE = "",	// COMPRESSOR: schedule cache index
	bit  COMPRESSOR_BEHAVIORAL = 0,	// COMPRESSOR: a plain sum in place of the trees (simulation only)
	// fabric dot products (compress_dotp) in place of the DSP cores, see dotp_axi
	bit  FABRIC = 0,
	int unsigned  FABRIC_FAMILY = 1,
	int unsigned  FABRIC_DEPTH = 1,
	int unsigned  FABRIC_COMB_DEPTH = 0,
	int unsigned  FABRIC_ACC_KIND = 0,
	bit  FABRIC_BOOTH = 0,
	bit  FABRIC_BIPOLAR = 0,
	int unsigned  FABRIC_PRELOAD = 0,
	string  FABRIC_CACHE = "",
	bit  FORCE_BEHAVIORAL = 0,

	// input frame, crop and pad
	int unsigned  C,
	int unsigned  E,
	int unsigned  IH,
	int unsigned  IW,
	int unsigned  CROP_N = 0,
	int unsigned  CROP_E = 0,
	int unsigned  CROP_S = 0,
	int unsigned  CROP_W = 0,
	int unsigned  PAD_N = 0,
	int unsigned  PAD_E = 0,
	logic [ACTIVATION_WIDTH-1:0]  PAD_VALUE = '0,	// element of the padding
	int unsigned  PAD_S = 0,
	int unsigned  PAD_W = 0,

	// read nest
	int unsigned  FM_SIZE = 1,
	int unsigned  D = 1,
	int unsigned  DIMS[D]  = '{ default: 1 },
	int unsigned  COEFS[D] = '{ default: 0 },
	int unsigned  LAST_MASK = 0,	// levels whose joint completion is tlast, 0: every beat
	int unsigned  LANE_COEF = 0,
	int unsigned  NB = 1,
	int unsigned  K = 1,
	bit  SKEW = 0,
	int unsigned  Q = 1,
	int unsigned  G = 0,
	int unsigned  PHASE = 2,
	bit  ROW_OR = 0,
	bit  ADDR_REG = 0,
	int unsigned  CAP = 0,

	// window instead of the read nest
	bit  WINDOW = 0,
	int unsigned  KH = 1,
	int unsigned  KW = 1,
	int unsigned  SH = 1,
	int unsigned  SW = 1,
	int unsigned  DH = 1,
	int unsigned  DW = 1,
	int unsigned  WIN_G = KW,	// kernel columns per beat
	int unsigned  WIN_NF = 1,	// replays of each window
	int unsigned  WIN_R = 1,	// dot-product beats per window beat (width split)
	bit  WIN_FOLD = 0,	// channel folds as columns: KW, SW in columns of E channels
	bit  WIN_COLBUF = 0,	// column buffers instead of the window core

	// output reorder
	bit  REORDER = 0,
	int unsigned  R_FM_SIZE = 1,
	int unsigned  R_D = 1,
	int unsigned  R_DIMS[R_D]  = '{ default: 1 },
	int unsigned  R_COEFS[R_D] = '{ default: 0 },
	int unsigned  R_I = 1,
	int unsigned  R_NB = 1,
	int unsigned  R_K = 1,
	bit  R_SKEW = 0,
	int unsigned  R_Q = 1,
	int unsigned  R_G = 0,
	int unsigned  R_PHASE = 2,
	bit  R_ROW_OR = 0,
	bit  R_ADDR_REG = 0,
	int unsigned  R_CAP = 0,

	// output crop
	int unsigned  OH = 1,
	int unsigned  OW = 1,
	int unsigned  OCF = 1,
	int unsigned  OCROP_N = 0,
	int unsigned  OCROP_E = 0,
	int unsigned  OCROP_S = 0,
	int unsigned  OCROP_W = 0,

	localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = ((TH > 1? WSIMD : PE*SIMD)*WEIGHT_WIDTH + 7)/8 * 8,
	localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (E*ACTIVATION_WIDTH + 7)/8 * 8,
	localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (PE*ACCU_WIDTH + 7)/8 * 8
)(
	// Global Control
	input	logic  ap_clk,
	input	logic  ap_clk2x,
	input	logic  ap_rst_n,

	// Weight Stream
	input	logic [WEIGHT_STREAM_WIDTH_BA-1:0]  s_axis_weights_tdata,
	input	logic  s_axis_weights_tvalid,
	output	logic  s_axis_weights_tready,

	// Input Stream
	input	logic [INPUT_STREAM_WIDTH_BA-1:0]  s_axis_input_tdata,
	input	logic  s_axis_input_tvalid,
	output	logic  s_axis_input_tready,

	// Output Stream
	output	logic [OUTPUT_STREAM_WIDTH_BA-1:0]  m_axis_output_tdata,
	output	logic  m_axis_output_tvalid,
	input	logic  m_axis_output_tready
);

`default_nettype none

	localparam int unsigned  ELEM_WIDTH = E * ACTIVATION_WIDTH;
	localparam int unsigned  OUT_WIDTH = PE * ACCU_WIDTH;
	localparam int unsigned  CH = IH - CROP_N - CROP_S;	// cropped input height
	localparam int unsigned  CW = IW - CROP_W - CROP_E;	// cropped input width

	initial begin
		if(WINDOW && (KW % WIN_G != 0)) begin
			$error("%m: WIN_G=%0d does not divide KW=%0d.", WIN_G, KW);
			$finish;
		end
		if(WINDOW && (WIN_FOLD || WIN_COLBUF) && ((LANES > 1) || (DW != 1) || DEPTHWISE)) begin
			$error("%m: WIN_FOLD and WIN_COLBUF serve dense windows without dilation or lanes.");
			$finish;
		end
		if(WINDOW && WIN_COLBUF && (!WIN_FOLD || (DH != 1))) begin
			$error("%m: WIN_COLBUF needs WIN_FOLD and DH = 1.");
			$finish;
		end
		if(WINDOW && (WIN_R > 1) && ((LANES > 1) || ((WIN_G*KH*E) % WIN_R != 0))) begin
			$error("%m: WIN_R=%0d does not split window beats of %0d elements (LANES=%0d).", WIN_R, WIN_G*KH*E, LANES);
			$finish;
		end
		if(LAST_MASK >= 2**D) begin
			$error("%m: LAST_MASK=%0d selects levels beyond D=%0d.", LAST_MASK, D);
			$finish;
		end
		if((LANES > 1) && !REORDER) begin
			$error("%m: Pixel lanes (LANES=%0d) need the output reorder.", LANES);
			$finish;
		end
		if(REORDER && (R_I != (DEPTHWISE? LANES : 1))) begin
			$error("%m: The output reorder takes R_I=%0d instead of LANES=%0d results per beat.", R_I, LANES);
			$finish;
		end
	end

	uwire  rst = !ap_rst_n;

	//=== Input Crop ========================================================
	uwire [ELEM_WIDTH-1:0]  c_dat;
	uwire  c_vld;
	uwire  c_rdy;
	if(CROP_N + CROP_E + CROP_S + CROP_W > 0) begin : genInputCrop
		crop #(
			.H(IH), .W(IW), .CF(C/E), .DATA_WIDTH(ELEM_WIDTH),
			.CROP_N(CROP_N), .CROP_E(CROP_E), .CROP_S(CROP_S), .CROP_W(CROP_W)
		) input_crop (
			.clk(ap_clk), .rst,
			.irdy(s_axis_input_tready), .ivld(s_axis_input_tvalid), .idat(s_axis_input_tdata[ELEM_WIDTH-1:0]),
			.ordy(c_rdy), .ovld(c_vld), .odat(c_dat)
		);
	end : genInputCrop
	else begin : genInputPass
		assign	c_dat = s_axis_input_tdata[ELEM_WIDTH-1:0];
		assign	c_vld = s_axis_input_tvalid;
		assign	s_axis_input_tready = c_rdy;
	end : genInputPass

	//=== Pad ===============================================================
	uwire [ELEM_WIDTH-1:0]  p_dat;
	uwire  p_vld;
	uwire  p_rdy;
	if(PAD_N + PAD_E + PAD_S + PAD_W > 0) begin : genPad
		pad #(
			.C(C), .PE(E), .W(ACTIVATION_WIDTH), .IH(CH), .IW(CW),
			.PAD_N(PAD_N), .PAD_S(PAD_S), .PAD_W(PAD_W), .PAD_E(PAD_E),
			.PAD_VALUE(PAD_VALUE)
		) input_pad (
			.clk(ap_clk), .rst,
			.irdy(c_rdy), .ivld(c_vld), .idat(c_dat),
			.ordy(p_rdy), .ovld(p_vld), .odat(p_dat)
		);
	end : genPad
	else begin : genPadPass
		assign	p_dat = c_dat;
		assign	p_vld = c_vld;
		assign	c_rdy = p_rdy;
	end : genPadPass

	//=== Read Nest or Window ===============================================
	localparam int unsigned  WIN_WIDTH = LANES * WIN_G*KH * ELEM_WIDTH;	// window beat
	localparam int unsigned  ACT_WIDTH = WINDOW? WIN_WIDTH / WIN_R : LANES * ELEM_WIDTH;
	localparam int unsigned  ACT_WIDTH_BA = (ACT_WIDTH + 7)/8 * 8;
	uwire [ACT_WIDTH-1:0]  a_dat;
	uwire  a_vld;
	uwire  a_rdy;
	uwire  a_lst;
	if(!WINDOW) begin : blkReadNest
		uwire [D-1:0]  done;
		input_gen #(
			.DATA_WIDTH(ELEM_WIDTH), .FM_SIZE(FM_SIZE), .D(D), .DIMS(DIMS), .COEFS(COEFS),
			.P(1), .PDIMS('{ LANES }), .PCOEFS('{ LANE_COEF }), .B(LANES),
			.NB(NB), .K(K), .SKEW(SKEW), .Q(Q), .G(G),
			.PHASE(PHASE), .ROW_OR(ROW_OR), .ADDR_REG(ADDR_REG), .CAP(CAP)
		) read_nest (
			.clk(ap_clk), .rst,
			.idat(p_dat), .ivld(p_vld), .irdy(p_rdy),
			.odat(a_dat), .ovld(a_vld), .olst(), .odone(done), .ordy(a_rdy)
		);
		// levels outside the mask count as complete
		assign	a_lst = &(done | ~D'(LAST_MASK));
	end : blkReadNest
	else begin : blkWindow
		localparam int unsigned  S = KW / WIN_G * WIN_R;	// beats per dot product
		localparam int unsigned  WIN_H = CH + PAD_N + PAD_S;	// padded frame
		localparam int unsigned  WIN_W = (CW + PAD_W + PAD_E) * (WIN_FOLD? C/E : 1);
		uwire [WIN_WIDTH-1:0]  w_dat;
		uwire  w_vld;
		uwire  w_rdy;
		if(WIN_COLBUF) begin : genColbuf
			colbuf_window #(
				.SIMD(E), .ELEM_WIDTH(ACTIVATION_WIDTH), .H(WIN_H), .W(WIN_W),
				.KH(KH), .KW(KW), .SH(SH), .SW(SW), .G(WIN_G), .NF(WIN_NF)
			) read_window (
				.clk(ap_clk), .rst,
				.idat(p_dat), .ivld(p_vld), .irdy(p_rdy),
				.odat(w_dat), .ovld(w_vld), .ordy(w_rdy)
			);
		end : genColbuf
		else begin : genWindow
			window #(
				.SIMD(E), .ELEM_WIDTH(ACTIVATION_WIDTH),
				.H(WIN_H), .W(WIN_W), .CF(WIN_FOLD? 1 : C/E),
				.KH(KH), .KW(KW), .SH(SH), .SW(SW), .DH(DH), .DW(DW),
				.L(LANES), .G(WIN_G), .NF(WIN_NF)
			) read_window (
				.clk(ap_clk), .rst,
				.idat(p_dat), .ivld(p_vld), .irdy(p_rdy),
				.odat(w_dat), .ovld(w_vld), .ordy(w_rdy)
			);
		end : genWindow

		// Width split: the window holds a beat until it is taken, so its
		// WIN_R slices are selected in turn without a buffer of their own.
		if(WIN_R == 1) begin : genWhole
			assign	a_dat = w_dat;
			assign	a_vld = w_vld;
			assign	w_rdy = a_rdy;
		end : genWhole
		else begin : genSplit
			uwire [WIN_R-1:0][ACT_WIDTH-1:0]  slices = w_dat;
			// slice in a_dat (WIN_R-2, ..., -1), the sign marks the last
			logic signed [$clog2(WIN_R-1):0]  Slice = WIN_R-2;
			uwire  slice_last = Slice[$left(Slice)];
			always_ff @(posedge ap_clk) begin
				if(rst)  Slice <= WIN_R-2;
				else if(a_vld && a_rdy)  Slice <= Slice + (slice_last? WIN_R-1 : -1);
			end
			// constant slice indices, as for the window's tap selection
			logic [ACT_WIDTH-1:0]  sel_dat;
			always_comb begin
				sel_dat = 'x;
				for(int unsigned  r = 0; r < WIN_R; r++) begin
					if(Slice == int'(WIN_R)-2-int'(r))  sel_dat = slices[r];
				end
			end
			assign	a_dat = sel_dat;
			assign	a_vld = w_vld;
			assign	w_rdy = a_rdy && slice_last;
		end : genSplit

		// beat of the dot product (S-2, ..., -1), the sign marks the last
		logic signed [$clog2(S-1):0]  J = S-2;
		assign	a_lst = J[$left(J)];
		always_ff @(posedge ap_clk) begin
			if(rst)  J <= S-2;
			else if(a_vld && a_rdy)  J <= J + (a_lst? S-1 : -1);
		end
	end : blkWindow

	//=== Dot Products ======================================================
	localparam int unsigned  DOTP_WIDTH = (DEPTHWISE? LANES : 1) * OUT_WIDTH;
	localparam int unsigned  DOTP_WIDTH_BA = (DOTP_WIDTH + 7)/8 * 8;
	uwire [DOTP_WIDTH_BA-1:0]  d_dat;
	uwire  d_vld;
	uwire  d_rdy;
	dotp_axi #(
		.VERSION(VERSION), .ACTIVATION_BROADCASTING(!DEPTHWISE),
		.PE(PE), .SIMD(SIMD), .LANES(LANES), .SEGMENTLEN(SEGMENTLEN),
		.ACTIVATION_WIDTH(ACTIVATION_WIDTH), .WEIGHT_WIDTH(WEIGHT_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
		.NARROW_WEIGHTS(NARROW_WEIGHTS), .SIGNED_ACTIVATIONS(SIGNED_ACTIVATIONS),
		.TH(TH), .WSIMD(WSIMD), .PUMPED_COMPUTE(PUMPED_COMPUTE),
		.COMPRESSOR(COMPRESSOR), .CACHE(CACHE), .COMPRESSOR_BEHAVIORAL(COMPRESSOR_BEHAVIORAL),
		.FABRIC(FABRIC), .FABRIC_FAMILY(FABRIC_FAMILY), .FABRIC_DEPTH(FABRIC_DEPTH),
		.FABRIC_COMB_DEPTH(FABRIC_COMB_DEPTH), .FABRIC_ACC_KIND(FABRIC_ACC_KIND),
		.FABRIC_BOOTH(FABRIC_BOOTH), .FABRIC_BIPOLAR(FABRIC_BIPOLAR), .FABRIC_PRELOAD(FABRIC_PRELOAD), .FABRIC_CACHE(FABRIC_CACHE),
		.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
	) dot_products (
		.ap_clk, .ap_clk2x, .ap_rst_n,
		.s_axis_weights_tdata, .s_axis_weights_tvalid, .s_axis_weights_tready,
		.s_axis_input_tdata(ACT_WIDTH_BA'(a_dat)), .s_axis_input_tvalid(a_vld),
		.s_axis_input_tlast(a_lst), .s_axis_input_tready(a_rdy),
		.m_axis_output_tdata(d_dat), .m_axis_output_tvalid(d_vld), .m_axis_output_tready(d_rdy)
	);

	//=== Output Reorder ====================================================
	uwire [OUT_WIDTH-1:0]  r_dat;
	uwire  r_vld;
	uwire  r_rdy;
	if(REORDER) begin : genReorder
		input_gen #(
			.DATA_WIDTH(OUT_WIDTH), .FM_SIZE(R_FM_SIZE), .D(R_D), .DIMS(R_DIMS), .COEFS(R_COEFS),
			.I(R_I), .NB(R_NB), .K(R_K), .SKEW(R_SKEW), .Q(R_Q), .G(R_G),
			.PHASE(R_PHASE), .ROW_OR(R_ROW_OR), .ADDR_REG(R_ADDR_REG), .CAP(R_CAP)
		) reorder (
			.clk(ap_clk), .rst,
			.idat(d_dat[R_I*OUT_WIDTH-1:0]), .ivld(d_vld), .irdy(d_rdy),
			.odat(r_dat), .ovld(r_vld), .olst(), .odone(), .ordy(r_rdy)
		);
	end : genReorder
	else begin : genReorderPass
		assign	r_dat = d_dat[OUT_WIDTH-1:0];
		assign	r_vld = d_vld;
		assign	d_rdy = r_rdy;
	end : genReorderPass

	//=== Output Crop =======================================================
	uwire [OUT_WIDTH-1:0]  o_dat;
	if(OCROP_N + OCROP_E + OCROP_S + OCROP_W > 0) begin : genOutputCrop
		crop #(
			.H(OH), .W(OW), .CF(OCF), .DATA_WIDTH(OUT_WIDTH),
			.CROP_N(OCROP_N), .CROP_E(OCROP_E), .CROP_S(OCROP_S), .CROP_W(OCROP_W)
		) output_crop (
			.clk(ap_clk), .rst,
			.irdy(r_rdy), .ivld(r_vld), .idat(r_dat),
			.ordy(m_axis_output_tready), .ovld(m_axis_output_tvalid), .odat(o_dat)
		);
	end : genOutputCrop
	else begin : genOutputPass
		assign	o_dat = r_dat;
		assign	m_axis_output_tvalid = r_vld;
		assign	r_rdy = m_axis_output_tready;
	end : genOutputPass
	assign	m_axis_output_tdata = OUTPUT_STREAM_WIDTH_BA'(o_dat);

`default_nettype wire
endmodule : dotprod
