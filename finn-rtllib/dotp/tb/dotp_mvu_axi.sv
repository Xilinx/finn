/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Composition of dotp_axi with the interface of mvu_vvu_axi for
 *		the equivalence check against finn-rtllib/mvu.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 * @details
 *	dotp_axi leaves the accumulation length to the producer of its
 *	activation stream. This composition adds the activation replay and
 *	output reordering of mvu_vvu_axi around it, with the very modules
 *	mvu_vvu_axi uses, so that a comparison isolates the dot-product part:
 *	 - TH = 1: replay_buffer (finn-rtllib/mvu) replaying SF activation beats
 *	   NF times (MVU) or passing them through (VVU), its olast as tlast;
 *	 - TH > 1: input_gen with the nest (NF, SF, TH) / (0, 1, SF), tlast on
 *	   the final SF step, and input_gen reordering the outputs (TH, NF) /
 *	   (1, TH) to FINN's layout.
 *	The DotProd composition (R5) generates its own wrapper; this module
 *	belongs to the equivalence testbench dotp_mvu_tb and the out-of-context
 *	comparison only.
 ***************************************************************************/

module dotp_mvu_axi #(
	bit  IS_MVU,
	int unsigned  VERSION,	// 1: DSP48E1, 2: DSP48E2, 3: DSP58

	int unsigned  MW,
	int unsigned  MH,
	int unsigned  PE,
	int unsigned  SIMD,
	int unsigned  SEGMENTLEN = 0,

	int unsigned  ACTIVATION_WIDTH,
	int unsigned  WEIGHT_WIDTH,
	int unsigned  ACCU_WIDTH,
	bit  NARROW_WEIGHTS     = 0,
	bit  SIGNED_ACTIVATIONS = 0,

	int unsigned  TH = 1,
	int unsigned  WSIMD = PE*SIMD,
	int unsigned  N_DCPL_STAGES = 2,

	bit  PUMPED_COMPUTE = 0,
	bit  FORCE_BEHAVIORAL = 0,
	bit  M_REG_LUT = 1,	// unused, interface compatibility with mvu_vvu_axi

	localparam int unsigned  WEIGHT_STREAM_WIDTH    = (TH > 1? WSIMD : PE*SIMD) * WEIGHT_WIDTH,
	localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = (WEIGHT_STREAM_WIDTH + 7)/8 * 8,
	localparam int unsigned  INPUT_STREAM_WIDTH     = (IS_MVU? 1 : PE) * SIMD * ACTIVATION_WIDTH,
	localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (INPUT_STREAM_WIDTH  + 7)/8 * 8,
	localparam int unsigned  OUTPUT_STREAM_WIDTH    = PE*ACCU_WIDTH,
	localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (OUTPUT_STREAM_WIDTH + 7)/8 * 8
)(
	input	logic  ap_clk,
	input	logic  ap_clk2x,
	input	logic  ap_rst_n,

	input	logic [WEIGHT_STREAM_WIDTH_BA-1:0]  s_axis_weights_tdata,
	input	logic  s_axis_weights_tvalid,
	output	logic  s_axis_weights_tready,

	input	logic [INPUT_STREAM_WIDTH_BA-1:0]  s_axis_input_tdata,
	input	logic  s_axis_input_tvalid,
	output	logic  s_axis_input_tready,

	output	logic [OUTPUT_STREAM_WIDTH_BA-1:0]  m_axis_output_tdata,
	output	logic  m_axis_output_tvalid,
	input	logic  m_axis_output_tready
);
`default_nettype none

	localparam int unsigned  SF = MW/SIMD;
	localparam int unsigned  NF = MH/PE;
	uwire  rst = !ap_rst_n;

	//=== Activation Replay =================================================
	uwire [INPUT_STREAM_WIDTH-1:0]  adat;
	uwire  avld;
	uwire  ardy;
	uwire  alst;
	if(TH == 1) begin : genReplay
		replay_buffer #(.LEN(SF), .REP(IS_MVU? NF : 1), .W(INPUT_STREAM_WIDTH)) replay (
			.clk(ap_clk), .rst,
			.ivld(s_axis_input_tvalid), .irdy(s_axis_input_tready), .idat(s_axis_input_tdata[INPUT_STREAM_WIDTH-1:0]),
			.ovld(avld), .ordy(ardy), .odat(adat), .olast(alst), .ofin()
		);
	end : genReplay
	else begin : genReplayTiled
		uwire [2:0]  done;
		input_gen #(
			.DATA_WIDTH(INPUT_STREAM_WIDTH),
			.FM_SIZE(SF * TH),
			.D(3), .DIMS('{NF, SF, TH}), .COEFS('{0, 1, SF})
		) replay (
			.clk(ap_clk), .rst,
			.idat(s_axis_input_tdata[INPUT_STREAM_WIDTH-1:0]), .ivld(s_axis_input_tvalid), .irdy(s_axis_input_tready),
			.odat(adat), .ovld(avld), .olst(), .odone(done), .ordy(ardy)
		);
		assign	alst = done[1];
	end : genReplayTiled

	//=== Dot Products ======================================================
	uwire [OUTPUT_STREAM_WIDTH_BA-1:0]  pdat;
	uwire  pvld;
	uwire  prdy;
	dotp_axi #(
		.VERSION(VERSION),
		.ACTIVATION_BROADCASTING(IS_MVU),
		.PE(PE), .SIMD(SIMD),
		.SEGMENTLEN(SEGMENTLEN),
		.ACTIVATION_WIDTH(ACTIVATION_WIDTH), .WEIGHT_WIDTH(WEIGHT_WIDTH), .ACCU_WIDTH(ACCU_WIDTH),
		.NARROW_WEIGHTS(NARROW_WEIGHTS), .SIGNED_ACTIVATIONS(SIGNED_ACTIVATIONS),
		.TH(TH), .WSIMD(WSIMD), .N_DCPL_STAGES(N_DCPL_STAGES),
		.PUMPED_COMPUTE(PUMPED_COMPUTE),
		.FORCE_BEHAVIORAL(FORCE_BEHAVIORAL)
	) core (
		.ap_clk, .ap_clk2x, .ap_rst_n,
		.s_axis_weights_tdata, .s_axis_weights_tvalid, .s_axis_weights_tready,
		.s_axis_input_tdata(adat), .s_axis_input_tvalid(avld), .s_axis_input_tready(ardy), .s_axis_input_tlast(alst),
		.m_axis_output_tdata(pdat), .m_axis_output_tvalid(pvld), .m_axis_output_tready(prdy)
	);

	//=== Output Reordering =================================================
	if(TH == 1) begin : genOutput
		assign	m_axis_output_tdata = pdat;
		assign	m_axis_output_tvalid = pvld;
		assign	prdy = m_axis_output_tready;
	end : genOutput
	else begin : genOutputTiled
		// compute order (nf, th) to FINN's layout (th, nf)
		input_gen #(
			.DATA_WIDTH(OUTPUT_STREAM_WIDTH_BA),
			.FM_SIZE(NF * TH),
			.D(2), .DIMS('{TH, NF}), .COEFS('{1, TH})
		) reorder (
			.clk(ap_clk), .rst,
			.idat(pdat), .ivld(pvld), .irdy(prdy),
			.odat(m_axis_output_tdata), .ovld(m_axis_output_tvalid), .olst(), .odone(), .ordy(m_axis_output_tready)
		);
	end : genOutputTiled

`default_nettype wire
endmodule : dotp_mvu_axi
