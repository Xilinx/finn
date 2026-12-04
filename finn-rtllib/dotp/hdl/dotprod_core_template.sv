/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Core of a DotProd_rtl layer: the dotprod composition with the
 *		generics of its lowering (finn.custom_op.fpgadataflow.rtl.dotprod_rtl).
 ***************************************************************************/

module $TOP_MODULE_NAME$_core (
	input	logic  ap_clk,
	input	logic  ap_clk2x,
	input	logic  ap_rst_n,

	input	logic [$WEIGHT_BITS$-1:0]  s_axis_weights_tdata,
	input	logic  s_axis_weights_tvalid,
	output	logic  s_axis_weights_tready,

	input	logic [$INPUT_BITS$-1:0]  s_axis_input_tdata,
	input	logic  s_axis_input_tvalid,
	output	logic  s_axis_input_tready,

	output	logic [$OUTPUT_BITS$-1:0]  m_axis_output_tdata,
	output	logic  m_axis_output_tvalid,
	input	logic  m_axis_output_tready
);

	dotprod #(
`ifdef FINN_SIMULATION
		.FORCE_BEHAVIORAL(1),
`endif
`ifdef XILINX_SIMULATOR
		// compressor trees in xsim by the layer's compressorSim, the netlist
		// in synthesis
		.COMPRESSOR_BEHAVIORAL($COMPRESSOR_BEHAVIORAL$),
`endif
$GENERICS$
	) impl (
		.ap_clk, .ap_clk2x, .ap_rst_n,
		.s_axis_weights_tdata, .s_axis_weights_tvalid, .s_axis_weights_tready,
		.s_axis_input_tdata, .s_axis_input_tvalid, .s_axis_input_tready,
		.m_axis_output_tdata, .m_axis_output_tvalid, .m_axis_output_tready
	);

endmodule : $TOP_MODULE_NAME$_core
