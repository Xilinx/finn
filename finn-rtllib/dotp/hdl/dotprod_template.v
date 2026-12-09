/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Verilog top of a DotProd_rtl layer for module references in block
 *		designs, around the generated SystemVerilog core $TOP_MODULE_NAME$_core.
 ***************************************************************************/

module $TOP_MODULE_NAME$ (
	(* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF in1_V:in0_V:out0_V, ASSOCIATED_RESET ap_rst_n" *)
	(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk CLK" *)
	input	ap_clk,
	(* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET ap_rst_n" *)
	(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk2x CLK" *)
	input	ap_clk2x,
	(* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
	input	ap_rst_n,

	input	[$WEIGHT_BITS$-1:0]  in1_V_TDATA,
	input	in1_V_TVALID,
	output	in1_V_TREADY,

	input	[$INPUT_BITS$-1:0]  in0_V_TDATA,
	input	in0_V_TVALID,
	output	in0_V_TREADY,

	output	[$OUTPUT_BITS$-1:0]  out0_V_TDATA,
	output	out0_V_TVALID,
	input	out0_V_TREADY
);

	$TOP_MODULE_NAME$_core core (
		.ap_clk(ap_clk), .ap_clk2x(ap_clk2x), .ap_rst_n(ap_rst_n),
		.s_axis_weights_tdata(in1_V_TDATA), .s_axis_weights_tvalid(in1_V_TVALID), .s_axis_weights_tready(in1_V_TREADY),
		.s_axis_input_tdata(in0_V_TDATA), .s_axis_input_tvalid(in0_V_TVALID), .s_axis_input_tready(in0_V_TREADY),
		.m_axis_output_tdata(out0_V_TDATA), .m_axis_output_tvalid(out0_V_TVALID), .m_axis_output_tready(out0_V_TREADY)
	);

endmodule // $TOP_MODULE_NAME$
