/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	InnerShuffle top: AXI-Stream interface around the SystemVerilog
 *		core (Verilog for module references in block designs).
 *****************************************************************************/
module $TOP_MODULE_NAME$(
(* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF in0_V:out0_V, ASSOCIATED_RESET = ap_rst_n" *)
(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk CLK" *)
input	ap_clk,
(* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
input	ap_rst_n,

// -- AXIS input ------------------
output	in0_V_TREADY,
input	in0_V_TVALID,
input	[$STREAM_BITS$-1:0]  in0_V_TDATA,

// -- AXIS output ------------------
input	out0_V_TREADY,
output	out0_V_TVALID,
output	[$STREAM_BITS$-1:0]  out0_V_TDATA
);

$TOP_MODULE_NAME$_core core (
	.ap_clk(ap_clk), .ap_rst_n(ap_rst_n),
	.in0_V_TREADY(in0_V_TREADY), .in0_V_TVALID(in0_V_TVALID), .in0_V_TDATA(in0_V_TDATA),
	.out0_V_TREADY(out0_V_TREADY), .out0_V_TVALID(out0_V_TVALID), .out0_V_TDATA(out0_V_TDATA)
);

endmodule
