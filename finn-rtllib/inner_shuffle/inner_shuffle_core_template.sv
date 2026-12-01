/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	InnerShuffle core: the (I, J) -> (J, I) transpose of SIMD
 *		elements per beat by input_gen with SIMD parallel taps, its
 *		bank mapping, phase and capacity from finn.util.taps.
 *****************************************************************************/
module $TOP_MODULE_NAME$_core (
	input	logic  ap_clk,
	input	logic  ap_rst_n,

	output	logic  in0_V_TREADY,
	input	logic  in0_V_TVALID,
	input	logic [$STREAM_BITS$-1:0]  in0_V_TDATA,

	input	logic  out0_V_TREADY,
	output	logic  out0_V_TVALID,
	output	logic [$STREAM_BITS$-1:0]  out0_V_TDATA
);

	input_gen #(
		.DATA_WIDTH($WIDTH$), .FM_SIZE($FM_SIZE$),
		.D($D$), .DIMS($DIMS$), .COEFS($COEFS$),
		.I($I$), .P($P$), .PDIMS($PDIMS$), .PCOEFS($PCOEFS$), .B($B$),
		.NB($NB$), .K($K$), .SKEW($SKEW$), .Q($Q$), .G($G$),
		.PHASE($PHASE$), .ROW_OR($ROW_OR$), .ADDR_REG($ADDR_REG$), .CAP($CAP$)
	) impl (
		.clk(ap_clk), .rst(!ap_rst_n),
		.idat(in0_V_TDATA), .ivld(in0_V_TVALID), .irdy(in0_V_TREADY),
		.odat(out0_V_TDATA), .ovld(out0_V_TVALID), .olst(), .odone(), .ordy(out0_V_TREADY)
	);

endmodule : $TOP_MODULE_NAME$_core
