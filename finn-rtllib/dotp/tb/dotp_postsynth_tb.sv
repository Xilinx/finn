/******************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Self-checking testbench for the post-synthesis simulation of dotp_axi.
 * @details
 *	Simulates the functional netlist of a dense dotp_axi, synthesized out of
 *	context with the generics below (see test_fpgadataflow_dotp_postsynth),
 *	against the integer matrix product. It catches mismatches between the
 *	behavioral models and the DSP primitives of the netlist, such as the
 *	INMODE or OPMODE settings of the DSP58 INT8 mode.
 *
 *	The activation stream replays each input vector for every neuron fold
 *	with tlast on its final synapse fold, as the producer of dotp_axi does.
 *	Valid and ready are random, garbage is driven while valid is low, and the
 *	activation stream idles for GAP cycles after each input vector.
 *	Prints "RESULT PASS checks=<n>", or reports each mismatch, a timeout
 *	and "RESULT FAIL" as $error.
 *****************************************************************************/
module dotp_postsynth_tb #(
	// must match the generics of the synthesized dotp_axi
	int unsigned  PE   = 2,
	int unsigned  SIMD = 8,
	int unsigned  AW   = 6,	// signed activations
	int unsigned  WW   = 4,	// narrow signed weights
	int unsigned  ACCU = 18
);
`default_nettype none

	localparam int unsigned  MW = 4*SIMD, MH = 2*PE, NV = 4;
	// Handshake: idle cycles after each input vector, valid/ready probabilities in percent
	localparam int unsigned  GAP = 40, P_VALID = 60, P_READY = 50;

	localparam int unsigned  SF = MW/SIMD, NF = MH/PE;
	localparam int unsigned  ABITS = (SIMD*AW + 7)/8*8;
	localparam int unsigned  WBITS = (PE*SIMD*WW + 7)/8*8;
	localparam int unsigned  OBITS = (PE*ACCU + 7)/8*8;
	localparam int unsigned  N_BEATS = NV*NF*SF;	// activation and weight beats

	logic  clk = 0;
	always #5ns clk = !clk;
	logic  rst_n = 0;

	//-----------------------------------------------------------------------
	// Stimulus and reference output (integer matrix product)
	int signed  A[NV][MW];
	int signed  W[MH][MW];
	logic [ABITS-1:0]  act[N_BEATS];
	logic [WBITS-1:0]  wgt[N_BEATS];
	logic [OBITS-1:0]  exp_beat[NV*NF];

	initial begin
		automatic int signed  sum;
		for(int v = 0; v < NV; v++)  for(int k = 0; k < MW; k++)  A[v][k] = $urandom_range(0, 2**AW-1) - 2**(AW-1);
		for(int h = 0; h < MH; h++)  for(int k = 0; k < MW; k++)  W[h][k] = $urandom_range(0, 2**WW-2) - (2**(WW-1)-1);

		foreach(act[i])       act[i] = '0;
		foreach(wgt[i])       wgt[i] = '0;
		foreach(exp_beat[i])  exp_beat[i] = '0;
		for(int v = 0; v < NV; v++) begin
			for(int nf = 0; nf < NF; nf++) begin
				for(int sf = 0; sf < SF; sf++) begin
					automatic int unsigned  i = (v*NF + nf)*SF + sf;
					for(int s = 0; s < SIMD; s++)  act[i][s*AW +: AW] = AW'(A[v][sf*SIMD + s]);
					for(int pe = 0; pe < PE; pe++)  for(int s = 0; s < SIMD; s++)
						wgt[i][(pe*SIMD + s)*WW +: WW] = WW'(W[nf*PE + pe][sf*SIMD + s]);
				end
				for(int pe = 0; pe < PE; pe++) begin
					sum = 0;
					for(int k = 0; k < MW; k++)  sum += A[v][k] * W[nf*PE + pe][k];
					exp_beat[v*NF + nf][pe*ACCU +: ACCU] = ACCU'(sum);
				end
			end
		end
		#300ns @(posedge clk) rst_n <= 1;
	end

	//-----------------------------------------------------------------------
	// DUT: the synthesized netlist, without parameters
	logic [ABITS-1:0]  s_dat = '1;
	logic [WBITS-1:0]  w_dat = '1;
	logic  s_vld = 0, s_lst = 0, w_vld = 0, m_rdy = 0;
	uwire  s_rdy, w_rdy, m_vld;
	uwire [OBITS-1:0]  m_dat;

	dotp_axi  dut (
		.ap_clk(clk), .ap_clk2x(1'b0), .ap_rst_n(rst_n),
		.s_axis_weights_tdata(w_dat), .s_axis_weights_tvalid(w_vld), .s_axis_weights_tready(w_rdy),
		.s_axis_input_tdata(s_dat), .s_axis_input_tvalid(s_vld), .s_axis_input_tlast(s_lst),
		.s_axis_input_tready(s_rdy),
		.m_axis_output_tdata(m_dat), .m_axis_output_tvalid(m_vld), .m_axis_output_tready(m_rdy)
	);

	//-----------------------------------------------------------------------
	// Stream drivers: beat i is offered with probability P_VALID and held until accepted
	function automatic logic [ABITS-1:0]  garbage_a();
		for(int b = 0; b < ABITS; b += 8)  garbage_a[b +: 8] = $urandom;
	endfunction
	function automatic logic [WBITS-1:0]  garbage_w();
		for(int b = 0; b < WBITS; b += 8)  garbage_w[b +: 8] = $urandom;
	endfunction

	int unsigned  ai = 0, wi = 0, gap = 0;
	always @(posedge clk) if(rst_n) begin
		automatic int unsigned  an = ai + (s_vld && s_rdy);
		automatic int unsigned  wn = wi + (w_vld && w_rdy);
		if(gap != 0)  gap--;
		if(s_vld && s_rdy && an % (NF*SF) == 0)  gap = GAP;
		ai <= an;
		wi <= wn;

		if(!s_vld || s_rdy) begin
			if(an < N_BEATS && gap == 0 && $urandom_range(99) < P_VALID) begin
				s_vld <= 1;  s_dat <= act[an];  s_lst <= an % SF == SF-1;
			end
			else begin
				s_vld <= 0;  s_dat <= garbage_a();  s_lst <= $urandom;
			end
		end
		if(!w_vld || w_rdy) begin
			if(wn < N_BEATS && $urandom_range(99) < P_VALID) begin
				w_vld <= 1;  w_dat <= wgt[wn];
			end
			else begin
				w_vld <= 0;  w_dat <= garbage_w();
			end
		end
		m_rdy <= $urandom_range(99) < P_READY;
	end

	//-----------------------------------------------------------------------
	// Output checker
	int unsigned  oi = 0, errors = 0;
	always @(posedge clk) if(rst_n && m_vld && m_rdy) begin
		assert(m_dat[PE*ACCU-1:0] === exp_beat[oi][PE*ACCU-1:0]) else begin
			errors++;
			$error("MISMATCH output #%0d (vector %0d, rows %0d..%0d): got %h expected %h",
				oi, oi/NF, (oi%NF)*PE, (oi%NF)*PE + PE-1, m_dat[PE*ACCU-1:0], exp_beat[oi][PE*ACCU-1:0]);
		end
		oi++;
		if(oi == NV*NF) begin
			if(errors == 0)  $display("RESULT PASS checks=%0d", oi);
			else             $error("RESULT FAIL: %0d of %0d output beats differ from the matrix product", errors, oi);
			#50ns $finish;
		end
	end

	initial begin
		#1ms;
		$error("RESULT FAIL: timeout after %0d of %0d output beats", oi, NV*NF);
		$finish;
	end

`default_nettype wire
endmodule : dotp_postsynth_tb
