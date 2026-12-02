/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Self-checking testbench of window.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  Runs every configuration with both tap selections, "mux" and "shift",
 *  over back-to-back frames of random pixels with random input gaps and
 *  random output backpressure. Each output beat is compared against a
 *  reference im2col of the frame in the documented beat order; odat and
 *  ovld must hold while ordy is low, and no beat may be missing or extra.
 *  A second run without gaps and backpressure checks the throughput: one
 *  cycle per input beat that completes no window, S*NF per window.
 *****************************************************************************/

module window_check #(
	int unsigned  SIMD,
	int unsigned  ELEM_WIDTH,
	int unsigned  H,
	int unsigned  W,
	int unsigned  CF,
	int unsigned  KH,
	int unsigned  KW,
	int unsigned  SH,
	int unsigned  SW,
	int unsigned  DH,
	int unsigned  DW,
	int unsigned  L,
	int unsigned  G,
	int unsigned  NF,
	parameter  SELECT = "mux",
	bit  RANDOM = 1,	// 0: no input gaps nor backpressure, check the cycle count
	int unsigned  FRAMES = 2
)(
	input	logic  clk,
	input	logic  rst,
	output	logic  done = 0,
	output	logic [31:0]  errors,
	output	logic [31:0]  beats
);

	localparam int unsigned  IN_WIDTH  = SIMD * ELEM_WIDTH;
	localparam int unsigned  OUT_WIDTH = L * G * KH * IN_WIDTH;
	localparam int unsigned  S  = KW / G;
	localparam int unsigned  OH = (H - (KH-1)*DH - 1)/SH + 1;
	localparam int unsigned  OW = (W - (KW-1)*DW - 1)/SW + 1;
	localparam int unsigned  IN_BEATS = FRAMES * H * W * CF;
	localparam int unsigned  WINDOWS  = FRAMES * OH * (OW/L) * CF;
	localparam int unsigned  CYCLES_MAX = IN_BEATS - WINDOWS + WINDOWS*S*NF + 2;

	typedef logic [IN_WIDTH-1:0]  pix_t;
	typedef logic [OUT_WIDTH-1:0]  beat_t;

	logic [IN_WIDTH-1:0]  idat = 'x;
	logic  ivld = 0;
	uwire  irdy;
	uwire [OUT_WIDTH-1:0]  odat;
	uwire  ovld;
	logic  ordy = 0;

	window #(
		.SIMD(SIMD), .ELEM_WIDTH(ELEM_WIDTH), .H(H), .W(W), .CF(CF),
		.KH(KH), .KW(KW), .SH(SH), .SW(SW), .DH(DH), .DW(DW),
		.L(L), .G(G), .NF(NF), .SELECT(SELECT)
	) dut (
		.clk, .rst,
		.idat, .ivld, .irdy,
		.odat, .ovld, .ordy
	);

	pix_t  img[FRAMES][H][W][CF];
	beat_t  exp_q[$];
	bit  ready = 0;	// reference built

	initial begin
		foreach(img[f, h, w, c]) begin
			for(int unsigned  s = 0; s < SIMD; s++)  img[f][h][w][c][s*ELEM_WIDTH +: ELEM_WIDTH] = $urandom;
		end
		// reference im2col in the beat order of window
		for(int unsigned  f = 0; f < FRAMES; f++) begin
			for(int unsigned  oh = 0; oh < OH; oh++) begin
				for(int unsigned  m = 0; m < OW/L; m++) begin
					for(int unsigned  c = 0; c < CF; c++) begin
						for(int unsigned  n = 0; n < NF; n++) begin
							for(int unsigned  j = 0; j < S; j++) begin
								automatic beat_t  b;
								for(int unsigned  l = 0; l < L; l++) begin
									for(int unsigned  g = 0; g < G; g++) begin
										for(int unsigned  kh = 0; kh < KH; kh++) begin
											automatic int unsigned  h = oh*SH + kh*DH;
											automatic int unsigned  w = (m*L + l)*SW + (j*G + g)*DW;
											b[((l*G + g)*KH + kh)*IN_WIDTH +: IN_WIDTH] = img[f][h][w][c];
										end
									end
								end
								exp_q.push_back(b);
							end
						end
					end
				end
			end
		end
		ready = 1;
	end

	// input: random gaps, valid held until accepted
	int unsigned  InCnt = 0;
	always_ff @(posedge clk) begin
		if(ivld && irdy)  InCnt <= InCnt + 1;
	end
	initial begin
		wait(ready);
		@(negedge clk iff !rst);
		for(int unsigned  i = 0; i < IN_BEATS; i++) begin
			automatic int unsigned  f = i / (H*W*CF);
			automatic int unsigned  h = (i / (W*CF)) % H;
			automatic int unsigned  w = (i / CF) % W;
			automatic int unsigned  c = i % CF;
			idat = img[f][h][w][c];
			ivld = !RANDOM || ($urandom_range(0, 9) < 7);
			forever begin
				@(negedge clk);
				if(InCnt == i+1)  break;
				if(!ivld)  ivld = $urandom_range(0, 9) < 7;
			end
		end
		ivld = 0;
		idat = 'x;
	end

	// output: random backpressure, hold while stalled, compare in order
	always_ff @(negedge clk)  ordy <= !RANDOM || ($urandom_range(0, 9) < 6);

	// cycles from the first input to the last output beat
	int unsigned  Cycle = 0;
	int unsigned  First = 0;
	always_ff @(posedge clk) begin
		Cycle <= Cycle + 1;
		if(ivld && irdy && (InCnt == 0))  First <= Cycle;
	end

	logic [31:0]  Errors = 0;
	logic [31:0]  Beats = 0;
	logic  Held = 0;
	beat_t  HeldDat = 'x;
	always_ff @(posedge clk) begin
		if(!rst) begin
			if(Held && (!ovld || (odat !== HeldDat))) begin
				Errors <= Errors + 1;
				$error("%m: output changed while stalled");
			end
			Held <= ovld && !ordy;
			HeldDat <= odat;
			if(ovld && ordy) begin
				Beats <= Beats + 1;
				if(exp_q.size() == 0) begin
					Errors <= Errors + 1;
					$error("%m: extra output beat %h", odat);
				end
				else begin
					automatic beat_t  e = exp_q.pop_front();
					if(!RANDOM && (exp_q.size() == 0)) begin
						if(Cycle - First > CYCLES_MAX) begin
							Errors <= Errors + 1;
							$error("%m: %0d cycles, stall-free bound %0d", Cycle - First, CYCLES_MAX);
						end
						else  $display("%m: %0d cycles, bound %0d", Cycle - First, CYCLES_MAX);
					end
					if(odat !== e) begin
						Errors <= Errors + 1;
						if(Errors < 5)  $error("%m: beat %0d is %h, expected %h", Beats, odat, e);
					end
				end
			end
		end
	end
	always_ff @(posedge clk)  done <= ready && (InCnt == IN_BEATS) && (exp_q.size() == 0);
	assign	errors = Errors;
	assign	beats = Beats;

endmodule : window_check


module window_tb;

	logic  clk = 0;
	always #5ns clk = !clk;
	logic  rst = 1;

	// SIMD, ELEM_WIDTH, H, W, CF, KH, KW, SH, SW, DH, DW, L, G, NF
	localparam int unsigned  N_CFG = 17;
	uwire [4*N_CFG-1:0]  done;
	uwire [31:0]  errors[4*N_CFG];
	uwire [31:0]  beats[4*N_CFG];

`define WINDOW_CHECK(ID, NAME, _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf, _sel, _rnd) \
	window_check #( \
		.SIMD(_simd), .ELEM_WIDTH(_ew), .H(_h), .W(_w), .CF(_cf), .KH(_kh), .KW(_kw), \
		.SH(_sh), .SW(_sw), .DH(_dh), .DW(_dw), .L(_l), .G(_g), .NF(_nf), .SELECT(_sel), .RANDOM(_rnd) \
	) NAME (.clk, .rst, .done(done[ID]), .errors(errors[ID]), .beats(beats[ID]));
`define WINDOW_CFG(ID, _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf) \
	`WINDOW_CHECK(4*ID,   chk``ID``_mux,         _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf, "mux",   1) \
	`WINDOW_CHECK(4*ID+1, chk``ID``_shift,       _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf, "shift", 1) \
	`WINDOW_CHECK(4*ID+2, chk``ID``_mux_rate,    _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf, "mux",   0) \
	`WINDOW_CHECK(4*ID+3, chk``ID``_shift_rate,  _simd, _ew, _h, _w, _cf, _kh, _kw, _sh, _sw, _dh, _dw, _l, _g, _nf, "shift", 0)

	`WINDOW_CFG( 0, 2, 4,  6,  7,  1, 3, 3, 1, 1, 1, 1, 1, 3, 1)	// 3x3, whole window per beat
	`WINDOW_CFG( 1, 2, 4,  5,  6,  3, 3, 3, 1, 1, 1, 1, 1, 1, 2)	// column sub-beats, replay
	`WINDOW_CFG( 2, 2, 4,  7,  7,  2, 3, 3, 2, 2, 1, 1, 1, 3, 1)	// stride 2
	`WINDOW_CFG( 3, 2, 4,  8,  8,  2, 3, 3, 1, 1, 2, 2, 1, 1, 1)	// dilation 2
	`WINDOW_CFG( 4, 2, 4,  5,  6,  1, 3, 3, 1, 1, 1, 1, 2, 3, 1)	// 2 lanes
	`WINDOW_CFG( 5, 2, 4,  5, 10,  4, 3, 3, 1, 1, 1, 1, 4, 1, 3)	// 4 lanes, sub-beats, replay
	`WINDOW_CFG( 6, 2, 4,  7,  9,  2, 3, 3, 2, 2, 1, 1, 2, 3, 1)	// lanes with stride 2
	`WINDOW_CFG( 7, 2, 4,  6,  8,  3, 2, 2, 2, 2, 1, 1, 2, 2, 1)	// non-overlapping 2x2/2, lanes
	`WINDOW_CFG( 8, 2, 4,  3,  4,  2, 1, 1, 1, 1, 1, 1, 1, 1, 2)	// 1x1
	`WINDOW_CFG( 9, 2, 4,  2,  9,  1, 1, 5, 1, 1, 1, 1, 1, 1, 1)	// 1x5
	`WINDOW_CFG(10, 2, 4,  7,  5,  2, 5, 3, 1, 1, 1, 1, 1, 3, 1)	// 5x3
	`WINDOW_CFG(11, 1, 4,  5, 10,  1, 3, 3, 1, 1, 1, 2, 3, 1, 1)	// dilation 2 with 3 lanes
	`WINDOW_CFG(12, 4, 8,  4, 70,  4, 3, 3, 1, 1, 1, 1, 1, 3, 1)	// block row buffers
	`WINDOW_CFG(13, 1, 4,  4,  5, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1)	// LUTRAM tap segments
	`WINDOW_CFG(14, 2, 4,  6,  8,  2, 3, 3, 1, 1, 1, 1, 2, 1, 2)	// 2 lanes, column sub-beats, replay
	`WINDOW_CFG(15, 2, 4,  4,  9,  2, 2, 4, 1, 1, 1, 1, 2, 2, 2)	// 2 of 4 columns per sub-beat, 2 lanes, replay
	`WINDOW_CFG(16, 2, 4,  2, 14,  1, 1, 6, 1, 1, 1, 2, 1, 2, 1)	// 2 of 6 columns per sub-beat, dilation 2

`undef WINDOW_CFG
`undef WINDOW_CHECK

	initial begin
		automatic int unsigned  err = 0;
		automatic int unsigned  cnt = 0;
		repeat(4) @(posedge clk);
		rst <= 0;
		fork
			wait(&done);
			begin
				#2ms;
				$error("Timeout: done = %b", done);
			end
		join_any
		repeat(2) @(posedge clk);
		for(int unsigned  i = 0; i < 4*N_CFG; i++) begin
			err += errors[i];
			cnt += beats[i];
			if(errors[i] != 0)  $display("config %0d %s%s: %0d errors", i/4, i%2? "shift" : "mux", i%4 > 1? " (rate)" : "", errors[i]);
		end
		if((err == 0) && (&done))  $display("WINDOW_TB PASS: %0d configurations x 2 selections x (random, rate), %0d output beats", N_CFG, cnt);
		else                       $display("WINDOW_TB FAIL: %0d errors", err);
		$finish;
	end

endmodule : window_tb
