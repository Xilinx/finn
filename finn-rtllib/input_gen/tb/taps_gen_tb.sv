/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Self-checking testbench of taps_gen and, on the same
 *		specification, the dedicated generators it replaces.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  The specification is a generic nest (MODE 0: NEST_*, PAR_*), the
 *  InnerShuffle transpose (MODE 1: R x J, S elements per beat) or the
 *  depthwise pixel lanes (MODE 2: H, W, CF, KH, KW, SH, SW, DH, DW, L).
 *  DUT 0 is taps_gen, DUT 1 the dedicated module of the mode (input_gen,
 *  inner_shuffle, input_gen_lanes). Atom values are their global input
 *  index. Every output beat (all taps), and for taps_gen/input_gen the
 *  olst/odone flags, are checked against the nest; FULL_RATE checks the
 *  stall-free schedule (read k at max(read k-1 + 1, arrival of its last
 *  atom's input beat) plus a constant), otherwise both handshakes are
 *  randomized (~70% active).
 *****************************************************************************/

module taps_gen_tb #(
	int unsigned  MODE = 0,
	int unsigned  DUT  = 0,
	int unsigned  FRAMES = 3,
	int unsigned  SEED = 1,
	bit  FULL_RATE = 0,

	// MODE 0: generic nest
	int unsigned  NEST_I = 1,
	int unsigned  NEST_FM_SIZE = 1,
	int unsigned  NEST_D = 1,
	int unsigned  NEST_DIM0 = 1, NEST_DIM1 = 1, NEST_DIM2 = 1,
	int unsigned  NEST_DIM3 = 1, NEST_DIM4 = 1, NEST_DIM5 = 1,
	int unsigned  NEST_COEF0 = 0, NEST_COEF1 = 0, NEST_COEF2 = 0,
	int unsigned  NEST_COEF3 = 0, NEST_COEF4 = 0, NEST_COEF5 = 0,
	int unsigned  PAR_P = 1,
	int unsigned  PAR_DIM0 = 1, PAR_DIM1 = 1, PAR_DIM2 = 1,
	int unsigned  PAR_COEF0 = 0, PAR_COEF1 = 0, PAR_COEF2 = 0,

	// MODE 1: InnerShuffle
	int unsigned  R = 8, J = 3, S = 4,

	// MODE 2: pixel lanes
	int unsigned  H = 6, W = 6, CF = 1, KH = 3, KW = 3,
	int unsigned  SH = 1, SW = 1, DH = 1, DW = 1, L = 2,

	// bank mapping and capacity of taps_gen
	int unsigned  NB = 1, K = 1, SKEW = 0, Q = 1,
	int unsigned  CAP = 0
);

	//=== Specification =====================================================
	localparam int unsigned  OH = (H - ((KH-1)*DH + 1))/SH + 1;
	localparam int unsigned  OW = (W - ((KW-1)*DW + 1))/SW + 1;

	localparam int unsigned  I  = MODE == 1? S : MODE == 2? 1 : NEST_I;
	localparam int unsigned  FM_SIZE = MODE == 1? R*J : MODE == 2? H*W*CF : NEST_FM_SIZE;
	localparam int unsigned  D  = MODE == 1? 2 : MODE == 2? 5 : NEST_D;
	localparam int unsigned  P  = MODE == 0? PAR_P : 1;

	typedef int unsigned  nest_t[D];
	typedef int unsigned  par_t[P];
	function automatic nest_t  INIT_DIMS();
		automatic int unsigned  n[6] = '{ NEST_DIM0, NEST_DIM1, NEST_DIM2, NEST_DIM3, NEST_DIM4, NEST_DIM5 };
		automatic int unsigned  s[2] = '{ J, R/S };
		automatic int unsigned  l[5] = '{ OH, OW/L, CF, KH, KW };
		automatic nest_t  a;
		for(int unsigned  i = 0; i < D; i++)  a[i] = MODE == 1? s[i] : MODE == 2? l[i] : n[i];
		return  a;
	endfunction : INIT_DIMS
	function automatic nest_t  INIT_COEFS();
		automatic int unsigned  n[6] = '{ NEST_COEF0, NEST_COEF1, NEST_COEF2, NEST_COEF3, NEST_COEF4, NEST_COEF5 };
		automatic int unsigned  s[2] = '{ 1, S*J };
		automatic int unsigned  l[5] = '{ SH*W*CF, L*SW*CF, 1, DH*W*CF, DW*CF };
		automatic nest_t  a;
		for(int unsigned  i = 0; i < D; i++)  a[i] = MODE == 1? s[i] : MODE == 2? l[i] : n[i];
		return  a;
	endfunction : INIT_COEFS
	function automatic par_t  INIT_PDIMS();
		automatic int unsigned  n[3] = '{ PAR_DIM0, PAR_DIM1, PAR_DIM2 };
		automatic par_t  a;
		for(int unsigned  i = 0; i < P; i++)  a[i] = MODE == 1? S : MODE == 2? L : n[i];
		return  a;
	endfunction : INIT_PDIMS
	function automatic par_t  INIT_PCOEFS();
		automatic int unsigned  n[3] = '{ PAR_COEF0, PAR_COEF1, PAR_COEF2 };
		automatic par_t  a;
		for(int unsigned  i = 0; i < P; i++)  a[i] = MODE == 1? J : MODE == 2? SW*CF : n[i];
		return  a;
	endfunction : INIT_PCOEFS
	localparam nest_t  DIMS   = INIT_DIMS();
	localparam nest_t  COEFS  = INIT_COEFS();
	localparam par_t   PDIMS  = INIT_PDIMS();
	localparam par_t   PCOEFS = INIT_PCOEFS();

	function automatic int unsigned  PROD(int unsigned  sel);
		automatic int unsigned  n = 1;
		if(sel == 0)  foreach(DIMS[i])   n *= DIMS[i];
		else          foreach(PDIMS[i])  n *= PDIMS[i];
		return  n;
	endfunction : PROD
	localparam int unsigned  BEATS = PROD(0);
	localparam int unsigned  B = PROD(1);

	typedef int unsigned  ofs_t[B];
	function automatic ofs_t  INIT_OFS();
		automatic ofs_t  a;
		for(int unsigned  t = 0; t < B; t++) begin
			automatic int unsigned  r = t;
			a[t] = 0;
			for(int  p = P-1; p >= 0; p--) begin
				a[t] += PCOEFS[p] * (r % PDIMS[p]);
				r /= PDIMS[p];
			end
		end
		return  a;
	endfunction : INIT_OFS
	localparam ofs_t  OFS = INIT_OFS();

	localparam int unsigned  ATOM_BITS = 32;
	localparam int unsigned  IN_WORDS  = FRAMES * FM_SIZE / I;
	localparam int unsigned  OUT_TOTAL = FRAMES * BEATS;

	//=== Clock & Reset =====================================================
	logic  clk = 0;
	always #5ns clk = !clk;
	logic  rst = 1;

	//=== DUT ===============================================================
	logic [I-1:0][ATOM_BITS-1:0]  idat;
	logic  ivld;
	uwire  irdy;
	uwire [B-1:0][ATOM_BITS-1:0]  odat;
	uwire  ovld;
	uwire [D-1:0]  olst;
	uwire [D-1:0]  odone;
	logic  ordy;
	localparam bit  CHECK_FLAGS = (DUT == 0) || (MODE == 0);

	if(DUT == 0) begin : genTaps
		taps_gen #(
			.DATA_WIDTH(ATOM_BITS), .I(I), .FM_SIZE(FM_SIZE),
			.D(D), .DIMS(DIMS), .COEFS(COEFS),
			.P(P), .PDIMS(PDIMS), .PCOEFS(PCOEFS), .B(B),
			.NB(NB), .K(K), .SKEW(SKEW), .Q(Q), .CAP(CAP)
		) dut (
			.clk, .rst,
			.idat, .ivld, .irdy,
			.odat, .ovld, .olst, .odone, .ordy
		);
	end : genTaps
	else if(MODE == 0) begin : genInputGen
		input_gen #(
			.DATA_WIDTH(ATOM_BITS), .FM_SIZE(FM_SIZE),
			.D(D), .DIMS(DIMS), .COEFS(COEFS)
		) dut (
			.clk, .rst,
			.idat, .ivld, .irdy,
			.odat, .ovld, .olst, .odone, .ordy
		);
	end : genInputGen
	else if(MODE == 1) begin : genShuffle
		inner_shuffle #(.BITS(ATOM_BITS), .I(R), .J(J), .SIMD(S)) dut (
			.clk, .rst,
			.idat, .ivld, .irdy,
			.odat, .ovld, .ordy
		);
		assign	olst  = 'x;
		assign	odone = 'x;
	end : genShuffle
	else begin : genLanes
		uwire  olast;
		input_gen_lanes #(
			.H(H), .W(W), .CF(CF), .PE(1), .KH(KH), .KW(KW), .SH(SH), .SW(SW), .DH(DH), .DW(DW),
			.L(L), .ELEM_BITS(ATOM_BITS)
		) dut (
			.clk, .rst,
			.idat, .ivld, .irdy,
			.odat, .olast, .ovld, .ordy
		);
		assign	olst  = { 1'bx, olast, 3'bx };
		assign	odone = 'x;
	end : genLanes

	//=== Expected Output ===================================================
	typedef struct {
		int unsigned  base;
		logic [D-1:0]  lst;
		logic [D-1:0]  done;
	} exp_t;
	exp_t  Exp[$];
	initial begin
		for(int unsigned  f = 0; f < FRAMES; f++) begin
			automatic int unsigned  idx[D] = '{ default: 0 };
			repeat(BEATS) begin
				automatic exp_t  e;
				automatic logic  term = 1;
				e.base = f*FM_SIZE;
				for(int  i = D-1; i >= 0; i--) begin
					e.base += COEFS[i]*idx[i];
					e.done[i] = idx[i] == DIMS[i]-1;
					term &= e.done[i];
					e.lst[i] = term;
				end
				Exp.push_back(e);
				for(int  i = D-1; i >= 0; i--) begin
					if(++idx[i] < DIMS[i])  break;
					idx[i] = 0;
				end
			end
		end
	end

	//=== Stimulus & Checking ===============================================
	int unsigned  InCnt  = 0;
	int unsigned  OutCnt = 0;
	int unsigned  Errors = 0;
	int unsigned  Cycle  = 0;
	int unsigned  LastOut = 0;
	int unsigned  FirstOut = 0;

	initial begin
		automatic int unsigned  seed = SEED;
		automatic int unsigned  idle;
		automatic longint  ideal = -(longint'(1) << 40);
		automatic longint  ofs;

		idat = 'x;
		ivld = 0;
		ordy = 0;
		repeat(8) @(posedge clk);
		rst <= 0;

		idle = 0;
		while(idle < 20*FM_SIZE + 1000) begin
			if(FULL_RATE) begin
				ivld <= InCnt < IN_WORDS;
				ordy <= 1;
			end
			else begin
				if(InCnt < IN_WORDS) begin
					ivld <= ($urandom(seed) % 10) < 7;
					seed++;
				end
				else  ivld <= 0;
				ordy <= ($urandom(seed) % 10) < 7;
				seed++;
			end
			for(int unsigned  e = 0; e < I; e++)  idat[e] <= InCnt*I + e;

			@(posedge clk);
			Cycle++;
			if(ivld && irdy)  InCnt++;
			if(ovld && ordy) begin
				if(OutCnt >= OUT_TOTAL) begin
					if(Errors < 5)  $error("Extra output #%0d.", OutCnt);
					Errors++;
				end
				else begin
					automatic exp_t  e = Exp[OutCnt];
					automatic logic  bad = 0;
					automatic int unsigned  last = 0;
					for(int unsigned  t = 0; t < B; t++) begin
						if(odat[t] !== e.base + OFS[t])  bad = 1;
						if(e.base + OFS[t] > last)  last = e.base + OFS[t];
					end
					if(CHECK_FLAGS && ((olst !== e.lst) || (odone !== e.done)))  bad = 1;
					if((DUT == 1) && (MODE == 2) && (olst[3] !== e.lst[3]))  bad = 1;
					if(bad) begin
						if(Errors < 5) begin
							$write("Output #%0d: got", OutCnt);
							for(int unsigned  t = 0; t < B; t++)  $write(" %0d", odat[t]);
							$write(" /%b/%b, expected", olst, odone);
							for(int unsigned  t = 0; t < B; t++)  $write(" %0d", e.base + OFS[t]);
							$display(" /%b/%b", e.lst, e.done);
						end
						Errors++;
					end

					// stall-free: beat k waits only for the input beat of its last atom
					ideal = (ideal + 1 > longint'(last/I))? ideal + 1 : longint'(last/I);
					if(OutCnt == 0) begin
						ofs = Cycle - ideal;
						FirstOut = Cycle;
					end
					else if(FULL_RATE && (DUT == 0) && (Cycle - ideal != ofs)) begin
						if(Errors < 5)  $error("Output #%0d at cycle %0d, %0d cycle(s) behind the stall-free schedule.", OutCnt, Cycle, Cycle - ideal - ofs);
						Errors++;
					end
				end
				OutCnt++;
				LastOut = Cycle;
				idle = 0;
			end
			else  idle++;
		end

		if(InCnt  != IN_WORDS)   begin $error("Accepted %0d of %0d input beats.", InCnt, IN_WORDS); Errors++; end
		if(OutCnt != OUT_TOTAL)  begin $error("Observed %0d of %0d outputs.", OutCnt, OUT_TOTAL); Errors++; end
		$display("RESULT %s MODE=%0d DUT=%0d B=%0d I=%0d DIMS=%p COEFS=%p PDIMS=%p PCOEFS=%p: %0d/%0d out, %0d/%0d in, %0d error(s), cycles %0d..%0d",
			Errors? "FAIL" : "PASS", MODE, DUT, B, I, DIMS, COEFS, PDIMS, PCOEFS, OutCnt, OUT_TOTAL, InCnt, IN_WORDS, Errors, FirstOut, LastOut);
		$finish;
	end

endmodule : taps_gen_tb
