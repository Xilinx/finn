/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Input generator with parallel taps driven by a perfect loop nest.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  Reads a linear input stream into a circular buffer and replays it along
 *  a loop nest with B taps per output beat:
 *
 *    for(i0 < DIMS[0]) ... for(i_{D-1} < DIMS[D-1])
 *      emit( concat_t buf[base + OFS[t]] ),  base = sum_i COEFS[i]*i_i,
 *
 *  the tap offsets OFS[t] = sum_p PCOEFS[p]*j_p ranging over PDIMS (tap index
 *  t in mixed radix, outermost first, B = prod PDIMS). Addresses count atoms,
 *  the reordering granule (a SIMD word, a pixel or an element); an input beat
 *  carries I consecutive atoms. FM_SIZE atoms make a frame, the period of the
 *  input stream. olst exposes the level-completion cascade term[D-1:0] and
 *  odone the per-level exhaustion flags done[D-1:0] of each output beat.
 *
 *  With B = I = 1, the buffer is one memory sized for stall-free streaming at
 *  elaboration. Otherwise, it is NB banks of one atom, atom a living in
 *    bank (floor(a/K) + SKEW*(floor(a/(K*NB*Q)) mod G)) mod NB,
 *    row  floor(a/(K*NB))*K + a mod K,
 *  a mapping the code generator proves conflict-free for the nest, together
 *  with the capacity CAP. The taps of a beat then lie in banks at constant
 *  offsets from the bank of tap 0, so that a rotation routes the bank
 *  outputs to the taps. The row a bank reads is the row of the read pointer
 *  plus an offset tabulated per bank over a phase of the read pointer, the
 *  digits selected by PHASE (bit 0: r, 1: ml, 2: qr, 3: hs); the code
 *  generator proves that the phase determines these offsets for the nest.
 *  For I = NB, an input beat fills one row, rotated by the skew digit, i.e.
 *  by fewer than G banks.
 *
 *  Control: one set of nest counters, a read pointer Rp and a free pointer
 *  tracked as a capacity count. A beat issues once its last atom is
 *  written. Its taps pass a read pipeline that advances on a common step,
 *  so that it holds its contents while the consumer stalls: registered bank
 *  addresses (banked with ADDR_REG only), memory read latch, memory output
 *  register (banked only), output register. Atoms are freed once the beat
 *  read them. Buffers deeper than READ_AHEAD_DEPTH become memory cascades whose
 *  read pipeline must run freely, so reads are issued against credits into
 *  a small queue behind it.
 *
 *  Used by the DotProd composition (finn-rtllib/dotp/hdl/dotprod.sv: the
 *  read nest, the TH replay and the output reordering), the RTL eltwise core
 *  (constant replay) and Where (finn-rtllib/where), all with B = I = 1;
 *  the buffer sizing is mirrored in Python by
 *  finn.util.input_gen.input_gen_buffer_depth().
 *****************************************************************************/

module input_gen #(
	int unsigned  DATA_WIDTH,	// atom width
	int unsigned  FM_SIZE,	// atoms per frame
	int unsigned  D,
	int unsigned  DIMS[D],
	int unsigned  COEFS[D],
	int unsigned  I = 1,	// atoms per input beat
	int unsigned  P = 1,	// parallel tap dimensions
	int unsigned  PDIMS[P]  = '{ default: 1 },
	int unsigned  PCOEFS[P] = '{ default: 0 },
	int unsigned  B = 1,	// taps per beat, prod(PDIMS)
	// bank mapping and capacity (B > 1 or I > 1), see above
	int unsigned  NB = 1,
	int unsigned  K  = 1,
	bit  SKEW = 0,
	int unsigned  Q  = 1,
	int unsigned  G  = 0,	// skew modulus, 0: NB
	int unsigned  PHASE = 2,	// digits indexing the per-bank row offsets
	bit  ROW_OR = 0,	// row offsets never carry into the row of the read pointer
	bit  ADDR_REG = 0,	// register the bank addresses ahead of the memory
	int unsigned  CAP = 0,
	parameter  RAM_STYLE = "auto",	// buffer implementation hint (Vivado RAM_STYLE)
	int unsigned  READ_AHEAD_DEPTH = 262144	// deeper memories read ahead into a queue
)(
	input	logic  clk,
	input	logic  rst,

	// Input Stream
	input	logic [I-1:0][DATA_WIDTH-1:0]  idat,
	input	logic  ivld,
	output	logic  irdy,

	// Output Stream
	output	logic [B-1:0][DATA_WIDTH-1:0]  odat,
	output	logic  ovld,
	output	logic [D-1:0]  olst,
	output	logic [D-1:0]  odone,
	input	logic  ordy
);

`default_nettype none

	localparam bit  BANKED = (B > 1) || (I > 1) || (NB > 1);

	//=== Parameter Validation ==============================================
	function automatic int unsigned  PROD_PDIMS();
		automatic int unsigned  n = 1;
		foreach(PDIMS[p])  n *= PDIMS[p];
		return  n;
	endfunction : PROD_PDIMS
	initial begin
		if(D == 0) begin
			$error("%m: D must be at least 1.");
			$finish;
		end
		foreach(DIMS[i]) begin
			if(DIMS[i] == 0) begin
				$error("%m: DIMS[%0d] must be positive.", i);
				$finish;
			end
		end
		if(PROD_PDIMS() != B) begin
			$error("%m: B=%0d does not match prod(PDIMS)=%0d.", B, PROD_PDIMS());
			$finish;
		end
		if(BANKED) begin
			if((NB < B) || (NB < I)) begin
				$error("%m: NB=%0d must cover B=%0d taps and I=%0d input atoms.", NB, B, I);
				$finish;
			end
			if((I > 1) && ((K != 1) || (NB % I != 0) || (FM_SIZE % I != 0))) begin
				$error("%m: I > 1 needs K = 1, I | NB and I | FM_SIZE.");
				$finish;
			end
			if(CAP == 0) begin
				$error("%m: The banked buffer needs its capacity CAP.");
				$finish;
			end
		end
	end

	//=== Elaboration-Time Nest Computations ================================
	// Parent coefficient per level (W in the HLS Nest<> encoding):
	// W[0] = FM_SIZE, W[i>0] = COEFS[i-1].
	typedef int unsigned  w_arr_t[D+1];
	function automatic w_arr_t  INIT_W();
		automatic w_arr_t  a;
		a[0] = FM_SIZE;
		for(int unsigned  i = 0; i < D; i++)  a[i+1] = COEFS[i];
		return  a;
	endfunction : INIT_W
	localparam w_arr_t  W = INIT_W();

	// Free-pointer rewind of level i if it were responsible for the free
	// pointer, built inside out (Nest<true, ...>::fp_rewind of the HLS
	// input_gen<>).
	function automatic w_arr_t  INIT_FW_IF_R();
		automatic w_arr_t  a;
		a[D] = 0;
		for(int  i = D-1; i >= 0; i--) begin
			automatic int unsigned  fw = (DIMS[i]-1) * COEFS[i] + a[i+1];
			a[i] = (COEFS[i] > 0) && (fw <= W[i])? fw : 0;
		end
		return  a;
	endfunction : INIT_FW_IF_R
	localparam w_arr_t  FW_IF_R = INIT_FW_IF_R();

	// R_FLAG[i]: level i advances the free pointer in lockstep with its
	// iterations, which never carries it beyond its period W[i].
	typedef bit  r_flag_arr_t[D+1];
	function automatic r_flag_arr_t  INIT_R_FLAG();
		automatic r_flag_arr_t  a;
		a[0] = 1;
		for(int unsigned  i = 1; i <= D; i++) begin
			a[i] = a[i-1] && (COEFS[i-1] > 0)
				&& ((DIMS[i-1]-1) * COEFS[i-1] + FW_IF_R[i] <= W[i-1]);
		end
		return  a;
	endfunction : INIT_R_FLAG
	localparam r_flag_arr_t  R_FLAG = INIT_R_FLAG();

	// Read-pointer increment when level i completes (index D: innermost).
	typedef int  inc_arr_t[D+1];
	function automatic inc_arr_t  INIT_RP_INC();
		automatic inc_arr_t  a;
		automatic int unsigned  rw = 0;	// cumulative rewind, built inside out
		for(int  i = D; i >= 0; i--) begin
			if(i < int'(D))  rw = (DIMS[i]-1) * COEFS[i] + rw;
			a[i] = int'(W[i]) - int'(rw);
		end
		return  a;
	endfunction : INIT_RP_INC
	localparam inc_arr_t  TERMINAL_RP_INC = INIT_RP_INC();

	// Negated free-pointer increment when level i completes, for direct use
	// in the negated capacity count (index D: innermost).
	function automatic inc_arr_t  INIT_FP_INC();
		automatic inc_arr_t  a;
		automatic int unsigned  fw = 0;	// cumulative rewind, built inside out
		for(int  i = D; i >= 0; i--) begin
			if(i < int'(D))  fw = R_FLAG[i+1]? (DIMS[i]-1) * COEFS[i] + fw : 0;
			a[i] = R_FLAG[i]? int'(fw) - int'(W[i]) : 0;
		end
		return  a;
	endfunction : INIT_FP_INC
	localparam inc_arr_t  TERMINAL_FP_INC = INIT_FP_INC();

	// Tap offsets, tap index in mixed radix of PDIMS (outermost first).
	typedef int unsigned  ofs_arr_t[B];
	function automatic ofs_arr_t  INIT_OFS();
		automatic ofs_arr_t  a;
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
	localparam ofs_arr_t  OFS = INIT_OFS();
	function automatic int unsigned  INIT_OFS_MAX();
		automatic int unsigned  m = 0;
		foreach(OFS[t])  if(OFS[t] > m)  m = OFS[t];
		return  m;
	endfunction : INIT_OFS_MAX
	localparam int unsigned  OFS_MAX = INIT_OFS_MAX();

	//=== Stall-Free Sizing of the Single Memory ============================
	// The larger of the maximum backward read-pointer retraction and the
	// maximum read-free pointer gap.
	function automatic int unsigned  INIT_MAX_OCCUPANCY();
		automatic int unsigned  m  = 0;
		automatic int unsigned  rw = 0;
		automatic int unsigned  fw = 0;
		for(int unsigned  i = 0; i < D; i++) begin
			automatic int  t = -TERMINAL_RP_INC[i];
			if(t > int'(m))  m = t;
		end
		for(int  i = D-1; i >= 0; i--) begin
			rw = (DIMS[i]-1) * COEFS[i] + rw;
			fw = R_FLAG[i+1]? (DIMS[i]-1) * COEFS[i] + fw : 0;
			if(rw - fw > m)  m = rw - fw;
		end
		return  m;
	endfunction : INIT_MAX_OCCUPANCY

	// Unit: one iteration of the deepest free-pointer level q (R_FLAG[q]=1,
	// R_FLAG[q+1]=0). Between units, the free pointer jumps by
	// -TERMINAL_FP_INC[l+1] (carry into level l<q) or -TERMINAL_FP_INC[0]
	// (frame). Joiner J = jump - Pq, i.e. free-pointer progress minus read
	// cycles spent; the worst lead is a max-subarray over the joiners.
	typedef struct { longint  tot, pre, suf, best; } blk_t;
	localparam longint  BLK_NEG = -(longint'(1) << 60);
	function automatic longint  max2(longint  a, longint  b);  return  a < b? b : a;  endfunction
	function automatic blk_t  compose(blk_t  b, longint  n, longint  j);
		automatic blk_t  r = b;
		if(n > 1) begin
			r.tot  = n*b.tot + (n-1)*j;
			r.pre  = b.pre + max2(0, (n-1)*(b.tot+j));
			r.suf  = b.suf + max2(0, (n-1)*(b.tot+j));
			r.best = max2(b.best, b.suf + j + b.pre + max2(0, (n-2)*(b.tot+j)));
		end
		return  r;
	endfunction : compose
	function automatic longint  INIT_THROUGHPUT_OCC();
		automatic int      q = 0;
		automatic longint  pq = 1, delta = 0, gapq = 0, u, jf, cyc;
		automatic blk_t    bp = '{0, 0, 0, BLK_NEG};
		automatic blk_t    bn = '{0, 0, 0, BLK_NEG};
		for(int i = 0; i <= D; i++)  if(R_FLAG[i])  q = i;
		for(int i = D-1; i >= q; i--) begin
			delta += (DIMS[i]-1) * max2(0, longint'(COEFS[i]) - pq);
			gapq  += (DIMS[i]-1) * COEFS[i];
			pq    *= DIMS[i];
		end
		u = delta + pq - 1;
		for(int i = q-1; i >= 0; i--) begin
			automatic longint  j = -longint'(TERMINAL_FP_INC[i+1]) - pq;
			bp = compose(bp, DIMS[i],  j);
			bn = compose(bn, DIMS[i], -j);
		end
		jf  = -longint'(TERMINAL_FP_INC[0]) - pq;
		cyc = bp.tot + jf;	// = FM_SIZE - reads per frame
		return  cyc <= 0?
			max2(gapq, u + max2(bp.best, bp.suf + jf + bp.pre)) :
			u + max2(0, max2(bn.best, bn.suf - jf + bn.pre));
	endfunction : INIT_THROUGHPUT_OCC

	// Sized as the legacy input_gen: stall-free with THROUGHPUT_OCC + 4, which
	// covers the functional bound kept as a safety floor.
	localparam longint  REQ_DEPTH = max2(INIT_THROUGHPUT_OCC() + 4, INIT_MAX_OCCUPANCY() + 3);
	localparam int unsigned  ADDR_BITS = $clog2(REQ_DEPTH);
	localparam int unsigned  BUF_SIZE  = BANKED? CAP : 1 << ADDR_BITS;	// atoms

	//=== Storage Geometry ==================================================
	// banked: live atoms span at most CAP, i.e. ceil(CAP/(K*NB))+1 bank row
	// groups; single memory: one bank of BUF_SIZE rows
	localparam int unsigned  ROWS_REQ   = BANKED? ((CAP + K*NB - 1)/(K*NB) + 1) * K : 1 << ADDR_BITS;
	localparam int unsigned  AB         = ROWS_REQ > 1? $clog2(ROWS_REQ) : 1;
	localparam int unsigned  BANK_DEPTH = 1 << AB;
	localparam int unsigned  BB = NB > 1? $clog2(NB) : 1;
	localparam int unsigned  KB = K  > 1? $clog2(K)  : 1;
	localparam int unsigned  QB = Q  > 1? $clog2(Q)  : 1;
	localparam int unsigned  GM = G == 0? NB : G;
	localparam int unsigned  GB = GM > 1? $clog2(GM) : 1;
	localparam bit  READ_AHEAD = BANK_DEPTH > READ_AHEAD_DEPTH;

	typedef logic [AB-1:0]  row_t;
	typedef logic [BB-1:0]  bank_t;

	// Maximum forward jump of the read pointer at any level completion.
	function automatic int unsigned  INIT_MAX_RP_ADVANCE();
		automatic int unsigned  m = 0;
		for(int unsigned  i = 0; i <= D; i++)
			if(TERMINAL_RP_INC[i] > int'(m))  m = TERMINAL_RP_INC[i];
		return  m;
	endfunction : INIT_MAX_RP_ADVANCE
	localparam int unsigned  MAX_RP_ADVANCE = INIT_MAX_RP_ADVANCE();

	// Pointer type: signed differences stay unambiguous across the buffer and
	// across forward jumps of the read and free pointers over input that no
	// output uses (floor remainder, kernel < stride):
	//	- Rp only advances while Rp + OFS_MAX < Wp, so Rp - Wp < MAX_RP_ADVANCE;
	//	- the free pointer never passes Rp, so the same bound applies to it;
	//	- Wp - free pointer <= BUF_SIZE.
	localparam int unsigned  SPAN = (BUF_SIZE > MAX_RP_ADVANCE? BUF_SIZE : MAX_RP_ADVANCE) + OFS_MAX + I;
	typedef logic signed [$clog2(SPAN)+1:0]  ptr_t;

	//=== Mixed-Radix Atom Addresses ========================================
	// a = ((h*Q + qr)*NB + ml)*K + r: row h*Q + qr, row address
	// alpha = row*K + r (mod BANK_DEPTH), bank (ml + SKEW*(h mod G)) mod NB.
	// A single memory (NB = K = Q = 1) degenerates to alpha = a mod
	// BANK_DEPTH.
	typedef struct packed {
		logic [KB-1:0]  r;
		bank_t          ml;
		logic [QB-1:0]  qr;
		logic [GB-1:0]  hs;	// h mod G
		row_t           alpha;
	} dig_t;
	typedef struct {
		int unsigned  dr, dml, dq, dhs;
		int  dalpha;
	} dinc_t;

	function automatic int  fdiv(int  a, int  b);
		return  a >= 0? a/b : -((-a + b - 1)/b);
	endfunction : fdiv
	function automatic dinc_t  decomp(int  c);
		automatic dinc_t  d;
		automatic int  drow = fdiv(c, K*NB);
		automatic int  rem  = c - drow*int'(K*NB);
		automatic int  dh   = fdiv(drow, Q);
		d.dml    = rem / K;
		d.dr     = rem % K;
		d.dq     = drow - dh*int'(Q);
		// all signed: an unsigned GM would make dh unsigned as well
		d.dhs    = ((dh % int'(GM)) + int'(GM)) % int'(GM);
		d.dalpha = drow*int'(K) + d.dr;
		return  d;
	endfunction : decomp

	function automatic dig_t  dig_add(dig_t  a, dinc_t  d);
		automatic dig_t  s;
		automatic logic [KB:0]  r1 = a.r + d.dr;
		automatic logic  c1 = (K > 1) && (r1 >= K);
		automatic logic [BB:0]  m1 = a.ml + d.dml + c1;
		automatic logic  c2 = (NB > 1) && (m1 >= NB);
		automatic logic [QB:0]  q1 = a.qr + d.dq + c2;
		automatic logic  c3 = q1 >= Q;	// for Q = 1, every row carry advances h
		automatic logic [GB:0]  h1 = a.hs + d.dhs + c3;
		s.r     = (K  > 1)? r1 - (c1? K  : 0) : 0;
		s.ml    = (NB > 1)? m1 - (c2? NB : 0) : 0;
		s.qr    = (Q  > 1)? q1 - (c3? Q  : 0) : 0;
		s.hs    = (GM > 1)? (h1 >= GM? h1 - GM : h1) : 0;
		s.alpha = a.alpha + row_t'(d.dalpha) + (c2 == c1? row_t'(0) : c2? row_t'(K) : -row_t'(K));
		return  s;
	endfunction : dig_add

	function automatic bank_t  bank_of(dig_t  a);
		automatic logic [BB:0]  b = a.ml + (SKEW? a.hs : 0);
		return  (NB > 1)? (b >= NB? b - NB : b) : 0;
	endfunction : bank_of

	typedef dinc_t  rp_dec_t[D+1];
	function automatic rp_dec_t  INIT_RP_DEC();
		automatic rp_dec_t  a;
		for(int unsigned  i = 0; i <= D; i++)  a[i] = decomp(TERMINAL_RP_INC[i]);
		return  a;
	endfunction : INIT_RP_DEC
	localparam rp_dec_t  RP_DEC = INIT_RP_DEC();
	typedef dinc_t  tap_dec_t[B];
	function automatic tap_dec_t  INIT_TAP_DEC();
		automatic tap_dec_t  a;
		for(int unsigned  t = 0; t < B; t++)  a[t] = decomp(OFS[t]);
		return  a;
	endfunction : INIT_TAP_DEC
	localparam tap_dec_t  TAP_DEC = INIT_TAP_DEC();
	localparam dinc_t  WR_DEC = decomp(I);

	// Bank of tap t relative to tap 0, constant for a proven mapping (checked
	// in simulation): DELTA[t] = bank(OFS[t]) - bank(OFS[0]) mod NB.
	typedef int unsigned  delta_t[B];
	function automatic delta_t  INIT_DELTA();
		automatic delta_t  a;
		automatic dig_t  z = '{ default: 0 };
		for(int unsigned  t = 0; t < B; t++)
			a[t] = (bank_of(dig_add(z, TAP_DEC[t])) + NB - bank_of(dig_add(z, TAP_DEC[0]))) % NB;
		return  a;
	endfunction : INIT_DELTA
	localparam delta_t  DELTA = INIT_DELTA();

	// Per-bank row offsets over the phase of the read pointer: the digits
	// selected by PHASE, the others zero. Row a bank reads = Rd.alpha +
	// ROW_OFS[bank][phase_of(Rd)] (checked in simulation).
	localparam int unsigned  PB_R  = PHASE[0]? KB : 0;
	localparam int unsigned  PB_ML = PHASE[1]? BB : 0;
	localparam int unsigned  PB_QR = PHASE[2]? QB : 0;
	localparam int unsigned  PB_HS = PHASE[3]? GB : 0;
	localparam int unsigned  PB = PB_R + PB_ML + PB_QR + PB_HS;
	localparam int unsigned  NPH = 1 << PB;
	typedef logic [(PB > 0? PB : 1)-1:0]  phase_t;
	function automatic phase_t  phase_of(dig_t  a);
		automatic phase_t  p = 0;
		automatic int unsigned  o = 0;
		if(PHASE[0]) begin  p |= phase_t'(a.r)  << o;  o += KB;  end
		if(PHASE[1]) begin  p |= phase_t'(a.ml) << o;  o += BB;  end
		if(PHASE[2]) begin  p |= phase_t'(a.qr) << o;  o += QB;  end
		if(PHASE[3]) begin  p |= phase_t'(a.hs) << o;  o += GB;  end
		return  p;
	endfunction : phase_of
	function automatic dig_t  dig_of_phase(int unsigned  p);
		automatic dig_t  z = '{ default: 0 };
		if(PHASE[0]) begin  z.r  = p % (1 << KB);  p >>= KB;  end
		if(PHASE[1]) begin  z.ml = p % (1 << BB);  p >>= BB;  end
		if(PHASE[2]) begin  z.qr = p % (1 << QB);  p >>= QB;  end
		if(PHASE[3]) begin  z.hs = p % (1 << GB);  p >>= GB;  end
		return  z;
	endfunction : dig_of_phase
	typedef row_t  row_ofs_t[NB][NPH];
	function automatic row_ofs_t  INIT_ROW_OFS();
		automatic row_ofs_t  a = '{ default: 0 };
		for(int unsigned  p = 0; p < NPH; p++) begin
			automatic dig_t  z = dig_of_phase(p);
			if(((K == 1) || (z.r < K)) && ((NB == 1) || (z.ml < NB)) && ((Q == 1) || (z.qr < Q)) && ((GM == 1) || (z.hs < GM))) begin
				for(int unsigned  t = 0; t < B; t++) begin
					automatic dig_t  d = dig_add(z, TAP_DEC[t]);
					a[bank_of(d)][p] = d.alpha - z.alpha;
				end
			end
		end
		return  a;
	endfunction : INIT_ROW_OFS
	localparam row_ofs_t  ROW_OFS = INIT_ROW_OFS();

	// rotations of NB lanes by a run-time amount: stages of fixed rotations
	// by powers of two (mod NB), only those the amount can select
	typedef logic [DATA_WIDTH-1:0]  atoms_t[NB];
	function automatic atoms_t  rot_up(atoms_t  v, bank_t  amt, int unsigned  stages);	// lane b to b + amt
		automatic atoms_t  x = v;
		for(int unsigned  s = 0; s < stages; s++) begin
			if(amt[s]) begin
				automatic atoms_t  y;
				for(int unsigned  b = 0; b < NB; b++)  y[(b + (1 << s)) % NB] = x[b];
				x = y;
			end
		end
		return  x;
	endfunction : rot_up
	function automatic atoms_t  rot_down(atoms_t  v, bank_t  amt, int unsigned  stages);	// lane b + amt to b
		automatic atoms_t  x = v;
		for(int unsigned  s = 0; s < stages; s++) begin
			if(amt[s]) begin
				automatic atoms_t  y;
				for(int unsigned  b = 0; b < NB; b++)  y[b] = x[(b + (1 << s)) % NB];
				x = y;
			end
		end
		return  x;
	endfunction : rot_down

	//=== Nest Counters =====================================================
	// done[i]: level i has exhausted its iterations (sign bit of its count).
	// term[i]: level i and all inner levels complete with this beat.
	uwire [D:0]  done;
	uwire [D:0]  term;
	assign	done[D] = 1;
	assign	term[D] = 1;

	uwire  advance;	// issue the beat at Rp, see Read Pipeline

	for(genvar  i = 0; i < D; i++) begin : genCnt
		uwire  step = advance && term[i+1];
		if(DIMS[i] == 1) begin : genTrivial
			assign	done[i] = 1;
		end : genTrivial
		else begin : genCounter
			logic signed [$clog2(DIMS[i]-1):0]  Cnt = DIMS[i]-2;	// DIMS[i]-2, ..., 0, -1 (done)
			always_ff @(posedge clk) begin
				if(rst)        Cnt <= DIMS[i]-2;
				else if(step)  Cnt <= Cnt + (done[i]? $signed(DIMS[i])-1 : -1);
			end
			assign	done[i] = Cnt[$left(Cnt)];
		end : genCounter
		assign	term[i] = term[i+1] && done[i];
	end : genCnt

	// Level completing with this beat, selecting the pointer increments.
	logic [$clog2(D+1)-1:0]  lvl;
	always_comb begin
		lvl = D;
		for(int  i = D; i >= 0; i--)  if(term[i])  lvl = i;
	end

	//=== Pointers ==========================================================
	// Wp: atoms written; Rp: base of the beat to issue; Cap: Wp + I - free
	// pointer - BUF_SIZE - 1 (single memory: I = 1), negative while I more
	// atoms fit. Rd mirrors Rp in bank digits.
	ptr_t  Wp  = 0;
	ptr_t  Rp  = 0;
	ptr_t  Cap = I - BUF_SIZE - 1;
	dig_t  Wd = '{ default: 0 };
	dig_t  Rd = '{ default: 0 };

	assign	irdy = Cap[$left(Cap)];
	uwire  istb = irdy && ivld;
	// all atoms of the beat written in an earlier cycle: the read follows
	// the issue by at least one cycle; behind deep memories (read-ahead),
	// a delayed copy of Wp decouples the issue from the write side
	uwire ptr_t  wp_vis;
	if(!READ_AHEAD)  assign  wp_vis = Wp;
	else begin : genWpDelay
		ptr_t  WpZ = 0;
		always_ff @(posedge clk) begin
			if(rst)  WpZ <= 0;
			else     WpZ <= Wp;
		end
		assign	wp_vis = WpZ;
	end : genWpDelay
	uwire ptr_t  rp_last = Rp + ptr_t'(OFS_MAX);
	uwire  has_data = $signed(rp_last - wp_vis) < 0;

	uwire ptr_t  fp_rel;	// negated free-pointer increment released, see Read Pipeline
	always_ff @(posedge clk) begin
		if(rst) begin
			Wp  <= 0;
			Rp  <= 0;
			Cap <= I - BUF_SIZE - 1;
			Wd  <= '{ default: 0 };
			Rd  <= '{ default: 0 };
		end
		else begin
			Cap <= Cap + fp_rel + (istb? ptr_t'(I) : ptr_t'(0));
			if(istb) begin
				Wp <= Wp + I;
				Wd <= dig_add(Wd, WR_DEC);
			end
			if(advance) begin
				Rp <= Rp + ptr_t'(TERMINAL_RP_INC[lvl]);
				Rd <= dig_add(Rd, RP_DEC[lvl]);
			end
		end
	end

	//=== Read Pipeline =====================================================
	// Stages advance together on pstep: while the output stalls, all hold.
	// With read-ahead, they run freely and a queue absorbs the stall.
	uwire  pstep;	// pipeline step
	uwire  issue_ok;	// a beat may enter the read pipeline
	assign	advance = has_data && issue_ok;
	uwire ptr_t  fp_issue = advance && R_FLAG[lvl]? ptr_t'(TERMINAL_FP_INC[lvl]) : ptr_t'(0);

	typedef logic [D-1:0]  flags_t;
	typedef logic [B-1:0][DATA_WIDTH-1:0]  beat_t;
	uwire  vld_rd;	// read result valid
	uwire beat_t  dat_rd;
	uwire flags_t  lst_rd, done_rd;

	if(!BANKED) begin : genSingle
		// Read latch on the issue, freeing the beat's atoms with it.
		(* RAM_STYLE = RAM_STYLE *)
		logic [DATA_WIDTH-1:0]  Mem[BANK_DEPTH];
		always_ff @(posedge clk) begin
			if(istb)  Mem[Wp[AB-1:0]] <= idat;
		end

		// read latch merged into the RAM: neither initializer nor reset
		logic [DATA_WIDTH-1:0]  Lat;
		always_ff @(posedge clk) begin
			if(pstep)  Lat <= Mem[Rp[AB-1:0]];
		end
		logic  V1 = 0;
		flags_t  Lst1  = 'x;
		flags_t  Done1 = 'x;
		always_ff @(posedge clk) begin
			if(rst) begin
				V1    <= 0;
				Lst1  <= 'x;
				Done1 <= 'x;
			end
			else if(pstep) begin
				V1    <= advance;
				Lst1  <= term[D-1:0];
				Done1 <= done[D-1:0];
			end
		end
		// released a cycle after the issue, which keeps the issue decision out
		// of the capacity count; the capacity of BUF_SIZE atoms (one more
		// than the legacy input_gen's) absorbs the delay
		ptr_t  FpRel = 0;
		always_ff @(posedge clk) begin
			if(rst)  FpRel <= 0;
			else     FpRel <= fp_issue;
		end
		assign	fp_rel  = FpRel;
		assign	vld_rd  = V1;
		assign	dat_rd  = Lat;
		assign	lst_rd  = Lst1;
		assign	done_rd = Done1;
	end : genSingle
	else begin : genBanked
		// The memory read latch takes the issue: bank b reads row
		// Rd.alpha + ROW_OFS[b][phase], the bank of tap 0 (OFS[0] = 0)
		// selects the output rotation.
		uwire phase_t  phase = phase_of(Rd);
		uwire bank_t  base0 = bank_of(Rd);
		row_t  raddr[NB];
		uwire  rv;
		uwire bank_t  rbase;
		uwire flags_t  rlst, rdone;
		if(1) begin : genAddr
			// continuous assignments: xsim 2024.2 misses the index of the
			// constant ROW_OFS in the sensitivity of an always_comb, which
			// then holds the addresses of the first phase
			row_t  addr[NB];
			for(genvar  b = 0; b < NB; b++) begin : genRowAddr
				assign	addr[b] = ROW_OR? Rd.alpha | ROW_OFS[b][phase] : Rd.alpha + ROW_OFS[b][phase];
			end : genRowAddr
			if(!ADDR_REG) begin : genDirect
				assign	raddr = addr;
				assign	rv    = advance;
				assign	rbase = base0;
				assign	rlst  = term[D-1:0];
				assign	rdone = done[D-1:0];
			end : genDirect
			else begin : genReg
				logic  V0 = 0;
				row_t  Addr0[NB];
				bank_t  Base0 = 'x;
				flags_t  Lst0  = 'x;
				flags_t  Done0 = 'x;
				always_ff @(posedge clk) begin
					if(rst) begin
						V0 <= 0;
						Addr0 <= '{ default: 'x };
						Base0 <= 'x;
						Lst0  <= 'x;
						Done0 <= 'x;
					end
					else if(pstep) begin
						V0 <= advance;
						Addr0 <= addr;
						Base0 <= base0;
						Lst0  <= term[D-1:0];
						Done0 <= done[D-1:0];
					end
				end
				assign	raddr = Addr0;
				assign	rv    = V0;
				assign	rbase = Base0;
				assign	rlst  = Lst0;
				assign	rdone = Done0;
			end : genReg
		end : genAddr
		// Stage 1: memory read latch
		logic  V1 = 0;
		bank_t  Base1 = 'x;
		flags_t  Lst1  = 'x;
		flags_t  Done1 = 'x;
		// Stage 2: memory output register
		logic  V2 = 0;
		bank_t  Base2 = 'x;
		flags_t  Lst2  = 'x;
		flags_t  Done2 = 'x;
		always_ff @(posedge clk) begin
			if(rst) begin
				V1 <= 0;  V2 <= 0;
				Base1 <= 'x;  Base2 <= 'x;
				Lst1  <= 'x;  Lst2  <= 'x;
				Done1 <= 'x;  Done2 <= 'x;
			end
			else if(pstep) begin
				V1 <= rv;
				Base1 <= rbase;
				Lst1  <= rlst;
				Done1 <= rdone;
				V2 <= V1;
				Base2 <= Base1;
				Lst2  <= Lst1;
				Done2 <= Done1;
			end
		end

		// synthesis translate_off
		always_ff @(posedge clk) begin
			if(!rst && advance) begin
				for(int unsigned  t = 0; t < B; t++) begin
					automatic dig_t  d = dig_add(Rd, TAP_DEC[t]);
					automatic bank_t  b = bank_of(d);
					assert(b == (base0 + DELTA[t]) % NB)
					else $error("%m: tap %0d leaves the rotation pattern of the bank mapping.", t);
					assert(d.alpha == row_t'(Rd.alpha + ROW_OFS[b][phase]))
					else $error("%m: tap %0d: row %0d, the phase table gives %0d.", t, d.alpha, row_t'(Rd.alpha + ROW_OFS[b][phase]));
					assert(!ROW_OR || ((Rd.alpha & ROW_OFS[b][phase]) == 0))
					else $error("%m: tap %0d: row offset carries.", t);
				end
			end
		end
		// synthesis translate_on

		// Banks: the I atoms of an input beat fill banks wrot, wrot+1, ...
		// (mod NB) of one row (K = 1 and I | NB). For I = NB, the bank digit
		// of Wd stays zero, leaving the rotation by the skew digit (< G).
		atoms_t  wdat;
		uwire [NB-1:0]  we;
		if(I == 1) begin : genWrBroadcast
			uwire bank_t  wrot = bank_of(Wd);
			for(genvar  b = 0; b < NB; b++) begin : genLane
				assign	wdat[b] = idat[0];
				assign	we[b] = wrot == b;
			end : genLane
		end : genWrBroadcast
		else if(I == NB) begin : genWrRow
			atoms_t  x;
			for(genvar  e = 0; e < NB; e++)  assign  x[e] = idat[e];
			assign	wdat = rot_up(x, SKEW? bank_t'(Wd.hs) : bank_t'(0), GB);
			assign	we = '1;
		end : genWrRow
		else begin : genWrRot
			uwire bank_t  wrot = bank_of(Wd);
			atoms_t  x;
			for(genvar  e = 0; e < NB; e++)  assign  x[e] = e < I? idat[e % I] : 'x;
			assign	wdat = rot_up(x, wrot, BB);
			for(genvar  b = 0; b < NB; b++) begin : genLane
				uwire bank_t  e = b >= wrot? b - wrot : b + NB - wrot;	// input atom of this bank
				assign	we[b] = e < I;
			end : genLane
		end : genWrRot

		atoms_t  Rd2;
		for(genvar  b = 0; b < NB; b++) begin : genBanks
			(* RAM_STYLE = RAM_STYLE *)
			logic [DATA_WIDTH-1:0]  Mem[BANK_DEPTH];
			always_ff @(posedge clk) begin
				if(istb && we[b])  Mem[Wd.alpha] <= wdat[b];
			end
			// read latch and output register merged into the RAM: neither
			// initializer nor reset
			logic [DATA_WIDTH-1:0]  Lat;
			always_ff @(posedge clk) begin
				if(pstep) begin
					Lat    <= Mem[raddr[b]];
					Rd2[b] <= Lat;
				end
			end
		end : genBanks

		// atoms are freed as the beat passes the read latch, i.e. with the issue
		if(!ADDR_REG) begin : genFpIssue
			assign	fp_rel = fp_issue;
		end : genFpIssue
		else begin : genFpDel
			ptr_t  FpDel = 0;
			always_ff @(posedge clk) begin
				if(rst)         FpDel <= 0;
				else if(pstep)  FpDel <= fp_issue;
			end
			assign	fp_rel = pstep? FpDel : ptr_t'(0);
		end : genFpDel

		// tap t takes bank Base + DELTA[t]
		uwire atoms_t  rot = rot_down(Rd2, Base2, BB);
		for(genvar  t = 0; t < B; t++) begin : genTaps
			assign	dat_rd[t] = rot[DELTA[t]];
		end : genTaps
		assign	vld_rd  = V2;
		assign	lst_rd  = Lst2;
		assign	done_rd = Done2;
	end : genBanked

	//=== Output Stage ======================================================
	logic  OVld = 0;
	beat_t  ODat;	// memory output register (single memory): no initializer
	flags_t  OLst  = 'x;
	flags_t  ODone = 'x;

	if(!READ_AHEAD) begin : genDirect
		assign	pstep = !OVld || ordy;
		assign	issue_ok = pstep;
		always_ff @(posedge clk) begin
			if(rst) begin
				OVld  <= 0;
				OLst  <= 'x;
				ODone <= 'x;
			end
			else if(pstep) begin
				OVld  <= vld_rd;
				OLst  <= lst_rd;
				ODone <= done_rd;
			end
		end
		always_ff @(posedge clk) begin
			if(pstep)  ODat <= dat_rd;
		end
	end : genDirect
	else begin : genReadAhead
		// Deep buffers become memory cascades whose read latency grows with
		// depth. Reads run freely into RD_LAT further stages and a small queue;
		// credits bound the reads in flight plus those queued, so that the
		// queue never overruns. RD_LAT follows the latency Vitis HLS picks for
		// such cascades: 5 at 512K, 9 at 1M words.
		localparam int unsigned  RD_LAT   = 1 + BANK_DEPTH/131072 > 3? 1 + BANK_DEPTH/131072 : 3;
		localparam int unsigned  RA_DEPTH = 1 << $clog2(RD_LAT + 4 > 16? RD_LAT + 4 : 16);
		localparam int unsigned  QA_BITS  = $clog2(RA_DEPTH);

		logic [QA_BITS:0]  QWr = 0;
		logic [QA_BITS:0]  QRd = 0;
		logic [$clog2(RA_DEPTH+1)-1:0]  Credits = RA_DEPTH;
		assign	pstep = 1;	// free-running, the credits gate the issue
		assign	issue_ok = Credits != 0;

		// latency stages behind the read result, flags alongside
		beat_t   RaDat [RD_LAT];
		logic    RaVld [RD_LAT];
		flags_t  RaLst [RD_LAT];
		flags_t  RaDone[RD_LAT];
		always_ff @(posedge clk) begin
			if(rst)  RaVld <= '{ default: 0 };
			else     RaVld <= { vld_rd, RaVld[0:RD_LAT-2] };
			RaDat  <= { dat_rd,  RaDat [0:RD_LAT-2] };
			RaLst  <= { lst_rd,  RaLst [0:RD_LAT-2] };
			RaDone <= { done_rd, RaDone[0:RD_LAT-2] };
		end

		// flat words: Vivado infers no LUTRAM over a multi-dimensional packed type
		logic [B*DATA_WIDTH-1:0]  QDat [RA_DEPTH];
		flags_t  QLst [RA_DEPTH];
		flags_t  QDone[RA_DEPTH];
		uwire  qvld = QWr != QRd;
		uwire  pop  = qvld && (!OVld || ordy);
		always_ff @(posedge clk) begin
			if(RaVld[RD_LAT-1]) begin
				QDat [QWr[QA_BITS-1:0]] <= RaDat [RD_LAT-1];
				QLst [QWr[QA_BITS-1:0]] <= RaLst [RD_LAT-1];
				QDone[QWr[QA_BITS-1:0]] <= RaDone[RD_LAT-1];
			end
		end
		always_ff @(posedge clk) begin
			if(rst) begin
				QWr <= 0;
				QRd <= 0;
				Credits <= RA_DEPTH;
				OVld  <= 0;
				OLst  <= 'x;
				ODone <= 'x;
			end
			else begin
				QWr <= QWr + RaVld[RD_LAT-1];
				QRd <= QRd + pop;
				Credits <= Credits + pop - advance;
				if(!OVld || ordy) begin
					OVld  <= qvld;
					OLst  <= QLst [QRd[QA_BITS-1:0]];
					ODone <= QDone[QRd[QA_BITS-1:0]];
				end
			end
		end
		always_ff @(posedge clk) begin
			if(!OVld || ordy)  ODat <= QDat[QRd[QA_BITS-1:0]];
		end

		// synthesis translate_off
		always_ff @(posedge clk) begin
			if(!rst) begin
				assert((QA_BITS+1)'(QWr - QRd) <= RA_DEPTH) else $error("%m: read-ahead queue overrun.");
			end
		end
		// synthesis translate_on
	end : genReadAhead

	assign	odat  = ODat;
	assign	ovld  = OVld;
	assign	olst  = OLst;
	assign	odone = ODone;

	// synthesis translate_off
	// Unbounded shadow pointers validating the pointer type and capacity.
	longint  SWp = 0;
	longint  SRp = 0;
	longint  SFp = 0;
	always_ff @(posedge clk) begin
		if(rst) begin
			SWp <= 0;
			SRp <= 0;
			SFp <= 0;
		end
		else begin
			automatic longint  swp = SWp + (istb? I : 0);
			automatic longint  srp = SRp + (advance? longint'(TERMINAL_RP_INC[lvl]) : 0);
			automatic longint  sfp = SFp - longint'(fp_rel);
			assert(srp - swp <= longint'(MAX_RP_ADVANCE)) else $error("%m: Rp leads Wp by %0d > %0d.", srp - swp, MAX_RP_ADVANCE);
			assert(sfp <= srp)                        else $error("%m: free pointer passed Rp.");
			assert(swp - sfp <= longint'(BUF_SIZE))   else $error("%m: buffer overrun.");
			SWp <= swp;
			SRp <= srp;
			SFp <= sfp;
		end
	end
	always_ff @(posedge clk) begin
		if(!rst) begin
			assert(longint'(ptr_t'(Rp - Wp)) == SRp - SWp)                   else $error("%m: Rp/Wp difference wrapped.");
			assert(longint'(Cap) == SWp - SFp + I - longint'(BUF_SIZE) - 1) else $error("%m: capacity count wrapped.");
			// the bank digits of Rd against those of the unbounded read pointer
			begin
				automatic longint  row = SRp / (K*NB);
				automatic dig_t  e = '{ default: 0 };
				e.r     = K  > 1? SRp % K : 0;
				e.ml    = NB > 1? (SRp / K) % NB : 0;
				e.qr    = Q  > 1? row % Q : 0;
				e.hs    = GM > 1? (row / Q) % GM : 0;
				e.alpha = row*K + SRp % K;
				assert(Rd == e) else $error("%m: read digits %p, expected %p at Rp %0d.", Rd, e, SRp);
			end
		end
	end
	// synthesis translate_on

`default_nettype wire

endmodule : input_gen
