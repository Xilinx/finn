/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Sliding-window server by shift reuse over delay lines.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  Takes a padded feature map as a stream of beats, each carrying SIMD
 *  elements of one channel fold of one pixel, in (H, W, CF) order with the
 *  channel fold fastest, frames back to back. Every input pixel is stored
 *  once and read once per window row:
 *   - Column: a register and KH-1 row buffers of DH*W*CF slots yield the KH
 *     row taps of the newest pixel column.
 *   - Taps: one chain of delays over these column words has a tap at every
 *     horizontal position some window reads:
 *     x = l*SW + kw*DW for lane l and kernel column kw, counted from the
 *     left edge of lane 0. All tap distances are multiples of CF, so the
 *     taps hold the same channel fold of their pixels.
 *   - Sampling: counters track the newest beat and admit a window if its
 *     row and column lie on the stride grid; other beats pass without
 *     waiting, so frame edges need neither priming nor flushing.
 *   - Serving: each window is served NF times (replay) in S = KW/G sub-
 *     beats of G kernel columns per lane. The chain holds still while it is
 *     read. A beat carries L lanes of G column words of KH taps:
 *       odat element ((l*G + g)*KH + kh)*SIMD + s
 *     is element s of tap (kh, kw = j*G + g) of lane l in sub-beat j. The
 *     channel folds of a window position follow one another, so the weights
 *     of a consumer are ordered (nf, cf, j, l-shared g, kh, s).
 *
 *  Geometry, e.g. KH = 2, KW = 3, DH = 2, DW = 2, L = 2 and SW = 1 for the
 *  first windows of a frame (a: lane 0, b: lane 1):
 *
 *               w   0  1  2  3  4  5  6  7  ...  W-1
 *             h  +-----------------------------------
 *             0  |  a  b  a  b  a  b  .  .
 *             1  |  .  .  .  .  .  .  .  .     DH = 2 rows between the
 *             2  |  a  b  a  b  a  b  .  .     kernel rows of a window
 *             3  |  .  .  .  .  .  .  .  .
 *            ... |
 *            H-1 |  <----->                    DW between the kernel
 *                |                             columns of a lane
 *                |  <-->                       SW between the lanes
 *                |  <-------------->           P+1 = (KW-1)*DW + (L-1)*SW + 1
 *                                              tap positions x = 0, ..., P
 *
 *  Every pixel arrives as CF beats of SIMD channels. The next windows start
 *  L*SW columns further right and, after the last of a row, SH rows down.
 *
 *  Selection of the sub-beat taps:
 *   - "mux":   a G-of-KW multiplexer per lane into the output register; the
 *              chain is read in every sub-beat.
 *   - "shift": an output line with a register per tap position, loaded from
 *              the chain at the first sub-beat of each replay and shifted by
 *              G*DW positions in between, so that each lane reads fixed
 *              positions. Lanes share overlapping positions, which halves
 *              the selection logic for L > 1, and the chain may advance
 *              during the last S-1 sub-beats.
 *  "auto" selects "shift" for L > 1, "mux" otherwise.
 *
 *  Requirements: KW divisible by G, the number of output columns OW
 *  divisible by L. Rows and columns beyond the last full window are
 *  dropped as in a convolution without padding.
 *****************************************************************************/

module window #(
	int unsigned  SIMD,
	int unsigned  ELEM_WIDTH,

	int unsigned  H,	// padded input height
	int unsigned  W,	// padded input width
	int unsigned  CF,	// channel folds per pixel

	int unsigned  KH,
	int unsigned  KW,
	int unsigned  SH = 1,
	int unsigned  SW = 1,
	int unsigned  DH = 1,
	int unsigned  DW = 1,

	int unsigned  L = 1,	// lanes: output columns per beat
	int unsigned  G = KW,	// kernel columns per sub-beat and lane
	int unsigned  NF = 1,	// replays of each window

	parameter  SELECT = "auto",	// "auto", "mux", "shift"
	parameter  RAM_STYLE = "auto",	// row buffers, see delay_line

	localparam int unsigned  IN_WIDTH  = SIMD * ELEM_WIDTH,
	localparam int unsigned  OUT_WIDTH = L * G * KH * IN_WIDTH
)(
	input	logic  clk,
	input	logic  rst,

	input	logic [IN_WIDTH-1:0]  idat,
	input	logic  ivld,
	output	logic  irdy,

	output	logic [OUT_WIDTH-1:0]  odat,
	output	logic  ovld,
	input	logic  ordy
);
`default_nettype none

	localparam int unsigned  S = KW / G;	// sub-beats per window
	localparam int unsigned  P = (KW-1)*DW + (L-1)*SW;	// span of the lane windows in pixels
	localparam  SELECT_EFF = SELECT != "auto"? SELECT : L > 1? "shift" : "mux";

	initial begin
		if((KH < 1) || (KW < 1) || (SH < 1) || (SW < 1) || (DH < 1) || (DW < 1) || (L < 1) || (NF < 1) || (CF < 1)) begin
			$error("%m: Kernel, stride, dilation, lanes, replays and channel folds must be positive.");
			$finish;
		end
		if((G < 1) || (KW % G != 0)) begin
			$error("%m: G of %0d does not divide KW of %0d.", G, KW);
			$finish;
		end
		if((H <= (KH-1)*DH) || (W <= (KW-1)*DW)) begin
			$error("%m: Input of %0dx%0d smaller than the dilated kernel.", H, W);
			$finish;
		end
		if(((W - (KW-1)*DW - 1)/SW + 1) % L != 0) begin
			$error("%m: Output width of %0d not divisible by %0d lanes.", (W - (KW-1)*DW - 1)/SW + 1, L);
			$finish;
		end
		if((SELECT_EFF != "mux") && (SELECT_EFF != "shift")) begin
			$error("%m: Unsupported SELECT \"%s\".", SELECT);
			$finish;
		end
	end

	typedef logic [IN_WIDTH-1:0]  pix_t;	// one channel fold of one pixel
	typedef logic [KH-1:0][IN_WIDTH-1:0]  col_t;	// column of KH taps, kh = 0 on top
	typedef col_t [L-1:0][G-1:0]  beat_t;

	// tap positions some window reads
	typedef bit  used_t[P+1];
	function used_t INIT_USED();
		automatic used_t  u = '{ default: 0 };
		for(int unsigned  l = 0; l < L; l++) begin
			for(int unsigned  kw = 0; kw < KW; kw++)  u[l*SW + kw*DW] = 1;
		end
		return  u;
	endfunction : INIT_USED
	localparam used_t  USED = INIT_USED();

	// feed of each tap: the next used position towards the newest at P
	typedef int unsigned  feed_t[P+1];
	function feed_t INIT_FEED();
		automatic feed_t  f = '{ default: P };
		automatic int unsigned  above = P;
		for(int  x = P-1; x >= 0; x--) begin
			if(USED[x]) begin
				f[x] = above;
				above = x;
			end
		end
		return  f;
	endfunction : INIT_FEED
	localparam feed_t  FEED = INIT_FEED();

	uwire  step;	// accept an input beat and advance all delays

	//=======================================================================
	// Sampling: position of the incoming beat and the stride grid

	uwire  valid_in;	// the incoming beat completes a window
	if(1) begin : blkSample
		localparam int unsigned  ROW_FIRST = (KH-1)*DH;	// first row on the grid
		localparam int unsigned  COL_FIRST = P;	// first column on the grid
		localparam int unsigned  COL_STEP  = L*SW;
		// distances to the grid at the last row and column, reloaded from
		localparam int unsigned  ROW_LAST = (H-1 - ROW_FIRST) % SH == 0? 0 : SH - (H-1 - ROW_FIRST) % SH;
		localparam int unsigned  COL_LAST = (W-1 - COL_FIRST) % COL_STEP == 0? 0 : COL_STEP - (W-1 - COL_FIRST) % COL_STEP;

		localparam int unsigned  ROW_MAX = ROW_FIRST > SH-1? ROW_FIRST : SH-1;
		localparam int unsigned  COL_MAX = COL_FIRST > COL_STEP-1? COL_FIRST : COL_STEP-1;

		// end-of-period counters running down to -1: the sign marks the last
		logic signed [$clog2(CF-1):0]  C = CF-2;
		logic signed [$clog2(W-1):0]  X = W-2;
		logic signed [$clog2(H-1):0]  Y = H-2;
		// distances to the next row and column on the grid minus one: the
		// sign marks a row or column on the grid
		logic signed [$clog2(ROW_MAX):0]  RowGrid = ROW_FIRST-1;
		logic signed [$clog2(COL_MAX):0]  ColGrid = COL_FIRST-1;

		uwire  last_c = C[$left(C)];
		uwire  last_x = X[$left(X)];
		uwire  last_y = Y[$left(Y)];
		uwire  grid_r = RowGrid[$left(RowGrid)];
		uwire  grid_c = ColGrid[$left(ColGrid)];
		always_ff @(posedge clk) begin
			if(rst) begin
				C <= CF-2;
				X <= W-2;
				Y <= H-2;
				RowGrid <= ROW_FIRST-1;
				ColGrid <= COL_FIRST-1;
			end
			else if(step) begin
				C <= C + (last_c? CF-1 : -1);
				if(last_c) begin
					X <= X + (last_x? W-1 : -1);
					ColGrid <= ColGrid + (
						last_x? COL_FIRST - COL_LAST :
						grid_c? COL_STEP-1 :
						/* else */ -1
					);
					if(last_x) begin
						Y <= Y + (last_y? H-1 : -1);
						RowGrid <= RowGrid + (
							last_y? ROW_FIRST - ROW_LAST :
							grid_r? SH-1 :
							/* else */ -1
						);
					end
				end
			end
		end
		assign	valid_in = grid_r && grid_c;
	end : blkSample

	//=======================================================================
	// Column: the KH row taps of the newest pixel column

	uwire col_t  col;
	if(1) begin : blkColumn
		uwire pix_t  row[KH];	// row[r]: r*DH rows above the newest
		delay_line #(.DEPTH(1), .DATA_WIDTH(IN_WIDTH)) row0 (.clk, .rst, .step, .idat, .odat(row[0]));
		for(genvar  r = 1; r < KH; r++) begin : genRows
			delay_line #(
				.DEPTH(DH*W*CF), .DATA_WIDTH(IN_WIDTH), .RAM_STYLE(RAM_STYLE)
			) buffer (.clk, .rst, .step, .idat(row[r-1]), .odat(row[r]));
		end : genRows
		for(genvar  kh = 0; kh < KH; kh++) begin : genCol
			assign	col[kh] = row[KH-1-kh];
		end : genCol
	end : blkColumn

	//=======================================================================
	// Taps: tap[x] holds the column (P-x)*CF beats behind the newest

	uwire col_t  tap[P+1];
	assign	tap[P] = col;
	for(genvar  x = 0; x < P; x++) begin : genTaps
		if(USED[x]) begin : genTap
			delay_line #(
				.DEPTH((FEED[x]-x) * CF), .DATA_WIDTH($bits(col_t))
			) seg (.clk, .rst, .step, .idat(tap[FEED[x]]), .odat(tap[x]));
		end : genTap
	end : genTaps

	//=======================================================================
	// Serving: sub-beats and replays of each window

	logic  Pending = 0;	// the chain holds a window still to be read
	logic  OVld = 0;
	// sub-beat (S-2, ..., -1) and replay (NF-2, ..., -1) in odat, the signs
	// mark the last; both rest at -1 while odat is empty or at its last
	// sub-beat, so that a window starts as if continuing a completed one
	logic signed [$clog2(S -1):0]  J = -1;
	logic signed [$clog2(NF-1):0]  N = -1;
	uwire  last_j = J[$left(J)];
	uwire  last_n = N[$left(N)];

	uwire  adv = !OVld || ordy;	// odat free for the next sub-beat
	uwire  cont  = OVld && !(last_j && last_n);	// continue the window in odat
	uwire  start = !cont && Pending;	// begin the window in the chain
	uwire  load  = adv && (cont || start);
	// next sub-beat and replay; their types are spelled out as those of J
	// and N: in xsim (2023.2-2026.2), constant bit-selects of nets declared
	// with type() of a computed range read X, which breaks jj[$left(jj)]
	uwire signed [$bits(J)-1:0]  jj = J + (last_j? S-1 : -1);
	uwire signed [$bits(N)-1:0]  nn = N + (last_j? (last_n? NF-1 : -1) : 0);

	// last sub-beat that reads the chain: then the chain may advance
	uwire  chain_done = load && nn[$left(nn)] && (
		SELECT_EFF == "mux"? jj[$left(jj)] :	// the last sub-beat
		/* shift */          last_j	// the load of the last replay
	);
	assign	irdy = !Pending || chain_done;
	assign	step = ivld && irdy;

	always_ff @(posedge clk) begin
		if(rst) begin
			Pending <= 0;
			OVld <= 0;
			J <= -1;
			N <= -1;
		end
		else begin
			if(step)             Pending <= valid_in;
			else if(chain_done)  Pending <= 0;
			if(adv)  OVld <= load;
			if(load) begin
				J <= jj;
				N <= nn;
			end
		end
	end
	assign	ovld = OVld;

	//-----------------------------------------------------------------------
	// Selection of the sub-beat taps
	uwire beat_t  obeat;
	if(SELECT_EFF == "mux") begin : genMux
		beat_t  ODat = 'x;
		always_ff @(posedge clk) begin
			if(rst)  ODat <= 'x;
			else if(load) begin
				for(int unsigned  l = 0; l < L; l++) begin
					// sub-beat j = S-2-jj, selected with constant tap indices:
					// Vivado (2026.1) mis-synthesizes the index computed from jj
					for(int unsigned  g = 0; g < G; g++) begin
						for(int unsigned  j = 0; j < S; j++) begin
							if(jj == int'(S)-2-int'(j))  ODat[l][g] <= tap[l*SW + (j*G + g)*DW];
						end
					end
				end
			end
		end
		assign	obeat = ODat;
	end : genMux
	else begin : genShift
		// line[x] holds tap x at the first sub-beat of a replay and tap
		// x + j*G*DW at sub-beat j: every position on the way is used
		uwire col_t  line[P+1];
		for(genvar  x = 0; x <= P; x++) begin : genLine
			if(!USED[x])  assign  line[x] = 'x;	// read by no lane
			else begin : genPos
				col_t  Line = 'x;
				uwire col_t  next = (x + G*DW <= P)? line[x + G*DW] : 'x;
				always_ff @(posedge clk) begin
					if(rst)        Line <= 'x;
					else if(load)  Line <= last_j? tap[x] : next;	// reload at the first sub-beat
				end
				assign	line[x] = Line;
			end : genPos
		end : genLine
		for(genvar  l = 0; l < L; l++) begin : genLanes
			for(genvar  g = 0; g < G; g++) begin : genCols
				assign	obeat[l][g] = line[l*SW + g*DW];
			end : genCols
		end : genLanes
	end : genShift
	assign	odat = obeat;

`default_nettype wire
endmodule : window
