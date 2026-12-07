/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Dense window server by column buffers: write once, read NF times.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  Serves the windows of a dense convolution NF times each (replay), as the
 *  window core does with L = 1 and DW = DH = 1, but keeps the KH x KW window
 *  in memory instead of tap registers. The input is a padded feature map of
 *  H rows of W columns of SIMD elements, (H, W) order, frames back to back.
 *  A channel fold CF of a convolution is taken as CF columns of C/CF
 *  channels: W = W_orig*CF, KW = KW_orig*CF, SW = SW_orig*CF, which keeps
 *  the im2col order of the elements (finn.util.window).
 *   - Rows: a register and KH-1 row buffers of W slots (delay) turn the
 *     newest input beat into a column word of KH taps, kh = 0 on top.
 *   - Column buffers: on a row of the stride grid, column w of the row (the
 *     band) goes to column buffer w mod G and is written exactly once, the
 *     cycle after its input beat.
 *   - Serving: each window is served NF times in S = KW/G sub-beats.
 *     Sub-beat j reads entry base_r + j of every buffer r with base_r =
 *     Q + (r < M) for the window start w0 = Q*G + M; buffer (M+g) mod G
 *     feeds slot g:
 *       odat element (g*KH + kh)*SIMD + s
 *     is element s of tap (kh, kw = j*G + g), as in the window core. A
 *     sub-beat is served as soon as its G columns are written, so that the
 *     first pass over a band keeps pace with the input.
 *   - Advance: the end of a window frees the entries before the start of
 *     the next one; the end of a band frees the rest of the band. The input
 *     takes a column only into a free entry (credits per buffer).
 *  D = S + ceil(SW/G) entries per buffer hold the current window and the
 *  columns of the next one, so that the windows of a band follow without a
 *  bubble. The memories map to LUTRAM (RAM_STYLE) with an asynchronous read
 *  into the output register.
 *
 *  Requirements: KW divisible by G, W >= KW, H >= KH. Rows and columns
 *  beyond the last full window are dropped as by the window core.
 *****************************************************************************/

module colbuf_window #(
	int unsigned  SIMD,
	int unsigned  ELEM_WIDTH,

	int unsigned  H,	// padded input height
	int unsigned  W,	// padded input width in columns of SIMD elements

	int unsigned  KH,
	int unsigned  KW,	// kernel width in columns
	int unsigned  SH = 1,
	int unsigned  SW = 1,	// horizontal stride in columns

	int unsigned  G,	// columns per sub-beat
	int unsigned  NF = 1,	// replays of each window
	int unsigned  D = KW/G + (SW+G-1)/G,	// column buffer depth

	parameter  RAM_STYLE = "distributed",	// column buffers
	parameter  ROW_STYLE = "auto",	// row buffers, see delay_line

	localparam int unsigned  IN_WIDTH  = SIMD * ELEM_WIDTH,
	localparam int unsigned  OUT_WIDTH = G * KH * IN_WIDTH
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

	localparam int unsigned  S  = KW / G;	// sub-beats per window
	localparam int unsigned  OW = (W - KW)/SW + 1;	// windows per band
	localparam int unsigned  COL = KH * IN_WIDTH;	// column word

	initial begin
		if((KH < 1) || (KW < 1) || (SH < 1) || (SW < 1) || (NF < 1) || (G < 1)) begin
			$error("%m: Kernel, stride, replays and columns per sub-beat must be positive.");
			$finish;
		end
		if(KW % G != 0) begin
			$error("%m: G of %0d does not divide KW of %0d.", G, KW);
			$finish;
		end
		if((W < KW) || (H < KH)) begin
			$error("%m: Input of %0dx%0d smaller than the kernel.", H, W);
			$finish;
		end
		if(D < S + (SW+G-1)/G) begin
			$error("%m: Column buffer depth D of %0d below %0d.", D, S + (SW+G-1)/G);
			$finish;
		end
	end

	localparam int unsigned  W_BITS  = $clog2(W+1);
	localparam int unsigned  G_BITS  = 1 + $clog2(G);
	localparam int unsigned  D_BITS  = 1 + $clog2(D+1);
	localparam int unsigned  S_BITS  = 1 + $clog2(S);
	localparam int unsigned  NF_BITS = 1 + $clog2(NF);
	localparam int unsigned  OW_BITS = 1 + $clog2(OW);
	localparam int unsigned  WIDE_BITS = W_BITS + S_BITS + G_BITS + 1;

	typedef logic [D_BITS-1:0]  ptr_t;
	typedef ptr_t  ptr_vector_t[G];
	typedef logic [COL-1:0]  col_t;

	// columns of buffer r per band: as entries modulo 2**D_BITS for the
	// distances, as the ring step modulo D
	function ptr_vector_t INIT_BAND_COLS(input bit  ring);
		automatic ptr_vector_t  res;
		for(int unsigned  r = 0; r < G; r++) begin
			automatic int unsigned  n = W/G + (r < W%G);
			res[r] = ring? n % D : n;
		end
		return  res;
	endfunction : INIT_BAND_COLS
	localparam ptr_vector_t  BAND_COLS = INIT_BAND_COLS(0);
	localparam ptr_vector_t  BAND_STEP = INIT_BAND_COLS(1);

	function ptr_t add_mod(input ptr_t  a, input ptr_t  b);
		automatic logic [D_BITS:0]  s = a + b;
		return  s >= D? s - D : s;
	endfunction : add_mod

	uwire  in_fire;	// accept an input beat
	uwire  win_end;	// the last sub-beat of a window is served
	uwire  win_last;	// ... and it is the last window of the band
	uwire [W_BITS-1:0]  rd_q, rd_q_nxt;	// window start div G, now and next
	uwire [G_BITS-1:0]  rd_m, rd_m_nxt;	// window start mod G, now and next

	//=======================================================================
	// Sampling: position of the incoming beat, rows of the stride grid

	uwire [G_BITS-1:0]  in_r;	// column buffer of the incoming beat
	uwire  in_row;	// the incoming beat lies on a row of the grid
	uwire  in_end;	// ... and completes its row
	if(1) begin : blkSample
		localparam int unsigned  ROW_FIRST = KH-1;	// first row on the grid
		// distance to the grid at the last row, reloaded from
		localparam int unsigned  ROW_LAST = (H-1 - ROW_FIRST) % SH == 0? 0 : SH - (H-1 - ROW_FIRST) % SH;
		localparam int unsigned  ROW_MAX = ROW_FIRST > SH-1? ROW_FIRST : SH-1;

		// end-of-period counters running down to -1: the sign marks the last
		logic signed [$clog2(W-1):0]  X = W-2;
		logic signed [$clog2(H-1):0]  Y = H-2;
		// distance to the next row on the grid minus one: the sign marks a
		// row on the grid
		logic signed [$clog2(ROW_MAX):0]  RowGrid = ROW_FIRST-1;
		logic [G_BITS-1:0]  R = 0;	// column mod G

		uwire  last_x = X[$left(X)];
		uwire  last_y = Y[$left(Y)];
		uwire  grid_r = RowGrid[$left(RowGrid)];
		always_ff @(posedge clk) begin
			if(rst) begin
				X <= W-2;
				Y <= H-2;
				RowGrid <= ROW_FIRST-1;
				R <= 0;
			end
			else if(in_fire) begin
				X <= X + (last_x? W-1 : -1);
				R <= (last_x || (R == G-1))? 0 : R + 1;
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
		assign	in_r = R;
		assign	in_row = grid_r;
		assign	in_end = last_x;
	end : blkSample

	//=======================================================================
	// Column: the KH row taps of the newest input beat

	uwire col_t  col;
	if(1) begin : blkColumn
		typedef logic [IN_WIDTH-1:0]  pix_t;
		uwire pix_t  row[KH];	// row[r]: r rows above the newest
		delay_line #(.DEPTH(1), .DATA_WIDTH(IN_WIDTH)) row0 (.clk, .rst, .step(in_fire), .idat, .odat(row[0]));
		for(genvar  r = 1; r < KH; r++) begin : genRows
			delay_line #(
				.DEPTH(W), .DATA_WIDTH(IN_WIDTH), .RAM_STYLE(ROW_STYLE)
			) buffer (.clk, .rst, .step(in_fire), .idat(row[r-1]), .odat(row[r]));
		end : genRows
		for(genvar  kh = 0; kh < KH; kh++) begin : genCol
			assign	col[kh*IN_WIDTH +: IN_WIDTH] = row[KH-1-kh];
		end : genCol
	end : blkColumn

	//=======================================================================
	// Column buffers: credits, writes and reads

	uwire  in_free;	// the buffer of the incoming beat has a free entry
	uwire [W_BITS-1:0]  w_cnt;	// columns written of the write band
	uwire  w_par;	// write band parity
	uwire col_t  rd[G];	// entry of the sub-beat in each buffer
	uwire  emit;	// load a sub-beat into the output register
	uwire  last_j, last_n;
	if(1) begin : blkBuffers
		// write of the column of the previous input beat
		logic  WrPend = 0;
		logic [G_BITS-1:0]  WrR = 'x;
		logic  WrEnd = 'x;	// ... completing the band
		logic [W_BITS-1:0]  WCnt = 0;
		logic  WPar = 0;
		always_ff @(posedge clk) begin
			if(rst) begin
				WrPend <= 0;
				WrR <= 'x;
				WrEnd <= 'x;
				WCnt <= 0;
				WPar <= 0;
			end
			else begin
				WrPend <= in_fire && in_row;
				WrR <= in_r;
				WrEnd <= in_end;
				if(WrPend) begin
					WCnt <= WrEnd? 0 : WCnt + 1;
					WPar <= WPar ^ WrEnd;
				end
			end
		end
		assign	w_cnt = WCnt;
		assign	w_par = WPar;

		uwire  free_r[G];
		for(genvar  r = 0; r < G; r++) begin : genBuf
			(* ram_style = RAM_STYLE *)
			col_t  Mem[D];
			ptr_t  WrPtr = 0;
			ptr_t  Free = D;
			ptr_t  RdBand = 0;	// first entry of the read band
			ptr_t  Ptr = 0;	// first entry of the window
			ptr_t  Cur = 0;	// entry of the sub-beat

			uwire  we = WrPend && (WrR == r);
			always_ff @(posedge clk) begin
				if(we)  Mem[WrPtr] <= col;
			end
			assign	rd[r] = Mem[Cur];

			// entries freed at the end of a window
			uwire ptr_t  base = rd_q + (r < rd_m);
			uwire ptr_t  delta = (rd_q_nxt + (r < rd_m_nxt)) - base;
			uwire ptr_t  rest = BAND_COLS[r] - base;
			uwire ptr_t  freed = !win_end? 0 : win_last? rest : delta;
			uwire  take = in_fire && in_row && (in_r == r);

			always_ff @(posedge clk) begin
				if(rst) begin
					WrPtr <= 0;
					Free <= D;
					RdBand <= 0;
					Ptr <= 0;
					Cur <= 0;
				end
				else begin
					if(we)  WrPtr <= add_mod(WrPtr, 1);
					Free <= Free - take + freed;
					if(emit) begin
						if(!last_j)  Cur <= add_mod(Cur, 1);
						else if(!last_n)  Cur <= Ptr;
						else if(!win_last) begin
							automatic ptr_t  p = add_mod(Ptr, delta);
							Ptr <= p;
							Cur <= p;
						end
						else begin
							automatic ptr_t  p = add_mod(RdBand, BAND_STEP[r]);
							RdBand <= p;
							Ptr <= p;
							Cur <= p;
						end
					end
				end
			end
			assign	free_r[r] = Free != 0;
		end : genBuf
		assign	in_free = free_r[in_r];
	end : blkBuffers

	assign	irdy = !in_row || in_free;
	assign	in_fire = ivld && irdy;

	//=======================================================================
	// Serving: sub-beats, replays and windows of the read band

	if(1) begin : blkServe
		logic [OW_BITS-1:0]  Ow = 0;	// window of the read band
		logic [W_BITS-1:0]  W0 = 0;	// its first column
		logic [W_BITS-1:0]  Q = 0;	// W0 div G
		logic [G_BITS-1:0]  M = 0;	// W0 mod G
		logic [NF_BITS-1:0]  N = 0;	// replay
		logic [S_BITS-1:0]  J = 0;	// sub-beat
		logic  RPar = 0;	// read band parity

		logic [OUT_WIDTH-1:0]  ODat = 'x;
		logic  OVld = 0;
		assign	odat = ODat;
		assign	ovld = OVld;

		// the columns of the sub-beat are written
		uwire [WIDE_BITS-1:0]  need = W0 + (J+1)*G;
		uwire  avail = (w_par != RPar) || (need <= w_cnt);
		assign	emit = avail && (!OVld || ordy);

		assign	last_j = J == S-1;
		assign	last_n = N == NF-1;
		assign	win_last = Ow == OW-1;
		assign	win_end = emit && last_j && last_n;

		// next window start
		localparam int unsigned  SW_Q = SW / G;
		localparam int unsigned  SW_M = SW % G;
		uwire [G_BITS:0]  m_sum = M + SW_M;
		uwire  m_carry = m_sum >= G;
		assign	rd_q = Q;
		assign	rd_m = M;
		assign	rd_m_nxt = m_carry? m_sum - G : m_sum;
		assign	rd_q_nxt = Q + SW_Q + m_carry;

		// buffer (M + g) mod G feeds slot g
		uwire [OUT_WIDTH-1:0]  beat;
		for(genvar  g = 0; g < G; g++) begin : genSlot
			uwire [G_BITS:0]  sum = M + g;
			uwire [G_BITS-1:0]  sel = sum >= G? sum - G : sum;
			assign	beat[g*COL +: COL] = rd[sel];
		end : genSlot

		always_ff @(posedge clk) begin
			if(rst) begin
				Ow <= 0;
				W0 <= 0;
				Q <= 0;
				M <= 0;
				N <= 0;
				J <= 0;
				RPar <= 0;
				ODat <= 'x;
				OVld <= 0;
			end
			else begin
				if(emit) begin
					ODat <= beat;
					OVld <= 1;
					if(!last_j)  J <= J + 1;
					else begin
						J <= 0;
						if(!last_n)  N <= N + 1;
						else begin
							N <= 0;
							if(!win_last) begin
								Ow <= Ow + 1;
								W0 <= W0 + SW;
								Q <= rd_q_nxt;
								M <= rd_m_nxt;
							end
							else begin
								Ow <= 0;
								W0 <= 0;
								Q <= 0;
								M <= 0;
								RPar <= !RPar;
							end
						end
					end
				end
				else if(ordy)  OVld <= 0;
			end
		end
	end : blkServe

`default_nettype wire
endmodule : colbuf_window
