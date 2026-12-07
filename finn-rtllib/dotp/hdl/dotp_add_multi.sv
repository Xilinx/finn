/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Pipelined multi-input adder of the dot-product cores.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *	A binary adder tree, or with COMPRESSOR a compressor tree
 *	(finn-rtllib/arith/add_multi_comp.vhdl) on the carry-chain primitives of
 *	FAMILY, whose schedule is read from the cache index CACHE (computed at
 *	elaboration if CACHE is empty or lacks the configuration, see
 *	finn.util.compressor_sched). Both have a latency of DEPTH cycles.
 *	FORCE_BEHAVIORAL replaces the compressor tree by a plain sum of the
 *	same latency and width for fast simulation (never for synthesis):
 *	FINN's rtlsim sets it unless a layer asks for the netlist.
 ***************************************************************************/

module dotp_add_multi import dotp_pkg::*; #(
	int unsigned  N,     // Number of Addends
	int unsigned  DEPTH, // Pipeline Depth
	int unsigned  ARG_WIDTH,
	int  ARG_LO = 0,
	int  ARG_HI = 0,
	bit  RESET_ZERO = 1,

	bit  COMPRESSOR = 0,	// compressor tree rather than a binary adder tree
	int unsigned  FAMILY = 0,	// COMPRESSOR: 0 = 7-series, 1 = Versal, 2 = UltraScale(+)
	string  CACHE = "",	// COMPRESSOR: schedule cache index, "" = compute
	bit  FORCE_BEHAVIORAL = 0,	// COMPRESSOR: a plain sum in place of the tree (simulation only)

	localparam int unsigned  SUM_WIDTH = sumwidth(N, ARG_WIDTH, ARG_LO, ARG_HI)
)(
	input	logic  clk,
	input	logic  rst,
	input	logic  en,

	input	logic [ARG_WIDTH-1:0]  arg[N],
	output	logic [SUM_WIDTH-1:0]  sum
);
`default_nettype none

	localparam int unsigned  L = $clog2(N);  // Number of levels with reductions

	if(COMPRESSOR && FORCE_BEHAVIORAL) begin : genBehav
		// The sum of the compressor tree, delayed by its DEPTH stages.
		localparam bit  SIGNED = ARG_LO < 0;
		logic [SUM_WIDTH-1:0]  sum0;
		always_comb begin
			automatic logic signed [SUM_WIDTH:0]  acc = 0;
			for(int unsigned  i = 0; i < N; i++)
				acc += SIGNED? $signed(arg[i]) : $signed({1'b0, arg[i]});
			sum0 = acc[SUM_WIDTH-1:0];
		end
		if(DEPTH == 0)  assign  sum = sum0;
		else begin : genDelay
			localparam logic [SUM_WIDTH-1:0]  SUM_RESET = {(SUM_WIDTH){RESET_ZERO? 1'b0 : 1'bx}};
			logic [SUM_WIDTH-1:0]  SumZ[DEPTH] = '{ default: SUM_RESET };
			always_ff @(posedge clk) begin
				if(rst)      SumZ <= '{ default: SUM_RESET };
				else if(en) begin
					for(int unsigned  i = 0; i < DEPTH-1; i++)  SumZ[i] <= SumZ[i+1];
					SumZ[DEPTH-1] <= sum0;
				end
			end
			assign	sum = SumZ[0];
		end : genDelay
	end : genBehav
	else if(COMPRESSOR) begin : genCompressor
		// The compressor sums into $clog2(N) + ARG_WIDTH bits, of which the
		// SUM_WIDTH lower ones carry the faithful sum.
		localparam int unsigned  COMP_WIDTH = L + ARG_WIDTH;
		localparam bit  SIGNED = ARG_LO < 0;
		uwire [N*ARG_WIDTH-1:0]  inp;
		for(genvar  i = 0; i < N; i++)  assign  inp[i*ARG_WIDTH +: ARG_WIDTH] = arg[i];
		uwire [COMP_WIDTH-1:0]  outp;
		uwire  vld;  // unused: the callers track their own valid
		add_multi_comp #(
			.FAMILY(FAMILY),
			.N(N), .ARG_WIDTH(ARG_WIDTH), .IS_SIGNED(SIGNED),
			.DEPTH(DEPTH), .RESET_ZERO(RESET_ZERO),
			.CACHE(CACHE)
		) core (
			.clk, .rst, .en,
			.inp, .vld, .outp
		);
		assign	sum = outp[SUM_WIDTH-1:0];
	end : genCompressor
	else begin : genAdderTree
		uwire [SUM_WIDTH-1:0]  sum0;
		if(L < 1) begin : genTrivial
			assign	sum0 = arg[0];
		end : genTrivial
		else begin : genTree
			localparam int unsigned  D = L < DEPTH? L : DEPTH;  // Pipeline stages absorbed by tree

			// Compute the count of descendants for all nodes in the reduction trees.
			typedef int unsigned  leaf_load_t[2*N-1];
			function leaf_load_t init_leaf_loads();
				automatic leaf_load_t  res;
				for(int unsigned  i = 2*N-1; i-- > N-1;)  res[i] = 1;
				for(int unsigned  i =   N-1; i-- >   0;)  res[i] = res[2*i+1] + res[2*i+2];
				return  res;
			endfunction : init_leaf_loads
			localparam leaf_load_t   LEAF_LOAD = init_leaf_loads();

			// Adder Tree
			localparam bit  SIGNED = ARG_LO < 0;
			uwire signed [SUM_WIDTH-1:0]  tree[2*N-1];

			for(genvar  i = 0; i < 2*N-1; i++) begin
				localparam int unsigned  SW = sumwidth(LEAF_LOAD[i], ARG_WIDTH, ARG_LO, ARG_HI);
				uwire [SW-1:0]  s;

				if(N-1 <= i) begin : genLeaf
					assign	s = arg[i - (N-1)];
				end : genLeaf
				else begin : genReduce
					localparam int unsigned  LIDX = 2*i+1;
					localparam int unsigned  RIDX = 2*i+2;
					localparam int unsigned  LW = sumwidth(LEAF_LOAD[LIDX], ARG_WIDTH, ARG_LO, ARG_HI);
					localparam int unsigned  RW = sumwidth(LEAF_LOAD[RIDX], ARG_WIDTH, ARG_LO, ARG_HI);

					uwire [LW-1:0]  l = tree[LIDX];
					uwire [RW-1:0]  r = tree[RIDX];
					if(!SIGNED)  assign  s = l + r;
					else begin
						uwire signed [SW-1:0]  s0 = $signed(l) + $signed(r);
						assign	s = s0;
					end
				end : genReduce

				localparam int unsigned  TREE_LEVEL = $clog2(i+2) - 1;
				localparam int unsigned  STEP = L - TREE_LEVEL;
				localparam bit  REG = (TREE_LEVEL < L) && ((STEP*D / L) < ((STEP+1)*D / L));
				if(REG) begin : genReg
					localparam logic [SW-1:0]  S_RESET = {(SW){RESET_ZERO? 1'b0 : 1'bx}};
					logic [SW-1:0]  S = S_RESET;
					always_ff @(posedge clk) begin
						if(rst)      S <= S_RESET;
						else if(en)  S <= s;
					end
					assign  tree[i] = $signed({ SIGNED && S[SW-1], S} );
				end : genReg
				else  assign  tree[i] = $signed({ SIGNED && s[SW-1], s} );
			end

			assign	sum0 = tree[0];

		end : genTree

		// Delay Output if requested DEPTH exceeds Tree Height
		if(DEPTH <= L)  assign  sum = sum0;
		else begin : genDelay
			localparam logic [SUM_WIDTH-1:0]  SUM_RESET = {(SUM_WIDTH){RESET_ZERO? 1'b0 : 1'bx}};
			logic [SUM_WIDTH-1:0]  SumZ[DEPTH - L] = '{ default: SUM_RESET };
			always_ff @(posedge clk) begin
				if(rst)      SumZ <= '{ default: SUM_RESET };
				else if(en) begin
					for(int unsigned  i = 0; i < DEPTH-L-1; i++)  SumZ[i] <= SumZ[i+1];
					SumZ[DEPTH-L-1] <= sum0;
				end
			end
			assign	sum = SumZ[0];
		end : genDelay
	end : genAdderTree

`default_nettype wire
endmodule : dotp_add_multi
