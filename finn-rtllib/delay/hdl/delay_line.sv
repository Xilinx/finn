/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 ****************************************************************************
 * @brief	Delay line advancing on an explicit step.
 * @author	Thomas B. Preußer <thomas.preusser@amd.com>
 *
 * @description
 *  A queue of fixed occupancy: each step takes idat in and releases the
 *  value taken DEPTH-1 steps earlier to the registered output odat. After
 *  the k-th step, odat holds the input of step k-DEPTH+1, so that DEPTH is
 *  the number of storage slots on the path and chained delays add up:
 *  DEPTH = 1 is a register enabled by step, DEPTH = 0 passes idat through.
 *  Between steps, nothing moves.
 *
 *  There is no flow control: the owner of step decides when data advances,
 *  e.g. on every accepted input beat while the consumer is not stalling.
 *  After reset, odat is undefined until DEPTH steps have passed; the owner
 *  knows when the delay is primed.
 *
 *  Not named "delay": the floating_point_v7_1_19 simulation library of
 *  Vivado 2024.2, which finn_xsi links, contains a unit of that name, which
 *  xelab binds in its place.
 *
 *  Storage implementation, selected by depth as in fifo:
 *   - "shift":       SRL chain (SRLC32E with clock enable) plus the output
 *                    register, ceil((DEPTH-1)/32) LUTs per bit (a constant
 *                    read position needs no cascade multiplexer);
 *   - "distributed": LUTRAM ring of DEPTH-1 entries with asynchronous read
 *                    plus the output register; 64 entries per LUT, so
 *                    cheaper than SRLs from 34 entries on despite the pointer;
 *   - "block":       BRAM ring of DEPTH-2 entries with the memory latch and
 *                    the output register, both advancing with step.
 *  Both rings use a single port: each step reads a slot before writing it
 *  (READ_FIRST for BRAM), so the slot written RING steps ago leaves.
 *  URAM is not supported: its pipeline cannot hold its output between
 *  steps without an output queue.
 *
 *  The ring pointers have N+1 bits for N = $clog2(RING) and run through
 *  2**N-RING+1, ..., 2**N: their low N bits address the top RING-1 rows
 *  and row 0, and the MSB marks the wrap without a comparator.
 *****************************************************************************/

module delay_line #(
	int unsigned  DEPTH,	// storage slots on the path, 0 for a passthrough
	int unsigned  DATA_WIDTH,
	parameter  RAM_STYLE = "auto"	// "auto", "shift", "distributed", "block"
)(
	input	logic  clk,
	input	logic  rst,

	input	logic  step,	// take idat, advance by one slot
	input	logic [DATA_WIDTH-1:0]  idat,
	output	logic [DATA_WIDTH-1:0]  odat
);
`default_nettype none

	typedef logic [DATA_WIDTH-1:0]  dat_t;

	localparam  RAM_STYLE_EFF =
		DEPTH <= 2?                       "shift" :
		RAM_STYLE != "auto"?              RAM_STYLE :
		DEPTH <= 33?                      "shift" :
		DEPTH <= 257 || DATA_WIDTH <  5?  "distributed" :
		/* else */                        "block";

	initial begin
		case(RAM_STYLE_EFF)
		"shift", "distributed": begin end
		"block":
			if(DEPTH < 4) begin
				$error("%m: DEPTH of %0d too shallow for a block delay.", DEPTH);
				$finish;
			end
		default: begin
			$error("%m: Unsupported RAM_STYLE \"%s\".", RAM_STYLE);
			$finish;
		end
		endcase
	end

	case(RAM_STYLE_EFF)

	//-----------------------------------------------------------------------
	// SRL chain of DEPTH-1 stages and the output register
	"shift": begin : genShift
		dat_t  B = 'x;
		case(DEPTH)
		0: always_comb  B = idat; // Passthrough
		1: begin : genReg
			always_ff @(posedge clk) begin
				if(rst)        B <= 'x;
				else if(step)  B <= idat;
			end
		end : genReg
		2: begin : genReg2
			dat_t  A = 'x;
			always_ff @(posedge clk) begin
				if(rst) begin
					A <= 'x;
					B <= 'x;
				end
				else if(step) begin
					A <= idat;
					B <= A;
				end
			end
		end : genReg2
		default: begin : genSRL
			// SRL storage: no reset
			(* SHREG_EXTRACT = "yes" *) dat_t  A[DEPTH-1] = '{ default: 'x };
			always_ff @(posedge clk) begin
				if(step)  A <= { idat, A[0:DEPTH-3] };
			end
			always_ff @(posedge clk) begin
				if(rst)        B <= 'x;
				else if(step)  B <= A[DEPTH-2];
			end
		end : genSRL
		endcase
		assign	odat = B;
	end : genShift

	//-----------------------------------------------------------------------
	// RAM ring of DEPTH-PIPE_DEPTH entries on a single port, read before the
	// write at the same position into a pipeline of PIPE_DEPTH registers:
	// after a LUTRAM's asynchronous read, or the memory latch and output
	// register of a BRAM (READ_FIRST)
	default: begin : genRing
		localparam int unsigned  PIPE_DEPTH = RAM_STYLE_EFF == "block"? 2 : 1;
		localparam int unsigned  RING = DEPTH - PIPE_DEPTH;
		localparam int unsigned  N = $clog2(RING);
		typedef logic [N:0]  ptr_t;
		localparam ptr_t  PTR_FIRST = 2**N - RING + 1;

		ptr_t  Ptr = PTR_FIRST;
		always_ff @(posedge clk) begin
			if(rst)        Ptr <= PTR_FIRST;
			else if(step)  Ptr <= Ptr + (Ptr[N]? ptr_t'(1-RING) : 1);
		end

		(* RAM_STYLE = RAM_STYLE_EFF *) dat_t  Mem[2**N];
		always_ff @(posedge clk) begin
			if(step)  Mem[Ptr[N-1:0]] <= idat;
		end
		// Read pipeline merged into the RAM primitive: neither initializer nor
		// reset, see style_sv.md "Memory Read Pipelines"
		dat_t  Reg[PIPE_DEPTH];
		always_ff @(posedge clk) begin
			if(step) begin
				for(int unsigned  i = 0; i < PIPE_DEPTH-1; i++)  Reg[i] <= Reg[i+1];
				Reg[PIPE_DEPTH-1] <= Mem[Ptr[N-1:0]];
			end
		end
		assign	odat = Reg[0];
	end : genRing
	endcase

`default_nettype wire
endmodule : delay_line
