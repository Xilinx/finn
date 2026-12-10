/****************************************************************************
 * Copyright (C) Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * @brief	Parameter-independent shared definitions of the compressor trees.
 * @author	Simon Gerber <simon.gerber@amd.com>
 ***************************************************************************/

package compressor_pkg;

	//==========================================================================================================
	// Schedule tag encoding of the interpreter (compress_core.sv, where the values
	// drive the schedule `case`), mirrored by the TAG constants of the producers
	// schedule_core.vhdl and finn.util.compressor_sched.

	typedef enum int {
		// Carry-chain atoms (per-atom encoding, both targets)
		TAG_ATOM2                 = 0,   // [2] shape, 1 slot
		TAG_ATOM14                = 1,   // [4,1] shape, 2 slots
		TAG_ATOM222               = 2,   // [2,2,2] shape, 2 slots (Versal only)
		TAG_ATOM06                = 3,   // [6] shape, 2 slots (7-Series only)

		// Gate absorption
		TAG_VERSAL_GATE_ABS       = 4,
		TAG_RIPPLE_SUM_PRED_ADDER = 5,

		// Fixed-shape counters
		TAG_TEN_SIX               = 7,

		// Floating counters
		TAG_COMP25                = 10,  // 5:2 counter
		TAG_COMP63                = 11,  // 6:3 counter
		TAG_FA                    = 12,

		// Special operations
		TAG_RESULT                = 14,  // Output extraction
		TAG_RIPPLE_SUM            = 15,  // Single-rail LUT6CY ripple-sum (FA carry chain)
		TAG_DUAL_RAIL_RIPPLE_SUM  = 16,  // Dual-rail LUT6CY 4:2 carry chain
		TAG_CONST                 = 17,  // Constant 1 bit
		TAG_GATE_LUT2             = 18,  // 2-input gate
		TAG_TERNARY_ADDER         = 21,  // 7-Series/UltraScale final adder
		TAG_REG                   = 22,  // Generic en-gated register (pipeline / accumulator)
		TAG_REG_LAYER             = 36,  // One register layer: N flops sharing has_rst/init/rst_sig (2 words/bit vs TAG_REG's 7)
		TAG_QUATERNARY_ADDER      = 24,  // Versal final adder: adder_quad, one combinational stage
		TAG_BINARY_ADDER          = 26,  // 2-addend adder (split accumulator: pre-adder + loop)
		TAG_QUATERNARY_ADDER_SPLIT = 27, // adder_quad with a register between its two LUT rows (ACC_KIND=2, Versal only)

		// 7-Series/UltraScale gate absorption (LUT6_2-based, not LUT6CY)
		TAG_MUXCY_PRED_ADDER      = 33,
		TAG_MUXCY_RIPPLE_SUM      = 34,

		// Stage boundary marker for deferred pipeline register insertion
		TAG_STAGE_BOUNDARY        = 37
	} tag_e;

	//==========================================================================================================
	// Radix-2 mul_comp_map shape arithmetic: columns, per-column height, absolute
	// term, and per-bit gate code.
	//
	// @reference	K. J. Hoßfeld, H. J. Damsgaard, J. Nurmi, M. Blott, and
	//		T. B. Preußer, "High-efficiency Compressor Trees for Latest
	//		AMD FPGAs," ACM TRETS, 2024. DOI: 10.1145/3645097

	// Number of columns needed in the radix-2 bitproduct matrix for one multiply.
	function automatic int unsigned mcm_columns(
		input int unsigned na, nb, input bit signed_a, signed_b
	);
		return  (na == 1)? 1 : nb + na - (!signed_b || signed_a);
	endfunction

	// Rows (height) created by one product to column `col` (ret <= height(col)).
	function automatic int unsigned mcm_height(
		input int unsigned col, na, nb, input bit signed_a, signed_b
	);
		int unsigned  ret;
		if(na == 1)  return  (col < 1);
		ret = (col <  nb)?      col + 1 :
		      (col <  na)?      nb :
		      (col <  nb+na-1)? nb+na-1 - col :
		      (col == nb+na-1)? (signed_b && !signed_a) :
		      /* else */        0;
		if(signed_b && (col == nb))  ret = ret + 1;
		return  ret;
	endfunction

	// Signed constant to add to the matrix sum (per single product) for the
	// correct signed value.
	function automatic int mcm_abs_term(
		input int unsigned na, nb, input bit signed_a, signed_b
	);
		if(na == 1)  return  (signed_a ^ signed_b)? -1 : 0;
		return  (signed_a? (1 << (na-1)) : 0) - ((signed_a || signed_b)? (1 << (na+nb-1)) : 0);
	endfunction

	// LUT truth code of the idx-th product bit.
	function automatic bit [3:0] mcm_gate(
		input int unsigned idx, na, nb, input bit signed_a, signed_b
	);
		int unsigned  col, base, row, base_row;
		bit [3:0]     code;

		if(na == 1)  return  (signed_a ^ signed_b)? 4'h7 : 4'h8;

		// Decode idx into (col, row).
		col  = 0;
		base = 0;
		while((col < na+nb) && (base + mcm_height(col, na, nb, signed_a, signed_b) <= idx)) begin
			base += mcm_height(col, na, nb, signed_a, signed_b);
			col++;
		end
		row = idx - base;

		if(signed_b && !signed_a && (col == na+nb-1))    return  4'hD;  // !(!a & b)
		if(signed_b && (col == nb) && (row == 0))  return  4'h2;  // !a & b

		base_row = (signed_b && (col == nb))? row-1 : row;

		code = 4'h8;  // AND
		// signed a: NAND the left boundary.
		if(signed_a && (base_row == 0) && (col >= na-1) && (col <= na+nb-2))
			code = ~code;
		// signed b: half-swap the bottom gate of cols nb..nb+na-2.
		if(signed_b && (col >= nb) && (col <= nb+na-2)
		      && (row == mcm_height(col, na, nb, signed_a, signed_b) - 1))
			code = { code[1:0], code[3:2] };
		return  code;
	endfunction

	//==========================================================================================================
	// Radix-4 Booth geometry: even-extended operand widths, columns, per-column
	// height, and per-lane abs-term.
	//
	// @reference	Z. Miao, X. Pottier, J. Bertels, W. Legiest, and
	//		I. Verbauwhede, "Area-Efficient LUT-Based Multipliers for
	//		AMD Versal FPGAs," ARITH, 2026.

	// Even-extended operand widths.
	function automatic int unsigned booth_wa(input int unsigned na, input bit sa);
		int unsigned  pa = sa? 0 : 1;
		return  (na + pa) + ((na + pa) % 2);
	endfunction
	function automatic int unsigned booth_wb(input int unsigned nb, input bit sb);
		int unsigned  pb = sb? 0 : 1;
		return  (nb + pb) + ((nb + pb) % 2);
	endfunction

	// Number of bit-heap columns per product.
	function automatic int unsigned booth_columns(
		input int unsigned na, nb, input bit sa, sb
	);
		return  booth_wa(na, sa) + booth_wb(nb, sb);
	endfunction

	// Height of one product's contribution to `col`.
	function automatic int unsigned booth_height(
		input int unsigned col, na, nb, input bit sa, sb
	);
		int  wa    = int'(booth_wa(na, sa));
		int  nrows = int'(booth_wb(nb, sb)) / 2;
		int  c     = int'(col);
		int  lo    = (c > wa)? (c - wa) / 2 : 0;
		int  vhi   = c / 2;
		int  hi    = (vhi > nrows - 1)? nrows - 1 : vhi;
		int  main_cnt = (hi >= lo)? hi - lo + 1 : 0;
		int  corr_a   = ((c % 2 == 0) && (c / 2 < nrows))? 1 : 0;
		return  main_cnt + corr_a + ((c == wa)? 1 : 0);
	endfunction

	// Per-lane absolute term: -(1 << NCOL).
	function automatic int booth_abs_term(
		input int unsigned na, nb, input bit sa, sb
	);
		return  -(1 << booth_columns(na, nb, sa, sb));
	endfunction

endpackage : compressor_pkg
