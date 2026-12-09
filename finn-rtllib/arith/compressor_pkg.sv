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

endpackage : compressor_pkg
