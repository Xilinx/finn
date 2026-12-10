---------------------------------------------------------------------------
-- Copyright (C) Advanced Micro Devices, Inc.
-- SPDX-License-Identifier: BSD-3-Clause
--
-- @brief	Elaboration-time compressor schedule producer (VHDL).
-- @author	Thomas B. Preußer <thomas.preusser@amd.com>
--
-- @description
--  Port of the add_multi path of FinnLib's schedule_core.svh.  Each compression
--  stage pre-allocates a local buffer and returns the exact slice; the
--  top-level loop accumulates stage outputs iteratively into a single
--  pre-allocated schedule buffer.  No chunking, no wslot, no fixed 31k
--  buffer — the returned integer_vector is exactly len words.
--
--  Scope: add_multi only (no gate absorption, no accumulator, comb_depth=0).
--
--  An atom cascade fills at most one carry-chain slice of slice_luts LUTs:
--  4 on 7-series (CARRY4), 8 on UltraScale/UltraScale+ (CARRY8) and Versal
--  (LOOKAHEAD8).  finn.util.compressor_sched is the bit-exact Python
--  reference, which also writes the schedule cache read by schedule_add().
---------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

package schedule_core is

	---------------------------------------------------------------------------
	-- TAG constants — must match compressor_pkg.sv:tag_e exactly.
	---------------------------------------------------------------------------
	constant TAG_ATOM2                 : integer := 0;
	constant TAG_ATOM14                : integer := 1;
	constant TAG_ATOM222               : integer := 2;
	constant TAG_ATOM06                : integer := 3;
	constant TAG_VERSAL_GATE_ABS       : integer := 4;
	constant TAG_RIPPLE_SUM_PRED_ADDER : integer := 5;
	constant TAG_TEN_SIX               : integer := 7;
	constant TAG_COMP25                : integer := 10;
	constant TAG_COMP63                : integer := 11;
	constant TAG_FA                    : integer := 12;
	constant TAG_RESULT                : integer := 14;
	constant TAG_RIPPLE_SUM            : integer := 15;
	constant TAG_DUAL_RAIL_RIPPLE_SUM  : integer := 16;
	constant TAG_CONST                 : integer := 17;
	constant TAG_GATE_LUT2             : integer := 18;
	constant TAG_TERNARY_ADDER         : integer := 21;
	constant TAG_REG                   : integer := 22;
	constant TAG_REG_LAYER             : integer := 36;
	constant TAG_QUATERNARY_ADDER      : integer := 24;
	constant TAG_BINARY_ADDER          : integer := 26;
	constant TAG_QUATERNARY_ADDER_SPLIT : integer := 27;
	constant TAG_MUXCY_PRED_ADDER      : integer := 33;
	constant TAG_MUXCY_RIPPLE_SUM      : integer := 34;
	constant TAG_STAGE_BOUNDARY        : integer := 37;

	-- Encode tag as the interpreter expects: negative word = -(TAG+1).
	function tag_word(t : integer) return integer;

	---------------------------------------------------------------------------
	-- Sizing constants
	---------------------------------------------------------------------------
	constant MAX_ATOMS          : natural := 8;  -- LUTs of the largest slice
	constant MAX_CASCADE_LENGTH : natural := 4;

	-- Target encoding (compress_core TARGET), the primitives
	constant SEVEN_SERIES : natural := 0;
	constant VERSAL       : natural := 1;

	-- Device families (FAMILIES in finn.util.compressor_sched):
	-- target and LUTs per carry-chain slice
	constant FAMILY_7SERIES    : natural := 0;  -- SEVEN_SERIES, CARRY4
	constant FAMILY_VERSAL     : natural := 1;  -- VERSAL, LOOKAHEAD8
	constant FAMILY_ULTRASCALE : natural := 2;  -- SEVEN_SERIES, CARRY8

	function family_target(family : natural) return natural;
	function family_slice_luts(family : natural) return positive;
	function family_name(family : natural) return string;

	---------------------------------------------------------------------------
	-- Pool geometry
	---------------------------------------------------------------------------
	type pool_base_t is array(natural range <>) of natural;

	function init_pool_base(
		col_height : integer_vector;
		max_col    : natural;
		pool_slack : natural
	) return pool_base_t;

	function pool_cap(
		base : pool_base_t;
		c    : natural
	) return natural;

	---------------------------------------------------------------------------
	-- Working buffer bounds, mirrored by schedule_bounds() in
	-- finn.util.compressor_sched, which also sketches their derivation.  With
	-- B = n*w input bits: column c holds at most its supply (inputs plus
	-- carries, init_pool_base) plus POOL_SLACK; counters compress at least
	-- 3:2 per stage; every counter word and every LUT removes live bits.
	---------------------------------------------------------------------------
	constant POOL_SLACK : natural := 2;  -- a constant bit and a spare

	function stage_bound(n : positive) return positive;
	function sched_bound(n, w, np, stages : positive) return positive;
	function slice_bound(n, w, slice_luts : positive) return positive;

	---------------------------------------------------------------------------
	-- Per-column goal height
	---------------------------------------------------------------------------
	function adj_goal(col : integer; cbit : integer; target : natural) return integer;

	---------------------------------------------------------------------------
	-- Candidate ranking
	---------------------------------------------------------------------------
	function candidate_beats(
		diff_k, cost2_k, sin_k, sout_k : integer;
		diff_b, cost2_b, sin_b, sout_b : integer
	) return boolean;

	---------------------------------------------------------------------------
	-- Sizing helpers for dynamic-width counters
	---------------------------------------------------------------------------
	function ripple_width(in_h, out_h, goal : integer) return integer;

	function dualrail_width(in_h, out_h, in_h1, goal : integer) return integer;

	---------------------------------------------------------------------------
	-- Column-fit test
	---------------------------------------------------------------------------
	function fitsc(
		col, height : integer;
		in_h, out_h : integer;
		cbit        : integer;
		np, target  : natural
	) return boolean;

	---------------------------------------------------------------------------
	-- Cascade build result
	---------------------------------------------------------------------------
	type atom_type_vec is array(0 to MAX_ATOMS-1) of integer;
	type atom_relc_vec is array(0 to MAX_ATOMS-1) of integer;

	type casc_t is record
		natoms : integer;
		atype  : atom_type_vec;
		arelc  : atom_relc_vec;
		span   : integer;
		sin    : integer;
		sout   : integer;
		cost2  : integer;
	end record;

	function build_cascade(
		anchor  : integer;
		in_h    : integer_vector;
		out_h   : integer_vector;
		cbit    : integer;
		np      : integer;
		target  : natural;
		slots   : natural    -- LUT slots of a slice
	) return casc_t;

	---------------------------------------------------------------------------
	-- Slice placement first-fit
	---------------------------------------------------------------------------
	type slice_lut_vec is array(natural range <>) of natural;

	function first_fit_slice(
		slice_luts : slice_lut_vec;
		n_slices   : natural;
		need       : natural;
		cap        : natural
	) return natural;

	---------------------------------------------------------------------------
	-- Pack integer_vector into std_logic_vector (32 bits per word, little-endian).
	---------------------------------------------------------------------------
	function pack_to_slv(v : integer_vector) return std_logic_vector;

	---------------------------------------------------------------------------
	-- Empty vector constant (for initializing tail-recursive accumulation).
	---------------------------------------------------------------------------
	constant EMPTY_VEC : integer_vector(1 to 0) := (others => 0);

	---------------------------------------------------------------------------
	-- Ceiling log2
	---------------------------------------------------------------------------
	function clog2(n : positive) return natural;

	---------------------------------------------------------------------------
	-- Schedule metadata (returned alongside the word stream).
	---------------------------------------------------------------------------
	type sched_meta_t is record
		len           : natural;
		sig_pool_size : natural;  -- signal ids used, including the constant-0 id 0
		stages        : natural;  -- TAG_STAGE_BOUNDARY entries
	end record;

	-- Full schedule result.
	type schedule_result_t is record
		words : integer_vector;
		meta  : sched_meta_t;
	end record;

	-- add_multi schedule: uniform heap, no gate absorption, no accumulator.
	-- The result is clog2(n) + w bits wide.
	function compute_schedule_add(
		family    : natural;    -- FAMILY_*
		n         : positive;   -- number of addends
		w         : positive;   -- addend width
		is_signed : boolean     -- two's-complement addends
	) return schedule_result_t;

	-- The add_multi schedule from the cache index `cache` (the format is
	-- documented in finn.util.compressor_sched), computed if `cache` is empty
	-- or lacks its key.
	impure function schedule_add(
		cache     : string;
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return schedule_result_t;

	-- Whether the cache index `cache` holds the add_multi schedule of the key.
	impure function schedule_cached(
		cache     : string;
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return boolean;

	-- Dot-product schedules of compress_dotp, read from their cache only
	-- (finn.util.compressor_dotp, index "CSDOTP 1"). The key are the integer
	-- fields after the family: simd ww aw sw sa accu comb acc_kind products
	-- (0 radix 2, 1 Booth, 2 XNOR) enable preload.
	type dotp_meta_t is record
		found       : boolean;
		len         : natural;
		pool        : natural;
		pipe        : natural;
		rst_sig     : natural;
		en_neg_sig  : natural;
		input_width : natural;
		comp_width  : natural;
	end record;
	type dotp_schedule_t is record
		meta  : dotp_meta_t;
		words : integer_vector;
	end record;
	impure function schedule_dotp(cache : string; family : natural; key : integer_vector) return dotp_schedule_t;
	impure function dotp_cached(cache : string; family : natural; key : integer_vector) return dotp_meta_t;
end package;


package body schedule_core is

	---------------------------------------------------------------------------
	-- Utility functions
	---------------------------------------------------------------------------
	function tag_word(t : integer) return integer is
	begin
		return -(t + 1);
	end function;

	function clog2(n : positive) return natural is
		variable v : natural := n - 1;
		variable r : natural := 0;
	begin
		while v > 0 loop
			v := v / 2;
			r := r + 1;
		end loop;
		return r;
	end function;

	---------------------------------------------------------------------------
	-- Device families
	---------------------------------------------------------------------------
	function family_target(family : natural) return natural is
	begin
		return VERSAL when family = FAMILY_VERSAL else SEVEN_SERIES;
	end function;

	function family_slice_luts(family : natural) return positive is
	begin
		return 4 when family = FAMILY_7SERIES else 8;
	end function;

	function family_name(family : natural) return string is
	begin
		case family is
		when FAMILY_7SERIES => return "7series";
		when FAMILY_VERSAL  => return "versal";
		when others         => return "ultrascale";
		end case;
	end function;

	---------------------------------------------------------------------------
	-- Pool geometry
	---------------------------------------------------------------------------
	function init_pool_base(
		col_height : integer_vector;
		max_col    : natural;
		pool_slack : natural
	) return pool_base_t is
		variable b     : pool_base_t(0 to max_col);
		variable carry : natural := 0;
		variable supply : natural;
	begin
		b(0) := 0;
		for c in 0 to max_col - 1 loop
			if c <= col_height'high then
				supply := col_height(c) + carry;
			else
				supply := carry;
			end if;
			b(c + 1) := b(c) + supply + pool_slack;
			carry := (supply + 1) / 2;
		end loop;
		return b;
	end function;

	function pool_cap(base : pool_base_t; c : natural) return natural is
	begin
		return base(c + 1) - base(c);
	end function;

	---------------------------------------------------------------------------
	-- Working buffer bounds
	---------------------------------------------------------------------------
	function stage_bound(n : positive) return positive is
		variable h : natural  := 2*n;  -- largest column supply
		variable s : positive := 1;
	begin
		while h > 3 loop
			h := (2*h + 2) / 3;
			s := s + 1;
		end loop;
		return s;
	end function;

	function sched_bound(n, w, np, stages : positive) return positive is
	begin
		-- counters <= 10 words per removed bit, boundaries 5 + 2 per live
		-- bit (<= 3*B + 6*np*stages over all), tail <= 9*np + 15
		return 16*n*w + stages*(5 + 12*np) + 9*np + 15;
	end function;

	function slice_bound(n, w, slice_luts : positive) return positive is
	begin
		-- <= n*w LUTs, first fit: <= 2*n*w/slice_luts + 1 slices, one probed past
		return 2*n*w / slice_luts + 2;
	end function;

	---------------------------------------------------------------------------
	-- Per-column target height
	---------------------------------------------------------------------------
	function adj_goal(col : integer; cbit : integer; target : natural) return integer is
		variable base_val : integer;
		variable g        : integer;
	begin
		if cbit < 0 then return 2; end if;
		base_val := (5 when col <= 1 else 4) when target = VERSAL else
		            (5 when col  = 0 else 3);
		g := base_val - (cbit / (2**col)) mod 2;
		return 2 when g < 2 else g;
	end function;

	---------------------------------------------------------------------------
	-- Candidate ranking
	---------------------------------------------------------------------------
	function candidate_beats(
		diff_k, cost2_k, sin_k, sout_k : integer;
		diff_b, cost2_b, sin_b, sout_b : integer
	) return boolean is
	begin
		return true                            when diff_k * cost2_b > diff_b * cost2_k else
		       sin_k * sout_b > sin_b * sout_k when diff_k * cost2_b = diff_b * cost2_k else
		       false;
	end function;

	---------------------------------------------------------------------------
	-- Dynamic-width counter sizing
	---------------------------------------------------------------------------
	function ripple_width(in_h, out_h, goal : integer) return integer is
		constant w0   : integer := (in_h - 1) / 2;
		constant wlim : integer := (in_h + out_h + 1) / 2 - goal + 1;
		constant w    : integer := w0 when w0 < wlim else wlim;
	begin
		return 0                when in_h < 3 else
		       MAX_CASCADE_LENGTH when w > MAX_CASCADE_LENGTH else
		       w;
	end function;

	function dualrail_width(in_h, out_h, in_h1, goal : integer) return integer is
		function clamp(v : integer) return integer is
		begin
			return v when v <= MAX_CASCADE_LENGTH else MAX_CASCADE_LENGTH;
		end function;
		constant mh0_raw : integer := (in_h - 1) / 4;
		constant mh0_lim : integer := (in_h + out_h - goal + 1) / 4;
		constant mh0 : integer := 0 when in_h < 5 else clamp(mh0_raw when mh0_raw < mh0_lim else mh0_lim);
		constant mh1 : integer := 0 when in_h1 < 2 else clamp(in_h1 - 1);
		constant w   : integer := mh0 when mh0 < mh1 else mh1;
	begin
		return w when w <= MAX_CASCADE_LENGTH else MAX_CASCADE_LENGTH;
	end function;

	---------------------------------------------------------------------------
	-- Column-fit test
	---------------------------------------------------------------------------
	function fitsc(
		col, height : integer;
		in_h, out_h : integer;
		cbit        : integer;
		np, target  : natural
	) return boolean is
	begin
		return col >= 0 and col < np
		   and height <= in_h
		   and (in_h + out_h - height + 1 - adj_goal(col, cbit, target)) >= -1;
	end function;

	---------------------------------------------------------------------------
	-- Unified atom cascade builder
	---------------------------------------------------------------------------
	function build_cascade(
		anchor  : integer;
		in_h    : integer_vector;
		out_h   : integer_vector;
		cbit    : integer;
		np      : integer;
		target  : natural;
		slots   : natural    -- LUT slots of a slice
	) return casc_t is
		variable r      : casc_t := (natoms => 0, atype => (others => 0),
		                             arelc => (others => 0), span => 0,
		                             sin => 0, sout => 0, cost2 => 0);
		variable offset : integer := 0;
		variable slot   : integer := 0;
		function ih(c : integer) return integer is
		begin
			return in_h(c) when c >= 0 and c <= in_h'high else 0;
		end function;
		function oh(c : integer) return integer is
		begin
			return out_h(c) when c >= 0 and c <= out_h'high else 0;
		end function;

		-- try_atom: attempt to place an atom of the given type at current offset.
		-- Returns true and advances offset/slot/natoms on success.
		function try_atom(
			atype   : integer;
			ht0     : integer;
			offset  : integer
		) return boolean is
		begin
			case atype is
			when 2 =>
				return fitsc(anchor+offset, ht0, ih(anchor+offset), oh(anchor+offset), cbit, np, target);
			when 14 =>
				return fitsc(anchor+offset, ht0, ih(anchor+offset), oh(anchor+offset), cbit, np, target)
				   and fitsc(anchor+offset+1, 1, ih(anchor+offset+1), oh(anchor+offset+1), cbit, np, target);
			when 6 =>
				return fitsc(anchor+offset, ht0, ih(anchor+offset), oh(anchor+offset), cbit, np, target);
			when 222 =>
				return fitsc(anchor+offset, ht0, ih(anchor+offset), oh(anchor+offset), cbit, np, target)
				   and fitsc(anchor+offset+1, 2, ih(anchor+offset+1), oh(anchor+offset+1), cbit, np, target)
				   and fitsc(anchor+offset+2, 2, ih(anchor+offset+2), oh(anchor+offset+2), cbit, np, target);
			when others =>
				return false;
			end case;
		end function;

		-- Atom slot cost (number of LUT slots consumed)
		function atom_slots(atype : integer) return integer is
		begin
			case atype is
			when 2      => return 1;
			when 14     => return 2;
			when 6      => return 2;
			when 222    => return 2;
			when others => return 1;
			end case;
		end function;

		-- Atom column span
		function atom_span(atype : integer) return integer is
		begin
			case atype is
			when 2      => return 1;
			when 14     => return 2;
			when 6      => return 2;
			when 222    => return 3;
			when others => return 1;
			end case;
		end function;

		-- Height thresholds for first atom (carry-in adds +1)
		function first_ht(atype : integer) return integer is
		begin
			case atype is
			when 2      => return 3;
			when 14     => return 5;
			when 6      => return 7;
			when 222    => return 3;
			when others => return 3;
			end case;
		end function;

		-- Height thresholds for subsequent atoms
		function next_ht(atype : integer) return integer is
		begin
			case atype is
			when 2      => return 2;
			when 14     => return 4;
			when 6      => return 6;
			when 222    => return 2;
			when others => return 2;
			end case;
		end function;

		-- Whether an atom type is valid for this target
		function atom_valid(atype : integer) return boolean is
		begin
			case atype is
			when 2      => return true;
			when 14     => return true;
			when 6      => return target /= VERSAL;
			when 222    => return target = VERSAL;
			when others => return false;
			end case;
		end function;

		-- Atom type priority order: try largest first
		type atom_order_t is array(0 to 3) of integer;
		constant ATOM_ORDER : atom_order_t := (6, 14, 222, 2);

		variable ht      : integer;
		variable placed  : boolean;
		variable at      : integer;
	begin
		while slot < slots loop
			placed := false;
			for ai in 0 to 3 loop
				at := ATOM_ORDER(ai);
				if not atom_valid(at) then next; end if;
				if atom_slots(at) + slot > slots then next; end if;
				ht := first_ht(at) when slot = 0 else next_ht(at);
				if try_atom(at, ht, offset) then
					r.atype(r.natoms) := at;
					r.arelc(r.natoms) := offset;
					r.natoms := r.natoms + 1;
					slot   := slot + atom_slots(at);
					offset := offset + atom_span(at);
					placed := true;
					exit;
				end if;
			end loop;
			exit when not placed;
		end loop;
		r.span := offset;
		r.sin  := 1;   -- carry-in
		r.sout := 1;   -- carry-out
		r.cost2 := 0;
		for a in 0 to r.natoms - 1 loop
			case r.atype(a) is
			when 2   => r.sin := r.sin + 2;  r.sout := r.sout + 1;  r.cost2 := r.cost2 + 2;
			when 14  => r.sin := r.sin + 5;  r.sout := r.sout + 2;  r.cost2 := r.cost2 + 4;
			when 6   => r.sin := r.sin + 6;  r.sout := r.sout + 2;  r.cost2 := r.cost2 + 4;
			when 222 => r.sin := r.sin + 6;  r.sout := r.sout + 3;  r.cost2 := r.cost2 + 4;
			when others => null;
			end case;
		end loop;
		return r;
	end function;

	---------------------------------------------------------------------------
	-- Slice placement
	---------------------------------------------------------------------------
	function first_fit_slice(
		slice_luts : slice_lut_vec;
		n_slices   : natural;
		need       : natural;
		cap        : natural
	) return natural is
	begin
		for sx in 0 to n_slices - 1 loop
			if need + slice_luts(sx) <= cap then
				return sx;
			end if;
		end loop;
		return n_slices;
	end function;

	---------------------------------------------------------------------------
	-- Schedule packing
	---------------------------------------------------------------------------
	function pack_to_slv(v : integer_vector) return std_logic_vector is
		variable r : std_logic_vector(32 * v'length - 1 downto 0);
	begin
		for i in 0 to v'length - 1 loop
			r(32*i + 31 downto 32*i) := std_logic_vector(to_signed(v(v'left + i), 32));
		end loop;
		return r;
	end function;

	---------------------------------------------------------------------------
	-- Internal state passed through the compression.  The arrays, sized by
	-- compute_schedule_add from the buffer bounds, are separate array
	-- parameters: xsim keeps the index constraints of the first call for
	-- unconstrained record elements passed to a subprogram.
	--   pool, new_col            column c at pool_base(c), pool_cap() words
	--   pool_h, new_h            np+2 column heights, the top two stay 0
	--   slice_fill               LUTs used per slice
	--   sched                    the schedule
	---------------------------------------------------------------------------
	type state_t is record
		next_idx   : integer;
		n_slices   : integer;
		pl_pending : boolean;
		sched_ptr  : natural;
	end record;

	type params_t is record
		np     : natural;
		target : natural;
		slice_luts : natural;
	end record;

	---------------------------------------------------------------------------
	-- Bound checks.  The state is accessed by nested subprograms only, as
	-- passing it to a subprogram per word copies it in xsim.
	---------------------------------------------------------------------------
	procedure check_room(ptr, len : in natural) is
	begin
		assert ptr < len
			report "compute_schedule_add: schedule exceeds sched_bound()" severity failure;
	end procedure;

	---------------------------------------------------------------------------
	-- Assert that column c may grow to height h.
	---------------------------------------------------------------------------
	procedure check_col(base : in pool_base_t; c, h : in natural) is
	begin
		assert h <= pool_cap(base, c)
			report "compute_schedule_add: column " & integer'image(c) & " exceeds its pool region"
			severity failure;
	end procedure;

	---------------------------------------------------------------------------
	-- 7-slot candidate table (invariant fields).
	---------------------------------------------------------------------------
	type shape3_t is array(0 to 2) of integer;
	type cand_entry_t is record
		in_cols   : integer;
		in_shape  : shape3_t;
		out_cols  : integer;
		out_shape : shape3_t;
		cost2     : integer;
		sin       : integer;
		sout      : integer;
		tag       : integer;
	end record;
	type cand_table_t is array(0 to 6) of cand_entry_t;

	function init_cand_table return cand_table_t is
		variable t : cand_table_t;
	begin
		-- 0: TenSix [10]->[2,4] (Versal only)
		t(0) := (1, (10,0,0), 2, (2,4,0), 6, 10, 6, TAG_TEN_SIX);
		-- 1: FA [3]->[1,1]
		t(1) := (1, (3,0,0), 2, (1,1,0), 2, 3, 2, TAG_FA);
		-- 2: RippleSum (dynamic, placeholder)
		t(2) := (1, (0,0,0), 2, (0,0,0), 0, 0, 0, TAG_RIPPLE_SUM);
		-- 3: DualRailRippleSum (dynamic, placeholder)
		t(3) := (2, (0,0,0), 3, (0,0,0), 0, 0, 0, TAG_DUAL_RAIL_RIPPLE_SUM);
		-- 4: FiveTwo [5,2]->[1,2,1]
		t(4) := (2, (5,2,0), 3, (1,2,1), 4, 7, 4, TAG_COMP25);
		-- 5: SixThree [6]->[1,1,1]
		t(5) := (1, (6,0,0), 3, (1,1,1), 6, 6, 3, TAG_COMP63);
		-- 6: AtomCascade (dynamic, placeholder)
		t(6) := (0, (0,0,0), 0, (0,0,0), 0, 0, 0, 0);
		return t;
	end function;

	---------------------------------------------------------------------------
	-- Check if all columns have reached their goal height.
	---------------------------------------------------------------------------
	function reached(pool_h : integer_vector; goal_cbit : integer; p : params_t) return boolean is
	begin
		for c in 0 to p.np - 1 loop
			if pool_h(c) > adj_goal(c, goal_cbit, p.target) then
				return false;
			end if;
		end loop;
		return true;
	end function;

	---------------------------------------------------------------------------
	-- Compress one stage: greedy column sweep + merge.
	-- Emits directly into sched at s.sched_ptr.
	---------------------------------------------------------------------------
	procedure compress_one_stage(
		pool_base : in    pool_base_t;
		pool, pool_h, new_col, new_h, slice_fill, sched : inout integer_vector;
		s         : inout state_t;
		goal_cbit : in    integer;
		p         : in    params_t
	) is
		variable cands : cand_table_t := init_cand_table;

		-- Greedy loop variables
		variable rw, drw : integer;
		variable casc : casc_t;
		variable best : integer;
		variable fit  : boolean;
		variable stage_ncols : integer;

		-- Emission scratch
		variable n_in, n_out : integer;
		variable in_sigs : integer_vector(0 to 15) := (others => 0);
		variable out_sigs : integer_vector(0 to 5) := (others => 0);
		variable sig, carry_out_sig : integer;

		-- RippleSum scratch
		variable ripple_in  : integer_vector(0 to 8) := (others => 0);
		variable ripple_sum_v : integer_vector(0 to 3) := (others => 0);

		-- DualRail scratch
		variable dr_lo      : integer_vector(0 to 16) := (others => 0);
		variable dr_hi      : integer_vector(0 to 4)  := (others => 0);
		variable dr_sum_top : integer_vector(0 to 4)  := (others => 0);
		variable dr_sum_btm : integer_vector(0 to 3)  := (others => 0);

		-- Atom cascade scratch
		variable carry_v : integer;
		variable read_col, final_col, atom_cols, atom_tag : integer;
		variable atom_sums : integer_vector(0 to 2) := (others => 0);
		variable atom_cnt  : integer_vector(0 to 2) := (others => 0);
		variable is_last_atom : boolean;
		variable n_luts, bel_off : integer;
		variable pl_slice, pl_bel : integer;

		procedure emit(w : integer) is
		begin
			check_room(s.sched_ptr, sched'length);
			sched(s.sched_ptr) := w;
			s.sched_ptr := s.sched_ptr + 1;
		end procedure;

		-- First-fit `need` LUTs into a slice: pl_slice, pl_bel.
		procedure place(need : natural) is
		begin
			pl_slice := first_fit_slice(
				slice_lut_vec(slice_fill(0 to s.n_slices - 1)), s.n_slices, need, p.slice_luts);
			assert pl_slice < slice_fill'length
				report "compute_schedule_add: slices exceed slice_bound()" severity failure;
			pl_bel := slice_fill(pl_slice);
			slice_fill(pl_slice) := slice_fill(pl_slice) + need;
			if pl_slice = s.n_slices then s.n_slices := s.n_slices + 1; end if;
		end procedure;


	begin
		-- Clear stage outputs
		new_h := (others => 0);

		-- Stage column count
		stage_ncols := 0;
		for c in 0 to p.np - 1 loop
			if pool_h(c) > 0 then stage_ncols := c + 1; end if;
		end loop;

		-- Greedy: sweep columns, pick best counter while over goal
		for anchor in 0 to p.np - 1 loop
			while pool_h(anchor) >= 3 and (pool_h(anchor) + new_h(anchor)) > adj_goal(anchor, goal_cbit, p.target) loop

				-- Refresh dynamic candidates 2/3/6
				rw := ripple_width(pool_h(anchor), new_h(anchor), adj_goal(anchor, goal_cbit, p.target));
				cands(2).sin   := 2*rw + 1;
				cands(2).sout  := rw + 1;
				cands(2).cost2 := 2*rw;

				drw := dualrail_width(pool_h(anchor), new_h(anchor), pool_h(anchor+1), adj_goal(anchor, goal_cbit, p.target));
				cands(3).sin   := 5*drw + 2;
				cands(3).sout  := 2*drw + 2;
				cands(3).cost2 := 4*drw;

				casc := build_cascade(anchor, pool_h(0 to p.np+1), new_h(0 to p.np+1),
				                      goal_cbit, p.np, p.target, p.slice_luts);
				cands(6).sin   := casc.sin;
				cands(6).sout  := casc.sout;
				cands(6).cost2 := casc.cost2;

				-- Rank fitting candidates
				best := -1;
				for k in 0 to 6 loop
					fit := true;
					-- Skip Versal-only on 7-series
					if p.target /= VERSAL and (k = 0 or k = 2 or k = 3) then
						fit := false;
					end if;
					if fit then
						case k is
						when 2 => fit := (rw > 0);
						when 3 => fit := (drw > 0);
						when 6 =>
							fit := (casc.natoms > 0);
							if p.target = VERSAL then
								fit := fit and ((stage_ncols - anchor) >= 4);
							end if;
						when others =>
							-- Fixed-shape fit check
							for i in 0 to cands(k).in_cols - 1 loop
								if not (cands(k).in_shape(i) <= pool_h(anchor+i)
								        and (pool_h(anchor+i) + new_h(anchor+i) - cands(k).in_shape(i) + cands(k).out_shape(i)
								             - adj_goal(anchor+i, goal_cbit, p.target)) >= -1) then
									fit := false;
								end if;
							end loop;
						end case;
					end if;
					if fit then
						if best < 0 then
							best := k;
						else
							if candidate_beats(
								cands(k).sin    - cands(k).sout,    cands(k).cost2,    cands(k).sin,    cands(k).sout,
								cands(best).sin - cands(best).sout, cands(best).cost2, cands(best).sin, cands(best).sout) then
								best := k;
							end if;
						end if;
					end if;
				end loop;

				exit when best < 0;

				-- Apply chosen counter
				case best is
				when 2 =>  -- RippleSum(rw) [2w+1]->[1,w]
					for m in 0 to 2*rw loop
						ripple_in(m) := pool(pool_base(anchor) + pool_h(anchor) - 1);
						pool_h(anchor) := pool_h(anchor) - 1;
					end loop;
					carry_out_sig := s.next_idx;
					s.next_idx := s.next_idx + 1;
					if anchor < p.np then
						new_col(pool_base(anchor) + new_h(anchor)) := carry_out_sig;
						new_h(anchor) := new_h(anchor) + 1;
					end if;
					for m in 0 to rw - 1 loop
						sig := s.next_idx;
						s.next_idx := s.next_idx + 1;
						ripple_sum_v(m) := sig;
						if anchor + 1 < p.np then
							new_col(pool_base(anchor+1) + new_h(anchor+1)) := sig;
							new_h(anchor+1) := new_h(anchor+1) + 1;
						end if;
					end loop;
					emit(tag_word(TAG_RIPPLE_SUM));
					emit(7 + 3*rw);
					emit(rw);
					emit(ripple_in(0));  -- carry_in
					for m in 0 to rw - 1 loop
						emit(ripple_in(1 + 2*m));  -- a_m
						emit(ripple_in(2 + 2*m));  -- b_m
					end loop;
					emit(carry_out_sig);
					for m in 0 to rw - 1 loop emit(ripple_sum_v(m)); end loop;
					-- Placement
					place(rw);
					emit(pl_slice);
					emit(pl_bel);

				when 3 =>  -- DualRailRippleSum(drw)
					for m in 0 to 4*drw loop
						dr_lo(m) := pool(pool_base(anchor) + pool_h(anchor) - 1);
						pool_h(anchor) := pool_h(anchor) - 1;
					end loop;
					for m in 0 to drw loop
						dr_hi(m) := pool(pool_base(anchor+1) + pool_h(anchor+1) - 1);
						pool_h(anchor+1) := pool_h(anchor+1) - 1;
					end loop;
					carry_out_sig := s.next_idx;  s.next_idx := s.next_idx + 1;
					if anchor < p.np then
						new_col(pool_base(anchor) + new_h(anchor)) := carry_out_sig;
						new_h(anchor) := new_h(anchor) + 1;
					end if;
					for m in 0 to drw loop
						sig := s.next_idx;  s.next_idx := s.next_idx + 1;
						dr_sum_top(m) := sig;
						if anchor + 1 < p.np then
							new_col(pool_base(anchor+1) + new_h(anchor+1)) := sig;
							new_h(anchor+1) := new_h(anchor+1) + 1;
						end if;
					end loop;
					for m in 0 to drw - 1 loop
						sig := s.next_idx;  s.next_idx := s.next_idx + 1;
						dr_sum_btm(m) := sig;
						if anchor + 2 < p.np then
							new_col(pool_base(anchor+2) + new_h(anchor+2)) := sig;
							new_h(anchor+2) := new_h(anchor+2) + 1;
						end if;
					end loop;
					emit(tag_word(TAG_DUAL_RAIL_RIPPLE_SUM));
					emit(11 + 7*drw);
					emit(drw);
					emit(dr_lo(0));   -- carry_in_top
					emit(dr_hi(0));   -- carry_in_btm
					for m in 0 to 4*drw - 1 loop emit(dr_lo(1 + m)); end loop;
					for m in 0 to drw - 1   loop emit(dr_hi(1 + m)); end loop;
					emit(carry_out_sig);
					for m in 0 to drw     loop emit(dr_sum_top(m)); end loop;
					for m in 0 to drw - 1 loop emit(dr_sum_btm(m)); end loop;
					-- Two placements
					place(drw);
					emit(pl_slice);  emit(pl_bel);
					place(drw);
					emit(pl_slice);  emit(pl_bel);

				when 6 =>
					-- Unified atom cascade: per-atom emit
					final_col := anchor + casc.span;
					carry_v := pool(pool_base(anchor) + pool_h(anchor) - 1);
					pool_h(anchor) := pool_h(anchor) - 1;
					n_luts := 0;
					for a in 0 to casc.natoms - 1 loop
						if casc.atype(a) = 2 then n_luts := n_luts + 1;
						else n_luts := n_luts + 2;
						end if;
					end loop;
					place(n_luts);
					bel_off := 0;
					for a in 0 to casc.natoms - 1 loop
						read_col := anchor + casc.arelc(a);
						is_last_atom := (a = casc.natoms - 1);
						case casc.atype(a) is
						when 2 =>
							atom_cols := 1;  atom_cnt := (2, 0, 0);  atom_tag := TAG_ATOM2;
						when 14 =>
							atom_cols := 2;  atom_cnt := (4, 1, 0);  atom_tag := TAG_ATOM14;
						when 6 =>
							atom_cols := 2;  atom_cnt := (6, 0, 0);  atom_tag := TAG_ATOM06;
						when 222 =>
							atom_cols := 3;  atom_cnt := (2, 2, 2);  atom_tag := TAG_ATOM222;
						when others =>
							atom_cols := 1;  atom_cnt := (2, 0, 0);  atom_tag := TAG_ATOM2;
						end case;
						n_in := 0;
						for i in 0 to atom_cols - 1 loop
							for m in 0 to atom_cnt(i) - 1 loop
								in_sigs(n_in) := pool(pool_base(read_col+i) + pool_h(read_col+i) - 1);
								pool_h(read_col+i) := pool_h(read_col+i) - 1;
								n_in := n_in + 1;
							end loop;
						end loop;
						for i in 0 to atom_cols - 1 loop
							sig := s.next_idx;  s.next_idx := s.next_idx + 1;
							atom_sums(i) := sig;
							if read_col + i < p.np then
								new_col(pool_base(read_col+i) + new_h(read_col+i)) := sig;
								new_h(read_col+i) := new_h(read_col+i) + 1;
							end if;
						end loop;
						sig := s.next_idx;  s.next_idx := s.next_idx + 1;
						if is_last_atom and final_col < p.np then
							new_col(pool_base(final_col) + new_h(final_col)) := sig;
							new_h(final_col) := new_h(final_col) + 1;
						end if;
						emit(tag_word(atom_tag));
						emit(6 + n_in + atom_cols);
						emit(carry_v);
						for m in 0 to n_in - 1 loop emit(in_sigs(m)); end loop;
						for i in 0 to atom_cols - 1 loop emit(atom_sums(i)); end loop;
						emit(sig);  -- carry_out
						emit(pl_slice);
						emit(pl_bel + bel_off);
						if casc.atype(a) = 2 then bel_off := bel_off + 1;
						else bel_off := bel_off + 2;
						end if;
						carry_v := sig;
					end loop;

				when others =>  -- Fixed-shape counters (0=TenSix, 1=FA, 4=FiveTwo, 5=SixThree)
					n_in := 0;
					for i in 0 to cands(best).in_cols - 1 loop
						for m in 0 to cands(best).in_shape(i) - 1 loop
							in_sigs(n_in) := pool(pool_base(anchor+i) + pool_h(anchor+i) - 1);
							pool_h(anchor+i) := pool_h(anchor+i) - 1;
							n_in := n_in + 1;
						end loop;
					end loop;
					n_out := 0;
					for j in 0 to cands(best).out_cols - 1 loop
						for m in 0 to cands(best).out_shape(j) - 1 loop
							sig := s.next_idx;  s.next_idx := s.next_idx + 1;
							out_sigs(n_out) := sig;
							if anchor + j < p.np then
								new_col(pool_base(anchor+j) + new_h(anchor+j)) := sig;
								new_h(anchor+j) := new_h(anchor+j) + 1;
							end if;
							n_out := n_out + 1;
						end loop;
					end loop;
					emit(tag_word(cands(best).tag));
					emit(2 + n_in + n_out);
					for m in 0 to n_in - 1  loop emit(in_sigs(m));  end loop;
					for m in 0 to n_out - 1 loop emit(out_sigs(m)); end loop;

				end case;
			end loop;  -- while column over goal
		end loop;  -- anchor sweep

		-- End-stage merge: the stage outputs go on top of the leftovers, so
		-- that bits left alone sink and may pass several stages untouched.
		for c in 0 to p.np - 1 loop
			check_col(pool_base, c, pool_h(c) + new_h(c));
			for m in 0 to new_h(c) - 1 loop
				pool(pool_base(c) + pool_h(c) + m) := new_col(pool_base(c) + m);
			end loop;
			pool_h(c) := pool_h(c) + new_h(c);
		end loop;

		s.pl_pending := true;
	end procedure;

	---------------------------------------------------------------------------
	-- Emit a stage boundary marker.
	-- Every live pool bit is remapped through a fresh signal; the compressor
	-- instantiation loop decides register vs wire via Bresenham.
	---------------------------------------------------------------------------
	procedure emit_stage_boundary(
		pool_base : in    pool_base_t;
		pool, pool_h, sched : inout integer_vector;
		s         : inout state_t;
		p         : in    params_t;
		stage_idx : in    natural
	) is
		variable hdr : natural;
		variable sig : integer;
		variable n_bits : natural;

		procedure emit(w : integer) is
		begin
			check_room(s.sched_ptr, sched'length);
			sched(s.sched_ptr) := w;
			s.sched_ptr := s.sched_ptr + 1;
		end procedure;
	begin
		hdr := s.sched_ptr;
		emit(tag_word(TAG_STAGE_BOUNDARY));
		emit(0);            -- LEN (backpatched)
		emit(stage_idx);    -- STAGE_IDX
		emit(0);            -- NUM_STAGES (backpatched)
		emit(0);            -- N (backpatched)
		n_bits := 0;
		for c in 0 to p.np - 1 loop
			for r in 0 to pool_h(c) - 1 loop
				sig := s.next_idx;
				s.next_idx := s.next_idx + 1;
				emit(pool(pool_base(c) + r));  -- src
				emit(sig);                          -- out
				pool(pool_base(c) + r) := sig;
				n_bits := n_bits + 1;
			end loop;
		end loop;
		sched(hdr + 1) := 5 + 2 * n_bits;  -- LEN
		sched(hdr + 4) := n_bits;           -- N
	end procedure;

	---------------------------------------------------------------------------
	-- Emit constant bits (one TAG_CONST per set bit in cbit).
	---------------------------------------------------------------------------
	procedure emit_constants(
		pool_base : in    pool_base_t;
		pool, pool_h, sched : inout integer_vector;
		s         : inout state_t;
		cbit      : in    integer;
		p         : in    params_t
	) is
		variable sig : integer;

		procedure emit(w : integer) is
		begin
			check_room(s.sched_ptr, sched'length);
			sched(s.sched_ptr) := w;
			s.sched_ptr := s.sched_ptr + 1;
		end procedure;
	begin
		for c in 0 to p.np - 1 loop
			if ((cbit / (2**c)) mod 2) = 1 then
				sig := s.next_idx;
				s.next_idx := s.next_idx + 1;
				emit(tag_word(TAG_CONST));
				emit(3);
				emit(sig);
				check_col(pool_base, c, pool_h(c) + 1);
				pool(pool_base(c) + pool_h(c)) := sig;
				pool_h(c) := pool_h(c) + 1;
			end if;
		end loop;
	end procedure;

	---------------------------------------------------------------------------
	-- Emit final adder (ternary or quaternary).
	---------------------------------------------------------------------------
	procedure emit_final_adder(
		pool_base : in    pool_base_t;
		pool, pool_h, sched : inout integer_vector;
		s         : inout state_t;
		p         : in    params_t
	) is
		variable any_gt1 : boolean := false;
		variable adder_ncols : integer := 0;
		variable aa, bb, cc4, dd : integer_vector(0 to p.np - 1) := (others => 0);
		variable t0, t1 : integer := 0;
		variable Wa, Wb, Wc, Wd, max_w : integer := 0;
		variable out_src : integer_vector(0 to p.np + 1) := (others => 0);
		variable sig : integer;

		procedure emit(w : integer) is
		begin
			check_room(s.sched_ptr, sched'length);
			sched(s.sched_ptr) := w;
			s.sched_ptr := s.sched_ptr + 1;
		end procedure;
	begin
		for c in 0 to p.np - 1 loop
			if pool_h(c) > 1 then any_gt1 := true; end if;
		end loop;

		if not any_gt1 then
			return;
		end if;

		for c in 0 to p.np - 1 loop
			if pool_h(c) > 0 then adder_ncols := c + 1; end if;
		end loop;
		for c in 0 to adder_ncols - 1 loop
			if pool_h(c) > 0 then aa(c) := pool(pool_base(c) + 0); end if;
			if pool_h(c) > 1 then bb(c) := pool(pool_base(c) + 1); end if;
			if pool_h(c) > 2 then cc4(c) := pool(pool_base(c) + 2); end if;
			if pool_h(c) > 3 then dd(c)  := pool(pool_base(c) + 3); end if;
		end loop;

		if p.target /= VERSAL then
			-- Ternary: transfers are column-0 bits 3 and 4
			if pool_h(0) > 3 then t0 := pool(pool_base(0) + 3); end if;
			if pool_h(0) > 4 then t1 := pool(pool_base(0) + 4); end if;
		else
			-- Quaternary: transfers are 5th row of cols 0 and 1
			if pool_h(0) > 4 then t0 := pool(pool_base(0) + 4); end if;
			if adder_ncols > 1 and pool_h(1) > 4 then t1 := pool(pool_base(1) + 4); end if;
		end if;

		for c in 0 to adder_ncols - 1 loop
			if aa(c) /= 0  then Wa := c + 1; end if;
			if bb(c) /= 0  then Wb := c + 1; end if;
			if cc4(c) /= 0 then Wc := c + 1; end if;
			if dd(c) /= 0  then Wd := c + 1; end if;
		end loop;

		-- Force minimum width 1 on Versal
		if p.target = VERSAL then
			if Wa < 1 then Wa := 1; end if;
			if Wb < 1 then Wb := 1; end if;
			if Wc < 1 then Wc := 1; end if;
			if Wd < 1 then Wd := 1; end if;
		end if;

		-- Clear pool, allocate adder outputs
		pool_h := (others => 0);
		for c in 0 to adder_ncols + 1 loop
			sig := s.next_idx;
			s.next_idx := s.next_idx + 1;
			out_src(c) := sig;
			if c < p.np then
				pool(pool_base(c) + 0) := sig;
				pool_h(c) := 1;
			end if;
		end loop;

		if p.target /= VERSAL then
			-- Ternary adder
			emit(tag_word(TAG_TERNARY_ADDER));
			emit(Wa + Wb + Wc + adder_ncols + 10);
			emit(adder_ncols);
			emit(Wa);  emit(Wb);  emit(Wc);
			emit(t0);  emit(t1);
			for c in 0 to Wa - 1 loop emit(aa(c)); end loop;
			for c in 0 to Wb - 1 loop emit(bb(c)); end loop;
			for c in 0 to Wc - 1 loop emit(cc4(c)); end loop;
			for c in 0 to adder_ncols + 1 loop emit(out_src(c)); end loop;
		else
			-- Quaternary adder
			max_w := Wa;
			if Wb > max_w then max_w := Wb; end if;
			if Wc > max_w then max_w := Wc; end if;
			if Wd > max_w then max_w := Wd; end if;
			emit(tag_word(TAG_QUATERNARY_ADDER));
			emit((Wa + Wb + Wc + Wd) + adder_ncols + 12);
			emit(adder_ncols);
			emit(Wa);  emit(Wb);  emit(Wc);  emit(Wd);
			emit(2 * max_w);  -- num_luts
			emit(t0);  emit(t1);
			for c in 0 to Wa - 1 loop emit(aa(c)); end loop;
			for c in 0 to Wb - 1 loop emit(bb(c)); end loop;
			for c in 0 to Wc - 1 loop emit(cc4(c)); end loop;
			for c in 0 to Wd - 1 loop emit(dd(c)); end loop;
			for c in 0 to adder_ncols + 1 loop emit(out_src(c)); end loop;
		end if;
	end procedure;

	---------------------------------------------------------------------------
	-- Emit result extraction.
	---------------------------------------------------------------------------
	procedure emit_result(
		pool_base : in    pool_base_t;
		pool, pool_h, sched : inout integer_vector;
		s         : inout state_t;
		p         : in    params_t
	) is
		procedure emit(w : integer) is
		begin
			check_room(s.sched_ptr, sched'length);
			sched(s.sched_ptr) := w;
			s.sched_ptr := s.sched_ptr + 1;
		end procedure;
	begin
		emit(tag_word(TAG_RESULT));
		emit(p.np + 3);
		emit(p.np);
		-- MSB-first
		for c in p.np - 1 downto 0 loop
			if pool_h(c) > 0 then
				emit(pool(pool_base(c)));
			else
				emit(0);
			end if;
		end loop;
	end procedure;

	---------------------------------------------------------------------------
	-- compute_schedule_add: entry point.
	---------------------------------------------------------------------------
	function compute_schedule_add(
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return schedule_result_t is
		constant np         : positive := clog2(n) + w;
		constant target     : natural  := family_target(family);
		constant slice_luts : positive := family_slice_luts(family);
		constant max_col    : natural  := np + 2;

		-- Uniform heap: N addends across W columns
		function col_height return integer_vector is
			variable h : integer_vector(0 to max_col - 1) := (others => 0);
		begin
			h(0 to w - 1) := (others => n);
			return h;
		end function;
		constant POOL_BASE : pool_base_t(0 to max_col) := init_pool_base(col_height, max_col, POOL_SLACK);
		constant POOL_SIZE : natural  := POOL_BASE(np);
		constant STAGES    : positive := stage_bound(n);

		constant p : params_t := (np => np, target => target, slice_luts => slice_luts);
		variable s : state_t := (next_idx => 1, n_slices => 0, pl_pending => false, sched_ptr => 0);  -- sig 0 is constant 0
		variable pool, new_col : integer_vector(0 to POOL_SIZE - 1) := (others => 0);
		variable pool_h, new_h : integer_vector(0 to max_col - 1) := (others => 0);
		variable slice_fill : integer_vector(0 to slice_bound(n, w, slice_luts) - 1) := (others => 0);
		variable sched : integer_vector(0 to sched_bound(n, w, np, STAGES) - 1) := (others => 0);
		-- Baugh-Wooley constant
		constant cbit : natural := (2**np - n * 2**(w - 1)) when is_signed else 0;
		-- Stage boundary tracking for TAG_STAGE_BOUNDARY backpatch
		type idx_array is array(natural range <>) of natural;
		variable boundary_hdrs : idx_array(0 to STAGES - 1) := (others => 0);
		variable stage_count : natural := 0;
	begin
		-- Assign input bits to pool
		for c in 0 to w - 1 loop
			for r in 0 to n - 1 loop
				if c < np then
					pool(POOL_BASE(c) + pool_h(c)) := s.next_idx;
					pool_h(c) := pool_h(c) + 1;
				end if;
				s.next_idx := s.next_idx + 1;
			end loop;
		end loop;

		-- Phase 0: compress to goal (iterative loop)
		-- Emit TAG_STAGE_BOUNDARY at each stage boundary for deferred
		-- pipeline register insertion.  NUM_STAGES is backpatched.
		while not reached(pool_h, cbit, p) loop
			if s.pl_pending then
				assert stage_count < STAGES
					report "compute_schedule_add: stages exceed stage_bound()" severity failure;
				boundary_hdrs(stage_count) := s.sched_ptr;
				emit_stage_boundary(POOL_BASE, pool, pool_h, sched, s, p, stage_count);
				stage_count := stage_count + 1;
			end if;
			s.pl_pending := false;
			compress_one_stage(POOL_BASE, pool, pool_h, new_col, new_h, slice_fill, sched, s, cbit, p);
		end loop;
		-- Final boundary after last stage
		if s.pl_pending then
			assert stage_count < STAGES
				report "compute_schedule_add: stages exceed stage_bound()" severity failure;
			boundary_hdrs(stage_count) := s.sched_ptr;
			emit_stage_boundary(POOL_BASE, pool, pool_h, sched, s, p, stage_count);
			stage_count := stage_count + 1;
		end if;
		s.pl_pending := false;
		-- Backpatch NUM_STAGES in all boundary records (offset 3)
		for i in 0 to stage_count - 1 loop
			sched(boundary_hdrs(i) + 3) := stage_count;
		end loop;

		-- Fold constants
		emit_constants(POOL_BASE, pool, pool_h, sched, s, cbit, p);

		-- Final adder
		emit_final_adder(POOL_BASE, pool, pool_h, sched, s, p);

		-- Result extraction
		emit_result(POOL_BASE, pool, pool_h, sched, s, p);

		return (
			words => sched(0 to s.sched_ptr - 1),
			meta  => (
				len           => s.sched_ptr,
				sig_pool_size => s.next_idx,
				stages        => stage_count
			)
		);
	end function;

	---------------------------------------------------------------------------
	-- Schedule cache: an index file dispatching to one hex file per schedule
	-- (format in finn.util.compressor_sched), read by readline + hread.
	--
	-- Vivado synthesis only evaluates readline and read(line, integer |
	-- character) on the index, so its lines are consumed left to right, never
	-- indexed, sliced or attributed, and all loops are bounded.  The format
	-- sidesteps the tool bugs:
	--  - CR-1290712: synthesis never reports the end of a line to
	--    read(line, character, good).  The family token ends in a space within
	--    a bounded loop, and the file name has its length in front.
	--  - CR-1290740: synthesis reads negative integers as 0.  The index holds
	--    non-negative integers only; the schedule words, negative tags
	--    included, are 32-bit two's-complement hex words.
	--  - CR-1290744: synthesis consumes the delimiter following an integer it
	--    reads, xsim does not.  Spaces are skipped before reading the file
	--    name.
	--  - CR-1290738: xelab crashes (SIGSEGV) on a tab next to an integer.
	--    Fields are separated by single spaces.
	---------------------------------------------------------------------------
	constant CACHE_MAGIC : string := "CSW128";
	constant CACHE_REV   : natural := 1;
	constant CACHE_LINE  : natural := 128;  -- 32-bit words per hex line
	constant CACHE_TOKEN : natural := 16;   -- longest family token
	constant NAME_MAX    : natural := 256;  -- longest schedule file name

	type cache_entry_t is record
		found    : boolean;
		words    : natural;
		pool     : natural;
		stages   : natural;
		lines    : natural;
		name     : string(1 to NAME_MAX);
		name_len : natural;
	end record;

	-- The directory part of a path, including its trailing '/'.
	function dir_of(path : string) return string is
		variable last : natural := path'low - 1;
	begin
		for i in path'range loop
			if path(i) = '/' then
				last := i;
			end if;
		end loop;
		return path(path'low to last);
	end function;

	-- Looks up the index entry of a key.
	impure function cache_find(
		cache     : string;
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return cache_entry_t is
		constant NAME : string := family_name(family);
		file f : text open read_mode is cache;
		variable l : line;
		variable c : character;
		variable good, magic, match : boolean;
		variable len : natural;
		variable k, v_rev, v_n, v_w, v_s : integer;
		variable e : cache_entry_t;
	begin
		e.found := false;
		readline(f, l);
		magic := true;
		for i in CACHE_MAGIC'range loop
			read(l, c, good);
			magic := magic and good and c = CACHE_MAGIC(i);
		end loop;
		assert magic report "schedule_add: " & cache & " is not a schedule cache index" severity failure;
		read(l, v_rev);
		assert v_rev = CACHE_REV
			report "schedule_add: " & cache & " has format revision " & integer'image(v_rev) &
			       ", expected " & integer'image(CACHE_REV)
			severity failure;
		readline(f, l);
		read(l, k);
		for i in 1 to k loop
			readline(f, l);
			-- family token up to its space (CR-1290712), then the integers
			match := true;
			len   := 0;
			for j in 1 to CACHE_TOKEN loop
				read(l, c, good);
				exit when not good or c = ' ';
				len := j;
				if j > NAME'length or c /= NAME(j) then
					match := false;
				end if;
			end loop;
			if match and len = NAME'length then
				read(l, v_n);  read(l, v_w);  read(l, v_s);
				if v_n = n and v_w = w and (v_s = 1) = is_signed then
					e.found := true;
					read(l, e.words);  read(l, e.pool);  read(l, e.stages);  read(l, e.lines);
					read(l, e.name_len);
					-- Skip the space after the length, which synthesis has
					-- already consumed (CR-1290744); the name has no spaces.
					for j in 1 to 8 loop
						read(l, c);
						exit when c /= ' ';
					end loop;
					e.name(1) := c;
					-- Bounded by the length rather than by the end of the line (CR-1290712).
					for j in 2 to NAME_MAX loop
						exit when j > e.name_len;
						read(l, c);
						e.name(j) := c;
					end loop;
					exit;
				end if;
			end if;
		end loop;
		file_close(f);
		return e;
	end function;

	-- The words of a schedule file: CACHE_LINE words of 8 hex digits per line,
	-- the first in the leftmost digits, the last line zero-padded.  Read as
	-- hex rather than as integers for the negative tags (CR-1290740).
	impure function cache_words(path : string; words, lines : natural) return integer_vector is
		file f : text open read_mode is path;
		variable l : line;
		variable u : std_ulogic_vector(32*CACHE_LINE - 1 downto 0);
		variable r : integer_vector(0 to words - 1);
		variable i : natural := 0;
	begin
		for k in 1 to lines loop
			readline(f, l);
			hread(l, u);
			for j in CACHE_LINE - 1 downto 0 loop
				exit when i = words;
				r(i) := to_integer(signed(u(32*j + 31 downto 32*j)));
				i := i + 1;
			end loop;
		end loop;
		file_close(f);
		assert i = words report "schedule_add: " & path & ": payload too short" severity failure;
		return r;
	end function;

	impure function schedule_add(
		cache     : string;
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return schedule_result_t is
		variable e : cache_entry_t;
	begin
		if cache'length > 0 then
			e := cache_find(cache, family, n, w, is_signed);
			if e.found then
				-- schedule files lie beside the index
				return (
					words => cache_words(dir_of(cache) & e.name(1 to e.name_len), e.words, e.lines),
					meta  => (len => e.words, sig_pool_size => e.pool, stages => e.stages)
				);
			end if;
		end if;
		return compute_schedule_add(family, n, w, is_signed);
	end function;

	impure function schedule_cached(
		cache     : string;
		family    : natural;
		n         : positive;
		w         : positive;
		is_signed : boolean
	) return boolean is
	begin
		return cache'length > 0 and cache_find(cache, family, n, w, is_signed).found;
	end function;

	-- Dot-product schedules ----------------------------------------------------
	constant DOTP_MAGIC : string := "CSDOTP";

	type dotp_entry_t is record
		meta     : dotp_meta_t;
		lines    : natural;
		name     : string(1 to NAME_MAX);
		name_len : natural;
	end record;

	impure function dotp_find(cache : string; family : natural; key : integer_vector) return dotp_entry_t is
		constant NAME : string := family_name(family);
		file f : text open read_mode is cache;
		variable l : line;
		variable c : character;
		variable good, magic, match : boolean;
		variable len : natural;
		variable k, v, v_rev : integer;
		variable e : dotp_entry_t;
	begin
		e.meta.found := false;
		readline(f, l);
		magic := true;
		for i in DOTP_MAGIC'range loop
			read(l, c, good);
			magic := magic and good and c = DOTP_MAGIC(i);
		end loop;
		assert magic report "compress_dotp: " & cache & " is not a dot-product schedule cache" severity failure;
		read(l, v_rev);
		assert v_rev = 1 report "compress_dotp: " & cache & ": format revision " & integer'image(v_rev) severity failure;
		readline(f, l);
		read(l, k);
		for i in 1 to k loop
			readline(f, l);
			-- family token up to its space (CR-1290712), then the integers
			match := true;
			len   := 0;
			for j in 1 to CACHE_TOKEN loop
				read(l, c, good);
				exit when not good or c = ' ';
				len := j;
				if j > NAME'length or c /= NAME(j) then
					match := false;
				end if;
			end loop;
			match := match and len = NAME'length;
			if match then
				for j in key'range loop
					read(l, v);
					match := match and v = key(j);
				end loop;
			end if;
			if match then
				e.meta.found := true;
				read(l, e.meta.len);  read(l, e.meta.pool);  read(l, e.meta.pipe);
				read(l, e.meta.rst_sig);  read(l, e.meta.en_neg_sig);
				read(l, e.meta.input_width);  read(l, e.meta.comp_width);
				read(l, e.lines);  read(l, e.name_len);
				-- the space after the length, already consumed by synthesis (CR-1290744)
				for j in 1 to 8 loop
					read(l, c);
					exit when c /= ' ';
				end loop;
				e.name(1) := c;
				for j in 2 to NAME_MAX loop
					exit when j > e.name_len;
					read(l, c);
					e.name(j) := c;
				end loop;
				exit;
			end if;
		end loop;
		file_close(f);
		return e;
	end function;

	impure function dotp_cached(cache : string; family : natural; key : integer_vector) return dotp_meta_t is
		variable e : dotp_entry_t;
	begin
		if cache'length = 0 then
			e.meta.found := false;
			return e.meta;
		end if;
		e := dotp_find(cache, family, key);
		return e.meta;
	end function;

	impure function schedule_dotp(cache : string; family : natural; key : integer_vector) return dotp_schedule_t is
		variable e : dotp_entry_t;
	begin
		assert cache'length > 0
			report "compress_dotp: dot-product schedules come from a cache, CACHE is empty" severity failure;
		e := dotp_find(cache, family, key);
		assert e.meta.found
			report "compress_dotp: no schedule of " & family_name(family) & " in " & cache severity failure;
		return (meta => e.meta, words => cache_words(dir_of(cache) & e.name(1 to e.name_len), e.meta.len, e.lines));
	end function;

end package body;
