-------------------------------------------------------------------------------
-- Copyright (C) Advanced Micro Devices, Inc.
-- SPDX-License-Identifier: BSD-3-Clause
--
-- @brief	Fabric dot products on compressor trees, schedules from the cache.
-- @author	Thomas B. Preußer <thomas.preusser@amd.com>
--
-- @description
--	PE dot products of SIMD products w(pe)(i) * a(i), accumulated until
--	`last` (compress_dotp_core.sv). The schedule is read from the
--	dot-product cache CACHE (finn.util.compressor_dotp, "CSDOTP 1") at
--	elaboration; a key missing from it fails the elaboration. PRELOAD is the
--	accumulator's restart value, the dot product's sign correction modulo
--	2**ACCU_WIDTH, and part of the key. BIPOLAR makes the products the XNORs
--	of 1-bit BIPOLAR operands (bit 1 for +1), the result their popcount.
-------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use work.schedule_core.all;

entity compress_dotp is
	generic(
		FAMILY      : natural;          -- FAMILY_7SERIES, FAMILY_VERSAL, FAMILY_ULTRASCALE
		PE          : positive;
		SIMD        : positive;
		WW          : positive;         -- weight width
		AW          : positive;         -- activation width
		SW          : boolean;          -- signed weights
		SA          : boolean;          -- signed activations
		ACCU_WIDTH  : positive;
		COMB_DEPTH  : natural := 0;     -- compression stages between register layers
		ACC_KIND    : natural := 0;     -- 0 fused, 1 split accumulator
		BOOTH       : boolean := false; -- radix-4 Booth instead of absorbed bit products
		BIPOLAR     : boolean := false; -- XNOR popcount of BIPOLAR operands (WW = AW = 1)
		ENABLE      : boolean := true;  -- registers gated by en
		PRELOAD     : natural := 0;
		CACHE       : string;
		FORCE_BEHAVIORAL : boolean := false
	);
	port(
		clk  : in  std_logic;
		rst  : in  std_logic;
		en   : in  std_logic;
		last : in  std_logic;
		zero : in  std_logic;
		w    : in  std_logic_vector(PE*SIMD*WW-1 downto 0);
		a    : in  std_logic_vector(SIMD*AW-1 downto 0);
		vld  : out std_logic;
		p    : out std_logic_vector(PE*ACCU_WIDTH-1 downto 0)
	);
end entity;

architecture rtl of compress_dotp is

	function b2i(b : boolean) return natural is
	begin
		if b then
			return 1;
		end if;
		return 0;
	end function;

	-- the product kind: 0 radix 2, 1 Booth, 2 XNOR
	function products return natural is
	begin
		if BIPOLAR then
			return 2;
		end if;
		return b2i(BOOTH);
	end function;

	constant KEY : integer_vector := (
		SIMD, WW, AW, b2i(SW), b2i(SA), ACCU_WIDTH, COMB_DEPTH, ACC_KIND, products, b2i(ENABLE), PRELOAD
	);
	constant SCHED : dotp_schedule_t := schedule_dotp(CACHE, FAMILY, KEY);

	-- Chunks of the word stream for the netlist builder, as in add_multi_comp.
	constant CHUNK_MAX : positive := 31250;
	constant LEN : positive := SCHED.meta.len;
	constant NCH : positive := (LEN + CHUNK_MAX - 1) / CHUNK_MAX;
	constant CAP : positive := (LEN + NCH - 1) / NCH;

	function chunk(k : natural) return std_logic_vector is
		variable v : integer_vector(0 to CAP - 1) := (others => 0);
	begin
		if k >= NCH then
			return (31 downto 0 => '0');
		end if;
		for i in 0 to CAP - 1 loop
			exit when k*CAP + i >= LEN;
			v(i) := SCHED.words(k*CAP + i);
		end loop;
		return pack_to_slv(v);
	end function;

	component compress_dotp_core is
		generic(
			PE               : natural;
			SIMD             : natural;
			WW               : natural;
			AW               : natural;
			SW               : std_logic;
			SA               : std_logic;
			ACCU_WIDTH       : natural;
			BOOTH            : std_logic;
			BIPOLAR          : std_logic;
			TARGET           : natural;
			SCHEDULE_LEN     : natural;
			SCHEDULE_CAP     : natural;
			SCHEDULE_NCH     : natural;
			SCHEDULE0        : std_logic_vector;
			SCHEDULE1        : std_logic_vector;
			SCHEDULE2        : std_logic_vector;
			SCHEDULE3        : std_logic_vector;
			SCHEDULE4        : std_logic_vector;
			SCHEDULE5        : std_logic_vector;
			SIG_POOL_SIZE    : natural;
			INPUT_WIDTH      : natural;
			COMP_WIDTH       : natural;
			ENABLE           : std_logic;
			RST_SIG          : natural;
			EN_NEG_SIG       : natural;
			PIPE             : natural;
			FORCE_BEHAVIORAL : std_logic
		);
		port(
			clk  : in  std_logic;
			rst  : in  std_logic;
			en   : in  std_logic;
			last : in  std_logic;
			zero : in  std_logic;
			w_flat : in  std_logic_vector(PE*SIMD*WW-1 downto 0);
			a_flat : in  std_logic_vector(SIMD*AW-1 downto 0);
			vld    : out std_logic;
			p_flat : out std_logic_vector(PE*ACCU_WIDTH-1 downto 0)
		);
	end component;

	function sl(b : boolean) return std_logic is
	begin
		if b then
			return '1';
		end if;
		return '0';
	end function;

begin

	assert NCH <= 6
		report "compress_dotp: schedule of " & integer'image(LEN) & " words exceeds 6 chunks of " &
		       integer'image(CHUNK_MAX)
		severity failure;

	core : compress_dotp_core
		generic map(
			PE               => PE,
			SIMD             => SIMD,
			WW               => WW,
			AW               => AW,
			SW               => sl(SW),
			SA               => sl(SA),
			ACCU_WIDTH       => ACCU_WIDTH,
			BOOTH            => sl(BOOTH),
			BIPOLAR          => sl(BIPOLAR),
			TARGET           => family_target(FAMILY),
			SCHEDULE_LEN     => LEN,
			SCHEDULE_CAP     => CAP,
			SCHEDULE_NCH     => NCH,
			SCHEDULE0        => chunk(0),
			SCHEDULE1        => chunk(1),
			SCHEDULE2        => chunk(2),
			SCHEDULE3        => chunk(3),
			SCHEDULE4        => chunk(4),
			SCHEDULE5        => chunk(5),
			SIG_POOL_SIZE    => SCHED.meta.pool,
			INPUT_WIDTH      => SCHED.meta.input_width,
			COMP_WIDTH       => SCHED.meta.comp_width,
			ENABLE           => sl(ENABLE),
			RST_SIG          => SCHED.meta.rst_sig,
			EN_NEG_SIG       => SCHED.meta.en_neg_sig,
			PIPE             => SCHED.meta.pipe,
			FORCE_BEHAVIORAL => sl(FORCE_BEHAVIORAL)
		)
		port map(
			clk  => clk,
			rst  => rst,
			en   => en,
			last => last,
			zero => zero,
			w_flat => w,
			a_flat => a,
			vld    => vld,
			p_flat => p
		);

end architecture;
