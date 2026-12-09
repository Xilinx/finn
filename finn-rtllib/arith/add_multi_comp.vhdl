---------------------------------------------------------------------------
-- Copyright (C) Advanced Micro Devices, Inc.
-- SPDX-License-Identifier: BSD-3-Clause
--
-- @brief	VHDL wrapper: compressor-based multi-input adder.
-- @author	Thomas B. Preußer <thomas.preusser@amd.com>
--
-- @description
--  Reads the compressor schedule from the cache index CACHE, or computes it
--  at elaboration time via VHDL constant functions (schedule_core), packs
--  it into std_logic_vectors, and instantiates the SV compressor core.  The
--  schedule is obtained once and only split over the SCHEDULE0..5 generics
--  when longer than one chunk.
--
--  When DEPTH > 0, pipeline registers are inserted at compression stage
--  boundaries via TAG_STAGE_BOUNDARY (Bresenham selection in compress_core).
--  Excess depth beyond available stages is realized as en-gated output
--  delay registers.
---------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;

use work.schedule_core.all;

entity add_multi_comp is
	generic(
		FAMILY     : natural;           -- FAMILY_7SERIES, FAMILY_VERSAL, FAMILY_ULTRASCALE
		N          : positive;          -- number of addends
		ARG_WIDTH  : positive;          -- per-addend width
		IS_SIGNED  : boolean;           -- two's-complement addends
		DEPTH      : natural := 0;      -- pipeline depth (0=combinational)
		RESET_ZERO : boolean := true;   -- reset pipeline registers to zero
		CACHE      : string  := ""      -- schedule cache index, "" = compute
	);
	port(
		clk    : in  std_logic;
		rst    : in  std_logic;
		en     : in  std_logic;
		inp    : in  std_logic_vector(N*ARG_WIDTH-1 downto 0);
		vld    : out std_logic;
		outp   : out std_logic_vector(clog2(N)+ARG_WIDTH-1 downto 0)
	);
end entity;

architecture rtl of add_multi_comp is

	------------------------------------------------------------------------
	-- Schedule elaboration
	------------------------------------------------------------------------
	constant NP : positive := clog2(N) + ARG_WIDTH;

	constant SCHED : schedule_result_t := schedule_add(CACHE, FAMILY, N, ARG_WIDTH, IS_SIGNED);

	------------------------------------------------------------------------
	-- Schedule chunks: Vivado rejects objects wider than 1e6 bits, so the
	-- packed schedule is split into NCH chunks of CAP words, the last one
	-- zero-padded.  Unused chunks are single zero words.
	------------------------------------------------------------------------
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

	------------------------------------------------------------------------
	-- Pipeline depth split: PIPE stages absorbed by compressor boundaries,
	-- EXT stages realized as en-gated output delay registers.
	------------------------------------------------------------------------
	constant NUM_STAGES : natural := SCHED.meta.stages;
	constant PIPE       : natural := DEPTH when DEPTH < NUM_STAGES else NUM_STAGES;
	constant EXT        : natural := DEPTH - PIPE;

	------------------------------------------------------------------------
	-- Column-major input flattening + Baugh-Wooley sign inversion
	------------------------------------------------------------------------
	signal comp_in : std_logic_vector(N*ARG_WIDTH-1 downto 0);

	------------------------------------------------------------------------
	-- SV compressor — declared as a VHDL component for cross-language
	-- instantiation.  Only the subset of generics used by add_multi is
	-- listed; others take their SV defaults.
	------------------------------------------------------------------------
	component compressor is
		generic(
			TARGET           : natural;
			INPUT_WIDTH      : natural;
			IN2_WIDTH        : natural;
			OUTPUT_WIDTH     : natural;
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
			COMP_INPUT_WIDTH : natural;
			ACCUMULATE       : std_logic;
			ENABLE           : std_logic;
			RST_SIG          : natural;
			EN_NEG_SIG       : natural;
			PIPE_DEPTH       : natural
		);
		port(
			clk    : in  std_logic;
			\in\   : in  std_logic_vector(INPUT_WIDTH-1 downto 0);
			in_2   : in  std_logic_vector(IN2_WIDTH-1 downto 0);
			rst    : in  std_logic;
			en_neg : in  std_logic;
			en     : in  std_logic;
			\out\  : out std_logic_vector(OUTPUT_WIDTH-1 downto 0)
		);
	end component;

	signal sum_core : std_logic_vector(NP-1 downto 0);

begin

	-- A miss is computed at elaboration, which is slow in synthesis.  Reported
	-- here rather than by schedule_add(): xelab drops the reports of functions
	-- evaluated at elaboration.
	assert CACHE'length = 0 or schedule_cached(CACHE, FAMILY, N, ARG_WIDTH, IS_SIGNED)
		report "add_multi_comp: no schedule of (" & family_name(FAMILY) & ", " & integer'image(N) & ", " &
		       integer'image(ARG_WIDTH) & ", " & boolean'image(IS_SIGNED) & ") in " & CACHE & ", computed it"
		severity warning;

	assert NCH <= 6
		report "add_multi_comp: schedule of " & integer'image(LEN) & " words exceeds 6 chunks of " &
		       integer'image(CHUNK_MAX)
		severity failure;

	------------------------------------------------------------------------
	-- Column-major reorder: inp is row-major [arg(N-1)..arg(0)],
	-- comp_in is column-major [col(W-1) .. col(0)], each column holding
	-- N bits.  Baugh-Wooley: invert MSB column when signed.
	------------------------------------------------------------------------
	gen_flatten : process(inp) is
		variable dst : natural;
	begin
		dst := 0;
		for col in 0 to ARG_WIDTH - 1 loop
			for i in 0 to N - 1 loop
				if IS_SIGNED and col = ARG_WIDTH - 1 then
					comp_in(dst) <= not inp(i*ARG_WIDTH + col);
				else
					comp_in(dst) <= inp(i*ARG_WIDTH + col);
				end if;
				dst := dst + 1;
			end loop;
		end loop;
	end process;

	------------------------------------------------------------------------
	-- Compressor instantiation.
	-- ENABLE='1' when DEPTH>0 so that Bresenham-selected registers are
	-- en-gated.  PIPE_DEPTH tells the compressor how many of the
	-- TAG_STAGE_BOUNDARY records to realize as registers.
	------------------------------------------------------------------------
	core : compressor
		generic map(
			TARGET           => family_target(FAMILY),
			INPUT_WIDTH      => N * ARG_WIDTH,
			IN2_WIDTH        => 1,
			OUTPUT_WIDTH     => NP,
			SCHEDULE_LEN     => LEN,
			SCHEDULE_CAP     => CAP,
			SCHEDULE_NCH     => NCH,
			SCHEDULE0        => chunk(0),
			SCHEDULE1        => chunk(1),
			SCHEDULE2        => chunk(2),
			SCHEDULE3        => chunk(3),
			SCHEDULE4        => chunk(4),
			SCHEDULE5        => chunk(5),
			SIG_POOL_SIZE    => SCHED.meta.sig_pool_size,
			COMP_INPUT_WIDTH => 0,
			ACCUMULATE       => '0',
			ENABLE           => '1' when DEPTH > 0 else '0',
			RST_SIG          => 0,
			EN_NEG_SIG       => 0,
			PIPE_DEPTH       => PIPE
		)
		port map(
			clk    => clk,
			\in\   => comp_in,
			in_2   => "0",
			rst    => '0',
			en_neg => '0',
			en     => en,
			\out\  => sum_core
		);

	------------------------------------------------------------------------
	-- Output delay registers (when DEPTH exceeds available stage boundaries)
	------------------------------------------------------------------------
	genDirect : if EXT = 0 generate
		outp <= sum_core;
	end generate;

	genDelay : if EXT > 0 generate
		constant RST_VAL : std_logic_vector(NP-1 downto 0) :=
			(others => '0') when RESET_ZERO else (others => 'X');
		type pipe_t is array(0 to EXT-1) of std_logic_vector(NP-1 downto 0);
		signal SumZ : pipe_t := (others => RST_VAL);
	begin
		process(clk) is
		begin
			if rising_edge(clk) then
				if rst = '1' then
					SumZ <= (others => RST_VAL);
				elsif en = '1' then
					for i in 0 to EXT-2 loop
						SumZ(i) <= SumZ(i+1);
					end loop;
					SumZ(EXT-1) <= sum_core;
				end if;
			end if;
		end process;
		outp <= SumZ(0);
	end generate;

	------------------------------------------------------------------------
	-- Valid tracking: en-gated shift register of length DEPTH
	------------------------------------------------------------------------
	genVldComb : if DEPTH = 0 generate
		vld <= en;
	end generate;

	genVldPipe : if DEPTH > 0 generate
		signal L : std_logic_vector(1 to DEPTH) := (others => '0');
	begin
		process(clk) is
		begin
			if rising_edge(clk) then
				if rst = '1' then
					L <= (others => '0');
				elsif en = '1' then
					L(1) <= '1';
					for i in 2 to DEPTH loop
						L(i) <= L(i-1);
					end loop;
				end if;
			end if;
		end process;
		vld <= en and L(DEPTH);
	end generate;

end architecture;
