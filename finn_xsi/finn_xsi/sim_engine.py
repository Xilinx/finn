#############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @brief	SimEngine abstraction for running FINN task in simulated hardware.
# @author	Thomas B. Preußer <thomas.preusser@amd.com>
# @author	Yaman Umuroglu <yaman.umuroglu@amd.com>
#############################################################################

from __future__ import annotations

import numpy as np
import xsi
from collections.abc import Callable, Iterator
from finn_xsi.messages import (  # noqa: F401 (re-exported)
    SimulationError,
    is_error_message,
    split_messages,
)
from typing import cast

# Port values (hex strings) a task schedules for after the clock cycle
Updates = dict[xsi.Port, str]
# A task is called once per cycle until it returns None; tasks that are all false
# (bool) do not keep the simulation running on their own. The tasks SimEngine returns
# offer their callers what the class docstring says; the rest serves the engine.
Task = Callable[["SimEngine"], Updates | None]


class SimEngine:
    # ------------------------------------------------------------------------
    # Life Cycle
    def __init__(
        self,
        kernel: str,
        design: str,
        wdb: str | None = None,
        xsim_dir: str | None = None,
        transcript: str | None = None,
    ) -> None:
        # xsim_dir: absolute path of the snapshot's xsim.dir (XSI >= 2023.1). Lets
        # the kernel resolve lazily opened snapshot files (e.g. xsim.svtype, read on
        # the first $readmemh) independently of the process CWD.
        # transcript: file collecting all simulator messages ($display, $warning,
        # $error, ...) as fetched by drain_messages(); truncated here.
        top = xsi.Design(xsi.Kernel(kernel), design, wdb, xsim_dir)
        self.transcript = transcript
        self.raise_on_error = True
        if transcript is not None:
            open(transcript, "w").close()
        clk = top.getPort("ap_clk")
        clk2x = top.getPort("ap_clk2x")
        for p in top.ports():
            if p.isInput():
                p.clear().write_back()

        def half_cycle_2x(run_first: int) -> None:
            # Complete one slow half-cycle while the fast clock goes high->low.
            # run_first reserves the stimulus tick after the active edge (2499)
            # for the leading half; the trailing half uses the full 2500.
            top.run(run_first)
            clk2x.set(0).write_back()
            top.run(2500)

        def cycle(updates: Updates) -> None:
            # Start the cycle on the active (rising) edge.
            clk.set(1).write_back()
            if clk2x is not None:
                clk2x.set(1).write_back()
            # Apply stimulus one tick after the active edge so inputs are stable
            # across the whole slow cycle (both fast beats). Required for the
            # double-pumped DSP58 datapath, which samples on the clk2x rising
            # edges; mutating stimulus on a clk2x edge corrupts the 2nd beat.
            top.run(1)
            for port, update in updates.items():
                port.set_hexstr(update).write_back()
            if clk2x is None:
                top.run(4999)
                clk.set(0).write_back()
                top.run(5000)
            else:
                half_cycle_2x(2499)  # finish the clk-high half
                clk.set(0).write_back()
                clk2x.set(1).write_back()
                half_cycle_2x(2500)  # finish the clk-low half

        self.top = top
        self.cycle = cycle
        self.ticks = 0
        self.tasks: list[Task] = []
        self.watchdogs: list[Watchdog] = []

    # ------------------------------------------------------------------------
    # Utility
    def get_bus_port(self, bus: str, suffix: str) -> xsi.Port:
        port = self.top.getPort(bus + "_" + suffix.lower())
        return port if port is not None else self.top.getPort(bus + "_" + suffix.upper())

    # ------------------------------------------------------------------------
    # Simulation Setup

    # Task Scheduling
    def enlist(self, task: Task) -> None:
        self.tasks.append(task)

    # Watchdog Generation
    def create_watchdog(self, name: str, timeout: int) -> Watchdog:
        ret = Watchdog(name, timeout)
        self.watchdogs.append(ret)
        return ret

    def remove_watchdog(self, watchdog: Watchdog) -> None:
        self.watchdogs.remove(watchdog)

    # ------------------------------------------------------------------------
    # Execution
    def run(self, cycles: int | None = None) -> list[Watchdog]:
        "Run all tasks to completion or until a watchdog triggers."
        timeout = None if cycles is None else self.create_watchdog("Run Timeout", cycles)

        woken: list[Watchdog] = []
        while len(self.tasks) > 0 and len(woken := [w for w in self.watchdogs if not w]) == 0:
            # Process Tasks and Collect Updates to Write Back
            tasks = []
            updates: Updates = {}

            # Execute Cycle
            self.ticks += 1
            if self.ticks % 10000 == 0:
                status = "  ".join(f"{w.name}: {w._ticks}/{w._timeout}" for w in self.watchdogs)
                print(f"Cycle {self.ticks}  {status}" if status else f"Cycle {self.ticks}")
                self.drain_messages()
            strong = False
            for task in self.tasks:
                # Tasks read signals and derive updates to schedule for after the clock cycle
                ret = task(self)
                if ret is not None:
                    updates.update(ret)
                    tasks.append(task)
                    strong |= bool(task)
            self.cycle(updates)

            # Step Watchdogs
            for watchdog in self.watchdogs:
                watchdog()

            # Update to Unfinished Tasks
            self.tasks = tasks if strong else []

        # Return List of Woken Watchdogs
        if timeout is not None:
            self.remove_watchdog(timeout)
        # Surface design-reported errors before the caller interprets the outcome,
        # e.g. as a watchdog timeout.
        self.drain_messages()
        return woken

    def drain_messages(self) -> None:
        """Fetch the simulator messages emitted since the last call.

        Appends them to the transcript (if any) and raises SimulationError if
        one of them reports an $error/$fatal and raise_on_error is set. The
        simulator itself neither stops nor changes its status on these.
        """
        msgs = split_messages(self.top.get_error_info())
        if len(msgs) == 0:
            return
        if self.transcript is not None:
            with open(self.transcript, "a") as f:
                f.write("".join(msgs))
        errors = [m for m in msgs if is_error_message(m)]
        if self.raise_on_error and len(errors) > 0:
            shown = 5
            report = "\n".join(m.rstrip("\n") for m in errors[:shown])
            if len(errors) > shown:
                report += f"\n... and {len(errors) - shown} more"
            if self.transcript is not None:
                report += f"\nSee {self.transcript} for the full simulator output."
            raise SimulationError(f"Simulated design reported {len(errors)} error(s):\n{report}")

    # ------------------------------------------------------------------------
    # Standard Tasks
    def do_reset(self) -> None:
        "Schedule a reset sequence."
        self.enlist(_Reset(self.top))

    def stream_input(
        self,
        istream: str,
        values: Iterator[str],
        throttle: tuple[float, int] = (float("inf"), 0),
    ) -> None:
        "Stream all values from the passed iterator into the specified stream."
        self.enlist(_InputStreamer(self, istream, values, throttle))

    def collect_output(
        self,
        ostream: str,
        size: int,
        watchdog: Watchdog | None = None,
        frame_size: int | None = None,
    ) -> OutputCollector:
        """Collect output transactions and optionally record frame completions.

        ``frame_size`` is the number of transactions in one output frame. When
        provided, the returned collector exposes ``completion_ticks`` containing
        the simulation tick at which each complete frame was accepted.
        """

        if frame_size is not None:
            assert frame_size > 0, "Output frame size must be greater than zero"
            assert size % frame_size == 0, "Output transaction count must contain whole frames"

        ret = OutputCollector(self, ostream, size, watchdog, frame_size)
        self.enlist(ret)
        return ret

    def trace_stream(self, stream: str) -> StreamTracer:
        "Monitor an AXI-Stream and trace its transaction activity"
        ret = StreamTracer(self, stream)
        self.enlist(ret)
        return ret

    def write_axilite(self, m_axilite: str, writes: Iterator[tuple[int, str]]) -> None:
        "Execute writes specified as a list of (addr, val)-tuples to AXI-lite interface"
        self.enlist(_AxiLiteWriter(self, m_axilite, writes))

    def read_axilite(self, m_axilite: str, reads: Iterator[int]) -> AxiLiteReader:
        ret = AxiLiteReader(self, m_axilite, reads)
        self.enlist(ret)
        return ret

    def aximm_ro_image(self, mm_axi: str, base: int, img: np.ndarray) -> None:
        "Serve AXI-MM read bursts on mm_axi from the byte image img at address base."
        self.enlist(_AximmRoImage(self, mm_axi, base, img))

    def aximm_queue(self, mm_axi: str) -> None:
        "Pick up all write requests to carry them over to complete"
        " a later read request with the same address and size."
        self.enlist(_AximmQueue(self, mm_axi))


# ----------------------------------------------------------------------------
# Watchdogs and Standard Tasks of SimEngine


class Watchdog:
    """A cycle counter that turns false once it reaches its timeout.

    For callers: ``bool()`` is whether it is still alive, ``reset()`` restarts it,
    ``name`` (also its ``repr``) names it in the timeout report of ``SimEngine.run``."""

    def __init__(self, name: str, timeout: int) -> None:
        self.name = name
        self._ticks = 0
        self._timeout = timeout

    def __bool__(self) -> bool:
        return self._ticks < self._timeout

    def __repr__(self) -> str:
        return self.name

    def __call__(self) -> None:
        self._ticks += 1

    def reset(self) -> None:
        self._ticks = 0


class _Reset:
    "Task: hold ap_rst_n low for 16 cycles."

    def __init__(self, top: xsi.Design) -> None:
        self.cnt = 0
        self.rst_n = top.getPort("ap_rst_n")

    def __call__(self, sim: SimEngine) -> Updates | None:
        cnt = self.cnt
        self.cnt = cnt + 1

        if cnt == 0:
            return {self.rst_n: "0"}
        if cnt < 16:
            return {}
        if cnt == 16:
            return {self.rst_n: "1"}
        return None


class _InputStreamer:
    "Task: feed hex values into an AXI-Stream input, optionally throttled."

    def __init__(
        self, top: SimEngine, istream: str, values: Iterator[str], throttle: tuple[float, int]
    ) -> None:
        self.vld = top.get_bus_port(istream, "tvalid")
        self.rdy = top.get_bus_port(istream, "tready")
        self.dat = top.get_bus_port(istream, "tdata")
        self.values = values

        self.throttle = throttle
        self.await_tick = 0
        self.count_txns = throttle[0]

    def __call__(self, sim: SimEngine) -> Updates | None:
        vld = self.vld.as_bool()
        if vld and not self.rdy.read().as_bool():
            return {}

        # Track Transaction Count
        if vld:
            self.count_txns += 1

        # Proceed according to Throttling Rate
        if self.count_txns < self.throttle[0] or not sim.ticks < self.await_tick:
            # Try Feed
            val = next(self.values, None)
            if val is None:
                # Unset vld, then exit
                return {self.vld: "0", self.dat: "0"} if vld else None

            # Feed next Value
            ret = {self.dat: val}
            if not vld:
                ret[self.vld] = "1"
            if self.count_txns == self.throttle[0]:
                self.count_txns = 0
                self.await_tick = sim.ticks + self.throttle[1]
            return ret

        # Stall Feed
        return {self.vld: "0", self.dat: "0"} if vld else {}


class OutputCollector:
    """Task: accept a number of transactions from an AXI-Stream output.

    For callers: iterating yields the accepted words as hex strings, and
    ``completion_ticks`` the cycle at which each complete frame was accepted (with a
    frame size)."""

    def __init__(
        self,
        top: SimEngine,
        ostream: str,
        size: int,
        watchdog: Watchdog | None,
        frame_size: int | None,
    ) -> None:
        self._size = size
        self._vld = top.get_bus_port(ostream, "tvalid")
        self._rdy = top.get_bus_port(ostream, "tready")
        self._dat = top.get_bus_port(ostream, "tdata")
        self._buf: list[str] = []
        self._watchdog = watchdog
        self._frame_size = frame_size
        self.completion_ticks: list[int] = []

    def __iter__(self) -> Iterator[str]:
        return iter(self._buf)

    def __call__(self, sim: SimEngine) -> Updates | None:
        if self._rdy.as_bool():
            if self._vld.read().as_bool():
                # Have a n Output Transaction
                if self._watchdog is not None:
                    self._watchdog.reset()
                val = self._dat.read().as_hexstr()
                self._buf.append(val)
                if self._frame_size is not None and len(self._buf) % self._frame_size == 0:
                    self.completion_ticks.append(sim.ticks)
                if len(self._buf) == self._size:
                    return {self._rdy: "0"}
            return {}

        if len(self._buf) < self._size:
            return {self._rdy: "1"}
        return None


class StreamTracer:
    """Task: record the transactions on an AXI-Stream.

    For callers: ``str()`` is the trace, one character per cycle: ``1`` for a
    transaction (tvalid and tready), ``0`` otherwise."""

    def __init__(self, sim: SimEngine, stream: str) -> None:
        self._vld = sim.get_bus_port(stream, "tvalid")
        self._rdy = sim.get_bus_port(stream, "tready")
        self._trace = ""

    def __call__(self, sim: SimEngine) -> Updates | None:
        self._trace += "1" if self._vld.read().as_bool() and self._rdy.read().as_bool() else "0"
        return {}

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        return self._trace


class _AxiLiteWriter:
    "Task: issue (addr, val) writes on an AXI-Lite interface."

    INIT = 0
    FEED = 1
    COOL = 2

    def __init__(self, top: SimEngine, m_axilite: str, writes: Iterator[tuple[int, str]]) -> None:
        self.awready = top.get_bus_port(m_axilite, "awready")
        self.awvalid = top.get_bus_port(m_axilite, "awvalid")
        self.awaddr = top.get_bus_port(m_axilite, "awaddr")
        self.wready = top.get_bus_port(m_axilite, "wready")
        self.wvalid = top.get_bus_port(m_axilite, "wvalid")
        self.wdata = top.get_bus_port(m_axilite, "wdata")
        wstrb = top.get_bus_port(m_axilite, "wstrb")
        wstrb.set_binstr("1" * wstrb.width()).write_back()
        self.bready = top.get_bus_port(m_axilite, "bready")
        self.bvalid = top.get_bus_port(m_axilite, "bvalid")
        self.bresp = top.get_bus_port(m_axilite, "bresp")
        self.writes = writes
        self.state = self.INIT
        self.pending = 0

    def __call__(self, sim: SimEngine) -> Updates | None:
        # Termination
        if self.state == self.COOL and not self.bready.as_bool():
            return None

        ret: Updates = {}

        # Always Monitor Completions
        if self.state == self.INIT:
            ret[self.bready] = "1"
            self.state = self.FEED

        if self.bvalid.read().as_bool():
            if self.pending < 1:
                print("Received spurious completion on", self.bresp.name())
            else:
                self.pending -= 1
                if self.pending == 0 and self.state == self.COOL:
                    ret[self.bready] = "0"

            if self.bresp.read().as_unsigned() != 0:
                print("Received error indication on", self.bresp.name())

        # Transaction Feed
        if self.state == self.FEED:
            step = True

            # Check for busy address feed
            avld = self.awvalid.as_bool()
            aclr = False
            if avld:
                if self.awready.read().as_bool():
                    aclr = True
                else:
                    step = False

            # Check for busy data feed
            wvld = self.wvalid.as_bool()
            wclr = False
            if wvld:
                if self.wready.read().as_bool():
                    wclr = True
                else:
                    step = False

            # Proceed with next Write
            if step:
                addr, val = next(self.writes, (None, None))
                if addr is not None:
                    ret[self.awaddr] = f"{addr:x}"
                    # not None with addr: a write is an (addr, val) pair
                    ret[self.wdata] = cast(str, val)
                    if not avld:
                        ret[self.awvalid] = "1"
                    if not wvld:
                        ret[self.wvalid] = "1"
                    self.pending += 1
                    return ret
                if not self.pending:
                    ret[self.bready] = "0"
                self.state = self.COOL

            # Deassert completed feed
            if aclr:
                ret[self.awvalid] = "0"
            if wclr:
                ret[self.wvalid] = "0"

        return ret


class AxiLiteReader:
    """Task: issue reads on an AXI-Lite interface.

    For callers: ``reader[addr]`` is the reply to the read of ``addr`` (a hex string),
    and iterating yields the addresses read."""

    def __init__(self, top: SimEngine, m_axilite: str, reads: Iterator[int]) -> None:
        self._arready = top.get_bus_port(m_axilite, "arready")
        self._arvalid = top.get_bus_port(m_axilite, "arvalid")
        self._araddr = top.get_bus_port(m_axilite, "araddr")
        self._rready = top.get_bus_port(m_axilite, "rready")
        self._rvalid = top.get_bus_port(m_axilite, "rvalid")
        self._rdata = top.get_bus_port(m_axilite, "rdata")
        self._reads = reads
        self._pending: list[int] = []
        self._draining = False
        self._replies: dict[int, str] = {}

    def __call__(self, sim: SimEngine) -> Updates | None:
        ret: Updates = {}

        # Address Stream Feed: assert self._draining when done
        if not self._draining:
            if self._arready.read().as_bool() or not self._arvalid.as_bool():
                addr = next(self._reads, None)
                if addr is None:
                    ret[self._arvalid] = "0"
                    self._draining = True
                else:
                    ret[self._arvalid] = "1"
                    ret[self._araddr] = f"{addr:x}"
                    self._pending.append(addr)

        # Reply Collection
        if not self._rready.as_bool():
            # Termination
            if self._draining:
                return None
            # Activation
            ret[self._rready] = "1"
        elif self._rvalid.read().as_bool():
            assert len(self._pending) > 0, "Spurious reply."
            self._replies[self._pending.pop(0)] = self._rdata.read().as_hexstr()
            if self._draining and len(self._pending) == 0:
                ret[self._rready] = "0"

        return ret

    def __iter__(self) -> Iterator[int]:
        return iter(self._replies)

    def __getitem__(self, addr: int) -> str:
        return self._replies[addr]


class _AximmRoImage:
    "Task: serve AXI-MM read bursts from a byte image starting at address base."

    # read channel ports, set from their names in __init__
    arready: xsi.Port
    arvalid: xsi.Port
    araddr: xsi.Port
    arlen: xsi.Port
    arburst: xsi.Port
    arsize: xsi.Port
    rready: xsi.Port
    rvalid: xsi.Port
    rdata: xsi.Port
    rresp: xsi.Port
    rlast: xsi.Port

    def __init__(self, top: SimEngine, mm_axi: str, base: int, img: np.ndarray) -> None:
        self.mm_axi = mm_axi
        self.rd_count = 0
        # Tie off Write Channels
        for tie_off in ("awready", "wready", "bvalid"):
            port = top.get_bus_port(mm_axi, tie_off)
            if port is not None:
                port.set(0).write_back()

        # Collect Ports of Read Channels
        for name in (
            "arready",
            "arvalid",
            "araddr",
            "arlen",
            "arburst",
            "arsize",
            "rready",
            "rvalid",
            "rdata",
            "rresp",
            "rlast",
        ):
            self.__dict__[name] = top.get_bus_port(mm_axi, name)
        self.arready.set(1).write_back()
        self.rvalid.set(0).write_back()
        self.rresp.set(0).write_back()

        # Hold on to Image
        self.base = base
        self.img = [f"{_:02x}" for _ in np.array(img).astype(np.uint8)]
        # This is a hack to account for the minimum DMA burst read size of 32 bytes.
        for i in range(32):
            self.img.append("00")  # Pad to 32 bytes
        self.queue: list[tuple[int, int, int]] = []

    def __bool__(self) -> bool:
        return False

    def __call__(self, sim: SimEngine) -> Updates | None:
        ret: Updates = {}

        # Push out Read Replies
        if self.rready.read().as_bool() or not self.rvalid.as_bool():
            if len(self.queue) > 0:
                # Work on Head of Queue
                addr, length, size = self.queue.pop(0)
                data = ""
                for i in range(size):
                    data = self.img[addr] + data
                    addr += 1
                ret[self.rdata] = data

                if length > 1:
                    self.queue.insert(0, (addr, length - 1, size))
                    ret[self.rlast] = "0"
                else:
                    ret[self.rlast] = "1"
                ret[self.rvalid] = "1"

            elif self.rvalid.as_bool():
                # Silent Reply Interface
                ret[self.rvalid] = "0"

        # Queue up newly received Read Requests
        if self.arvalid.read().as_bool():
            assert self.arburst.read().as_unsigned() == 1, "Only INCR bursts supported."

            addr = int(self.araddr.read().as_hexstr(), 16)
            # addr = addr - 8*self.rd_count
            # self.rd_count = self.rd_count + 2

            assert self.base <= addr, "Read address out of range."
            addr -= self.base

            length = 1 + self.arlen.read().as_unsigned()
            size = 2 ** self.arsize.read().as_unsigned()
            if addr + (length * size) > len(
                self.img
            ):  # account for minimum dma burst read size of 32 bytes
                print(f"Range extends beyond range {addr=} {length=} {size=}")
                # assert addr + length * size < len(self.img), "Read extends beyond range."

            self.queue.append((addr, length, size))

        return ret


class _AximmQueue:
    "Task: serve AXI-MM reads from the data written to the same address before."

    # write and read channel ports, set from their names in __init__
    awready: xsi.Port
    awvalid: xsi.Port
    awaddr: xsi.Port
    awlen: xsi.Port
    awburst: xsi.Port
    awsize: xsi.Port
    wready: xsi.Port
    wvalid: xsi.Port
    wdata: xsi.Port
    wlast: xsi.Port
    bready: xsi.Port
    bvalid: xsi.Port
    bdata: xsi.Port
    bresp: xsi.Port
    arready: xsi.Port
    arvalid: xsi.Port
    araddr: xsi.Port
    arlen: xsi.Port
    arburst: xsi.Port
    arsize: xsi.Port
    rready: xsi.Port
    rvalid: xsi.Port
    rdata: xsi.Port
    rresp: xsi.Port
    rlast: xsi.Port

    def __init__(self, top: SimEngine, mm_axi: str) -> None:
        # Collect Ports of Read Channels
        for name in (
            "awready",
            "awvalid",
            "awaddr",
            "awlen",
            "awburst",
            "awsize",
            "wready",
            "wvalid",
            "wdata",
            "wlast",
            "bready",
            "bvalid",
            "bdata",
            "bresp",
            "arready",
            "arvalid",
            "araddr",
            "arlen",
            "arburst",
            "arsize",
            "rready",
            "rvalid",
            "rdata",
            "rresp",
            "rlast",
        ):
            self.__dict__[name] = top.get_bus_port(mm_axi, name)
        self.awready.set(1).write_back()
        self.wready.set(1).write_back()
        self.bvalid.set(0).write_back()
        self.bresp.set(0).write_back()
        self.arready.set(1).write_back()
        self.rvalid.set(0).write_back()
        self.rresp.set(0).write_back()

        # Hold on to Contents Map per transfer: addr -> data
        self.map: dict[int, tuple[str, int]] = {}  # addr -> (data, size)

        # Queued transactions
        self.wa_queue: list[tuple[int, int, int]] = []  # Write Addresses (addr, len, size)
        self.wd_queue: list[str] = []  # Write Data      (data)
        self.ra_queue: list[tuple[int, int, int]] = []  # Read Addresses  (addr, len, size)
        # A queue to track the write completions
        self.wr_completion_queue: list[tuple[int, int]] = []

    def __bool__(self) -> bool:
        return False

    def __call__(self, sim: SimEngine) -> Updates | None:
        ret: Updates = {}

        # Process Write Updates
        while len(self.wa_queue) > 0:
            addr, length, size = self.wa_queue.pop(0)
            while length > 0:
                if len(self.wd_queue) > 0:
                    self.map[addr] = (self.wd_queue.pop(0), size)
                    addr += size
                    length -= 1
                    if length == 0:
                        self.wr_completion_queue.append((0, 1))
                else:
                    self.wa_queue.insert(0, (addr, length, size))
                    break
            if len(self.wd_queue) == 0:
                break

        # Push out Read Replies
        if self.rready.read().as_bool() or not self.rvalid.as_bool():
            if len(self.ra_queue) > 0:
                # Work on Head of Queue
                addr, length, size0 = self.ra_queue.pop(0)
                assert addr in self.map, "Missing data entry"
                data, size = self.map[addr]
                assert size == size0, "Write and read size mismatch."
                ret[self.rdata] = data
                if length > 1:
                    self.ra_queue.insert(0, (addr + size, length - 1, size))
                    ret[self.rlast] = "0"
                else:
                    ret[self.rlast] = "1"
                ret[self.rvalid] = "1"
            elif self.rvalid.as_bool():
                # Silent Reply Interface
                ret[self.rvalid] = "0"

        # Process write completion queue items
        if len(self.wr_completion_queue) > 0:
            if self.bready.read().as_bool():
                ret[self.bvalid] = "1"
                _ = self.wr_completion_queue.pop(0)
        else:
            ret[self.bvalid] = "0"

        # Queue new Write Address Requests
        if self.awvalid.read().as_bool():
            assert self.awburst.read().as_unsigned() == 1, "Only INCR bursts supported."

            addr = int(self.awaddr.read().as_hexstr(), 16)
            length = 1 + self.awlen.read().as_unsigned()
            size = 2 ** self.awsize.read().as_unsigned()
            self.wa_queue.append((addr, length, size))

        # Queue received Write Data
        if self.wvalid.read().as_bool():
            self.wd_queue.append(self.wdata.read().as_hexstr_2state())

        # Queue new Read Requests
        if self.arvalid.read().as_bool():
            assert self.arburst.read().as_unsigned() == 1, "Only INCR bursts supported."

            addr = int(self.araddr.read().as_hexstr(), 16)
            length = 1 + self.arlen.read().as_unsigned()
            size = 2 ** self.arsize.read().as_unsigned()
            self.ra_queue.append((addr, length, size))

        return ret
