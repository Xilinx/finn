# Copyright (C) 2024, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import errno
import glob
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
import time
from onnx import NodeProto
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.base import CustomOp
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import gen_finn_dt_tensor, roundup_to_integer_multiple
from typing import Any, Dict, Optional, Sequence, Tuple, Union, cast

from finn import resources
from finn.resources.prepare import GOLDEN_FILES, golden_dir
from finn.util.data_packing import finnpy_to_packed_bytearray
from finn.util.fpga_part import fabric_generation
from finn.util.fpgadataflow import get_hw_custom_op
from finn.util.launcher import (
    TOOL_DIR_ENV,
    StrPath,
    ToolFailed,
    ToolUnavailable,
    amd_path,
    expected_release,
    not_set_up,
    release_of,
    run_tool,
    xilinx_tool,
)
from finn.util.paths import scratch

log = logging.getLogger(__name__)

# mapping from PYNQ board names to FPGA part names
pynq_part_map: dict[str, str] = dict()
pynq_part_map["Ultra96"] = "xczu3eg-sbva484-1-e"
pynq_part_map["Ultra96-V2"] = "xczu3eg-sbva484-1-i"
pynq_part_map["Pynq-Z1"] = "xc7z020clg400-1"  # retired, see retired_pynq_boards
pynq_part_map["Pynq-Z2"] = "xc7z020clg400-1"  # retired, see retired_pynq_boards
pynq_part_map["ZCU102"] = "xczu9eg-ffvb1156-2-e"
pynq_part_map["ZCU104"] = "xczu7ev-ffvc1156-2-e"
pynq_part_map["ZCU111"] = "xczu28dr-ffvg1517-2-e"
pynq_part_map["RFSoC2x2"] = "xczu28dr-ffvg1517-2-e"
pynq_part_map["RFSoC4x2"] = "xczu48dr-ffvg1517-2-e"
pynq_part_map["KV260_SOM"] = "xck26-sfvc784-2LV-c"
pynq_part_map["AUP-ZU3_8GB"] = "xczu3eg-sfvc784-2-e"
pynq_part_map["VCK190"] = "xcvc1902-vsva2197-2MP-e-S"

# Zynq-7000 boards (Pynq-Z1/Z2) retired from official support with the move to
# Vivado 2024.2. The build flow itself is unchanged and Vivado 2024.2 still
# supports the xc7z020 part, so these remain in the maps above and the builder
# only blocks them at config-check time. To re-enable a build for one of these
# boards, remove it from this set (see finn.builder.build_dataflow_checks).
retired_pynq_boards = {"Pynq-Z1", "Pynq-Z2"}


# native AXI HP port width (in bits) for PYNQ boards
pynq_native_port_width: dict[str, int] = dict()
pynq_native_port_width["Pynq-Z1"] = 64
pynq_native_port_width["Pynq-Z2"] = 64
pynq_native_port_width["Ultra96"] = 128
pynq_native_port_width["Ultra96-V2"] = 128
pynq_native_port_width["ZCU102"] = 128
pynq_native_port_width["ZCU104"] = 128
pynq_native_port_width["ZCU111"] = 128
pynq_native_port_width["RFSoC2x2"] = 128
pynq_native_port_width["RFSoC4x2"] = 128
pynq_native_port_width["KV260_SOM"] = 128
pynq_native_port_width["AUP-ZU3_8GB"] = 128
# native AXI port width (in bits) for the PL NoC slave ports on Versal
pynq_native_port_width["VCK190"] = 512

# Vitis device and platform mappings
vitis_part_map: dict[str, str] = dict()
vitis_part_map["U50"] = "xcu50-fsvh2104-2L-e"
vitis_part_map["U200"] = "xcu200-fsgd2104-2-e"
vitis_part_map["U250"] = "xcu250-figd2104-2L-e"
vitis_part_map["U55C"] = "xcu55c-fsvh2892-2L-e"

vitis_default_platform: dict[str, str] = dict()
vitis_default_platform["U50"] = "xilinx_u50_gen3x16_xdma_5_202210_1"
vitis_default_platform["U200"] = "xilinx_u200_gen3x16_xdma_2_202110_1"
# 2024.2 shell (bumped from 2_1_202010_1). The lfc BNN design hits a
# [VPL 18-1000] routing crash (partially-conflicted nets) on this newer U250
# shell, so the Alveo BNN CI tests run on U55C instead.
vitis_default_platform["U250"] = "xilinx_u250_gen3x16_xdma_4_1_202210_1"
vitis_default_platform["U55C"] = "xilinx_u55c_gen3x16_xdma_3_202210_1"

# Slash device mappings
slash_part_map: dict[str, str] = dict()
slash_part_map["V80"] = "xcv80-lsva4737-2MHP-e-s"

# Create a joint part map, encompassing other boards too
part_map: dict[str, str] = {**pynq_part_map, **vitis_part_map, **slash_part_map}
part_map["VEK280"] = "xcve2802-vsvh1760-2MP-e-S"

# Boards that expose HBM. Note that U50 has only HBM (no DDR), while the other
# entries have HBM in addition to DDR. All boards not listed here are assumed to
# be DDR-only (this includes U200/U250 and all Zynq/RFSoC boards).
hbm_boards = {"U50", "U55C", "V80"}


def get_rtlsim_trace_depth() -> int:
    """Return the trace depth for rtlsim. Controllable
    via the RTLSIM_TRACE_DEPTH environment variable. If the env.var. is
    undefined, the default value of 1 is returned. A trace depth of 1
    will only show top-level signals and yield smaller .vcd files.

    The following depth values are of interest for whole-network stitched IP
    rtlsim:
    - level 1 shows top-level input/output streams
    - level 2 shows per-layer input/output streams
    - level 3 shows per full-layer I/O including FIFO count signals
    """

    try:
        return int(os.environ["RTLSIM_TRACE_DEPTH"])
    except KeyError:
        return 1


def get_finn_root() -> str:
    """The FINN checkout: FINN_ROOT, else the checkout FINN is installed from."""
    if "FINN_ROOT" in os.environ:
        return os.environ["FINN_ROOT"]
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "pyproject.toml").is_file() and (checkout / "notebooks").is_dir():
        return str(checkout)
    raise Exception(
        "FINN is installed from a wheel, without its source tree: set FINN_ROOT to a "
        "FINN checkout for what needs one (notebooks, tutorials, some tests)."
    )


# Golden reference design files the Versal PYNQ shell is built against
pynq_golden_files = list(GOLDEN_FILES)


def get_pynq_golden_dir(board: str) -> str:
    """Return the directory holding the golden reference design for a Versal PYNQ
    board."""

    return str(golden_dir(board))


def fifo_rtl_files(abspath: bool = True, gauge: bool = False) -> list[str]:
    """Return the shared FIFO RTL sources, referenced in place so that the flat
    elaboration namespace only ever sees one declaration of module fifo."""
    names = (["fifo_gauge.sv"] if gauge else []) + ["fifo.sv"]
    if not abspath:
        return names
    rtlsrc = resources.join("rtllib", "fifo", "hdl")
    return [os.path.join(rtlsrc, n) for n in names]


def arith_rtl_files(names: Sequence[str], abspath: bool = True) -> list[str]:
    """Return the shared arithmetic RTL sources (finn-rtllib/arith) named in
    names, referenced in place like the FIFO sources."""
    if not abspath:
        return list(names)
    rtlsrc = resources.join("rtllib", "arith")
    return [os.path.join(rtlsrc, n) for n in names]


def get_vivado_root() -> str:
    """Return the Vivado installation, XILINX_VIVADO, which its settings64.sh sets."""
    path = amd_path("XILINX_VIVADO")
    if not path:
        raise not_set_up("vivado", "XILINX_VIVADO is not set")
    return path


def get_vivado_version() -> Optional[Tuple[int, int]]:
    """Return the release of the Vivado installation (XILINX_VIVADO) as (year, half),
    or None: from its path, resolved if need be, else from the other AMD variables,
    which name the same release (expected_release)."""
    path = amd_path("XILINX_VIVADO")
    if not path:
        return None
    return release_of(path) or release_of(os.path.realpath(path)) or expected_release()


def require_vivado_version() -> Tuple[int, int]:
    """Return get_vivado_version(), or raise ToolUnavailable if it is unknown."""
    version = get_vivado_version()
    if version is None:
        path = amd_path("XILINX_VIVADO")
        if not path:
            raise not_set_up("vivado", "XILINX_VIVADO is not set")
        raise ToolUnavailable(
            "vivado",
            f"XILINX_VIVADO={path} does not name the Vivado release; set it to the "
            "installation directory (<root>/<release>/Vivado), as the installation's "
            "settings64.sh does",
        )
    return version


def get_liveness_threshold_cycles() -> int:
    """Return the ``LIVENESS_THRESHOLD`` environment override (in cycles) for the
    rtlsim watchdog. Defaults to 10000 if unset."""

    return int(os.getenv("LIVENESS_THRESHOLD", 10000))


def get_watchdog_timeout_cycles(cycles_estimate: int | None = None) -> int:
    """Return the effective number of no-output cycles rtlsim will wait before
    assuming the simulation is not finishing and throwing an exception. This is
    the derived cycle estimate raised to at least the ``LIVENESS_THRESHOLD``
    override; with no estimate, the override alone is used."""

    override = get_liveness_threshold_cycles()
    if cycles_estimate is None:
        return override
    return max(int(cycles_estimate), override)


def get_rtlsim_timeout_error_message(threshold: int, cycles_estimate: int | None = None) -> str:
    """Return an actionable RTL simulation timeout error message."""

    message = f"RTL simulation timed out after {int(threshold)} cycles"
    if cycles_estimate is not None:
        message += f" (derived estimate: {int(cycles_estimate)})"
    return (
        message
        + ". If your model requires more cycles, set LIVENESS_THRESHOLD "
        + "to a higher value."
    )


def make_dependencies(rules: str) -> list[str]:
    """The prerequisites in ``g++ -MM`` output: make rules ("target.o: dep dep \\")
    with line continuations, a space in a name escaped as "\\ " and "$" as "$$"."""
    words = re.findall(r"(?:\\.|[^\s\\])+", rules.replace("\\\n", " "))
    names = [re.sub(r"\\([ #])", r"\1", w).replace("$$", "$") for w in words]
    return [n for n in names if not n.endswith(":")]


def tcl_string(value: object) -> str:
    """Quote a value as one Tcl word, free of variable and command substitution."""
    return '"%s"' % re.sub(r'([\\$\[\]"])', r"\\\1", str(value))


def tcl_list(*values: object) -> str:
    """Quote values as a Tcl list. Vivado reads each file argument of add_files as a list,
    so a path with a space, quoted as one word, still names two files."""
    return "[list %s]" % " ".join(tcl_string(v) for v in values)


def verilog_sources(project_dir: str) -> list[str]:
    """The source files a Vivado project listed in its all_verilog_srcs.txt, one per line."""
    with open(os.path.join(project_dir, "all_verilog_srcs.txt")) as f:
        return [line for line in f.read().splitlines() if line]


def make_build_dir(prefix: str = "") -> str:
    """Creates a folder with given prefix to be used as a build dir.
    Use this function instead of tempfile.mkdtemp to ensure any generated files
    land in FINN's build directory, which FINN's container mounts from the host. The parent is
    FINN_BUILD_DIR, by default /tmp/finn_build_<uid>."""
    build_dir = str(scratch())
    os.makedirs(build_dir, exist_ok=True)
    new_dir = tempfile.mkdtemp(prefix=prefix, dir=build_dir)
    os.chmod(new_dir, 0o755)
    return new_dir


def robust_rmtree(
    path: str, retries: int = 6, initial_delay: float = 0.1, backoff: float = 2.0
) -> None:
    """Remove a directory tree with retries for transient NFS cleanup races.
    Retries ``ENOTEMPTY``/``EBUSY``, and a ``FileNotFoundError`` for an entry
    that vanished while the tree still exists (``shutil.rmtree`` re-raises it,
    e.g. for a stale NFS directory listing). Other errors propagate immediately.
    """
    if not path or not os.path.exists(path):
        return
    delay = initial_delay
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) and not os.path.exists(path):
                return
            transient = exc.errno in (errno.ENOTEMPTY, errno.EBUSY, errno.ENOENT)
            if not transient or attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= backoff


class CppBuilder:
    """Compile C++ sources with g++, retaining a replay and output transcripts."""

    def __init__(self) -> None:
        self.include_paths: list[str | Sequence[StrPath]] = []
        self.cpp_files: list[StrPath] = []
        self.executable_path: StrPath = ""
        self.code_gen_dir: StrPath = ""
        self.compile_components: list[str] = []
        self.compile_script: str = ""

    def append_includes(self, library_path: Union[str, Sequence[StrPath]]) -> None:
        """Append compiler arguments, as tokens or a legacy shell-quoted fragment."""
        self.include_paths.append(library_path)

    def append_sources(self, cpp_file: StrPath) -> None:
        """Append a source path or glob, with environment variables expanded at build."""
        self.cpp_files.append(cpp_file)

    def set_executable_path(self, path: StrPath) -> None:
        """Sets member variable "executable_path" to given path."""
        self.executable_path = path

    def get_sources(self) -> list[str]:
        """Return the source paths, with environment variables and globs expanded."""
        sources = []
        for cpp_file in self.cpp_files:
            source = os.path.expandvars(os.fspath(cpp_file))
            if glob.has_magic(source):
                matches = sorted(glob.glob(source))
                if not matches:
                    raise FileNotFoundError(f"No C++ sources match {source}")
                sources.extend(matches)
            else:
                sources.append(source)
        return sources

    def get_flags(self) -> list[str]:
        """Return the compiler arguments, with environment variables expanded."""
        flags: list[str] = []
        for lib in self.include_paths:
            tokens = shlex.split(lib) if isinstance(lib, str) else lib
            flags.extend(os.path.expandvars(os.fspath(token)) for token in tokens)
        return flags

    def get_fingerprint(self) -> Optional[str]:
        """Return a hash of the command line and of the contents of the sources and of
        all headers they include, as listed by ``g++ -MM`` (without system headers).
        Returns None if the dependencies cannot be determined."""
        sources = self.get_sources()
        flags = self.get_flags()
        command = ["g++", "-o", os.path.expandvars(os.fspath(self.executable_path))]
        cpp_sources = [s for s in sources if s.endswith((".c", ".cc", ".cpp", ".cxx"))]
        try:
            deps = run_tool(["g++", "-MM", *cpp_sources, *flags], cwd=os.getcwd()).stdout
        except (ToolFailed, ToolUnavailable):
            return None
        dep_files = make_dependencies(deps.decode() if isinstance(deps, bytes) else deps)
        fingerprint = hashlib.sha256(json.dumps(command + sources + flags).encode())
        for dep in sorted(set(dep_files + sources)):
            fingerprint.update(dep.encode())
            with open(os.path.join(os.getcwd(), dep), "rb") as f:
                fingerprint.update(hashlib.sha256(f.read()).digest())
        return fingerprint.hexdigest()

    def build_if_changed(self, code_gen_dir: StrPath) -> bool:
        """Build like ``build``, unless the executable exists and was built from the
        same command line, sources and headers, recorded in ``<executable>.fingerprint``.
        Returns True if the executable was built."""
        executable = os.path.expandvars(os.fspath(self.executable_path))
        stamp = executable + ".fingerprint"
        fingerprint = self.get_fingerprint()
        if fingerprint is not None and os.path.isfile(executable) and os.path.isfile(stamp):
            with open(stamp) as f:
                if f.read() == fingerprint:
                    self.code_gen_dir = code_gen_dir
                    return False
        if os.path.isfile(stamp):
            os.remove(stamp)
        self.build(code_gen_dir)
        if fingerprint is not None:
            with open(stamp, "w") as f:
                f.write(fingerprint)
        return True

    def build(self, code_gen_dir: StrPath) -> None:
        """Compile directly, saving a replay and transcripts in ``code_gen_dir``."""
        self.code_gen_dir = code_gen_dir
        command = ["g++", "-o", os.path.expandvars(os.fspath(self.executable_path))]
        command += self.get_sources() + self.get_flags()
        self.compile_components = command
        self.compile_script = os.path.join(code_gen_dir, "compile.sh")
        # Historically compilation used the caller's CWD, including for relative
        # sources. Retain that behavior and record it in the replay.
        run_tool(command, cwd=os.getcwd(), replay=self.compile_script)


def which(program: str) -> str | None:
    "Python equivalent of the shell cmd 'which'."

    # source:
    # https://stackoverflow.com/questions/377017/test-if-executable-exists-in-python
    def is_exe(fpath: str) -> bool:
        return os.path.isfile(fpath) and os.access(fpath, os.X_OK)

    fpath, fname = os.path.split(program)
    if fpath:
        if is_exe(program):
            return program
    else:
        for path in os.environ["PATH"].split(os.pathsep):
            exe_file = os.path.join(path, program)
            if is_exe(exe_file):
                return exe_file

    return None


_XILINX_TOOL_DIR_ENV = TOOL_DIR_ENV


def resolve_xilinx_tool(tool_name: str) -> str:
    """Resolve the command used to invoke a Xilinx tool. Update the following
    list if new tools use this resolver.

    Default names:
    - vivado
    - vitis_hls
    - vitis-run
    - v++
    - xelab
    - slashkit

    With FINN_TOOL_DIR_OVERRIDE set, the command resolves to
    <override>/<tool_name>, otherwise the bare tool_name is used.
    The single directory override is all a tool-wrapping site (e.g. an LSF
    bsub dispatcher) needs: point it at a shim dir whose filenames match the
    bare tool names. Raises FileNotFoundError when the resolved command is
    not found, so all the default names must have a corresponding shim filename.

    ``finn.util.launcher.run_tool`` resolves these names itself; this function is
    for commands written into scripts.
    """
    try:
        path = xilinx_tool(tool_name)
    except ToolUnavailable as exc:
        raise FileNotFoundError(str(exc)) from exc
    return path if os.environ.get(_XILINX_TOOL_DIR_ENV) else tool_name


mem_primitives_versal = {
    "URAM_72x4096": (72, 4096),
    "URAM_36x8192": (36, 8192),
    "URAM_18x16384": (18, 16384),
    "URAM_9x32768": (9, 32768),
    "BRAM18_36x512": (36, 512),
    "BRAM18_18x1024": (18, 1024),
    "BRAM18_9x2048": (9, 2048),
    "LUTRAM": (1, 64),
}


def get_memutil_alternatives(
    req_mem_spec: tuple[int, int],
    mem_primitives: dict[str, tuple[int, int]] = mem_primitives_versal,
    sort_min_waste: bool = True,
) -> list[tuple[str, tuple[int, float, int]]]:
    """Computes how many instances of a memory primitive are necessary to
    implement a desired memory size, where req_mem_spec is the desired
    size and the primitive_spec is the primitve size. The sizes are expressed
    as tuples of (mem_width, mem_depth). Returns a list of tuples of the form
    (primitive_name, (primitive_count, efficiency, waste)) where efficiency in
    range [0,1] indicates how much of the total capacity is utilized, and waste
    indicates how many bits of storage are wasted. If sort_min_waste is True,
    the list is sorted by increasing waste.
    """
    ret = [
        (primitive_name, memutil(req_mem_spec, primitive_spec))
        for (primitive_name, primitive_spec) in mem_primitives.items()
    ]
    if sort_min_waste:
        ret = sorted(ret, key=lambda x: x[1][2])
    return ret


def memutil(
    req_mem_spec: tuple[int, int], primitive_spec: tuple[int, int]
) -> tuple[int, float, int]:
    """Computes how many instances of a memory primitive are necessary to
    implemented a desired memory size, where req_mem_spec is the desired
    size and the primitive_spec is the primitve size. The sizes are expressed
    as tuples of (mem_width, mem_depth). Returns (primitive_count, efficiency, waste)
    where efficiency in range [0,1] indicates how much of the total capacity is
    utilized, and waste indicates how many bits of storage are wasted."""

    req_width, req_depth = req_mem_spec
    prim_width, prim_depth = primitive_spec

    match_width = roundup_to_integer_multiple(req_width, prim_width)
    match_depth = roundup_to_integer_multiple(req_depth, prim_depth)
    count_width = match_width // prim_width
    count_depth = match_depth // prim_depth
    count = count_depth * count_width
    eff = (req_width * req_depth) / (count * prim_width * prim_depth)
    waste = (count * prim_width * prim_depth) - (req_width * req_depth)
    return (count, eff, waste)


def is_versal(fpgapart: str) -> bool:
    """Whether the part has a Versal fabric (any family, Gen 1 or Gen 2), by
    its Vivado architecture (``finn.util.fpga_part``)."""
    return fabric_generation(fpgapart) == "versal"


def least_divisor_at_most(n: int, max_quotient: int) -> int:
    """Smallest divisor d of n such that n/d <= max_quotient.

    Equivalently, the smallest d that divides n and is >= ceil(n/max_quotient).
    Always terminates: n divides itself, giving quotient 1."""
    target = (n + max_quotient - 1) // max_quotient
    for d in range(target, n + 1):
        if n % d == 0:
            return d
    return n  # n always divides itself


#: DSP slice of each fabric generation
DSP_BLOCKS = {"7series": "DSP48E1", "ultrascale": "DSP48E2", "versal": "DSP58"}


def get_dsp_block(fpgapart: str) -> str:
    """The DSP slice of the part's fabric generation."""
    return DSP_BLOCKS[fabric_generation(fpgapart)]


#: VERSION parameter of the DSP-based RTL cores (dotp.sv, requant.sv) per DSP block
DSP_VERSIONS = {"DSP48E1": 1, "DSP48E2": 2, "DSP58": 3}


def resolve_dsp_block(inst: CustomOp, fpgapart: str | None = None, record: bool = True) -> str:
    """The DSP block (generation) an RTL node with a ``dsp_block`` attribute targets.

    SpecializeLayers sets the attribute from the part it specializes for. Without
    a part (Python execution), the attribute is the answer. Given a part (code
    generation, estimation), it must agree with the attribute, so that a node
    specialized for one DSP generation is not built for another; an unset
    attribute is filled in from the part unless ``record`` is False (analyses
    must not change the model).
    """
    block = inst.get_nodeattr("dsp_block")
    if fpgapart is not None:
        part_block = get_dsp_block(fpgapart)
        if block and block != part_block:
            raise ValueError(
                f"{inst.onnx_node.name} was specialized for {block}, "
                f"but is built for {fpgapart} ({part_block})"
            )
        if not block and record:
            inst.set_nodeattr("dsp_block", part_block)
        block = part_block
    if not block:
        raise ValueError(
            f"{inst.onnx_node.name}: unknown DSP generation, "
            "specialize with SpecializeLayers(fpgapart) first"
        )
    return cast(str, block)


def get_dsp_datapath_limits(dsp_block: str) -> tuple[int, int, int]:
    """Return the maximum (activation, weight, accumulator) operand widths in bits
    that fit the datapath of the given DSP block. These correspond to the DSP B, A
    and P ports respectively. Widths exceeding these limits would be silently
    truncated (or fail synthesis) if mapped onto the DSP-based RTL dot-product core."""
    if dsp_block == "DSP58":
        max_act_width, max_weight_width, max_acc_width = 24, 27, 58
    elif dsp_block == "DSP48E2":
        max_act_width, max_weight_width, max_acc_width = 18, 27, 48
    else:  # DSP48E1
        max_act_width, max_weight_width, max_acc_width = 18, 25, 48
    return max_act_width, max_weight_width, max_acc_width


def get_driver_shapes(model: ModelWrapper) -> Dict[str, Any]:
    idt = []
    idma_names = []
    ishape_normal = []
    ishape_folded = []
    ishape_packed = []
    for idma_ind, graph_in in enumerate(model.graph.input):
        i_tensor_name = graph_in.name
        # get inp tensor properties
        i_tensor_dt = model.get_tensor_datatype(i_tensor_name)
        i_tensor_shape_normal = tuple(model.get_tensor_shape(i_tensor_name))
        # go down into dataflow partition to get folded shape info etc
        # TODO consider setting these as attributes during dataflow partitioning
        i_consumer = model.find_consumer(i_tensor_name)
        assert (
            i_consumer.op_type == "StreamingDataflowPartition"
        ), """
            Ensure CreateDataflowPartition called before driver creation."""
        first_df_model = ModelWrapper(getCustomOp(i_consumer).get_nodeattr("model"))
        assert (
            first_df_model.graph.node[0].op_type == "IODMA_hls"
        ), "First partition must hold input IODMA"
        successors = model.find_direct_successors(i_consumer)
        successor_input_num = list(successors[0].input).index(i_consumer.output[0])
        successor_sdp = getCustomOp(successors[0])
        successor_df_model = ModelWrapper(successor_sdp.get_nodeattr("model"))
        first_node = successor_df_model.find_consumer(
            successor_df_model.graph.input[successor_input_num].name
        )
        i_tensor_shape_folded = tuple(get_hw_custom_op(first_node).get_folded_input_shape())
        # generate dummy folded i/o tensors and their packed versions
        i_tensor_dummy_folded = gen_finn_dt_tensor(i_tensor_dt, i_tensor_shape_folded)
        i_tensor_dummy_packed = finnpy_to_packed_bytearray(i_tensor_dummy_folded, i_tensor_dt)
        i_tensor_shape_packed = i_tensor_dummy_packed.shape
        # append all input tensor info to relevant lists
        idt.append("DataType['%s']" % i_tensor_dt.name)
        ishape_normal.append(i_tensor_shape_normal)
        ishape_folded.append(i_tensor_shape_folded)
        ishape_packed.append(i_tensor_shape_packed)
        idma_names.append(getCustomOp(i_consumer).get_nodeattr("instance_name"))

    odt = []
    odma_names = []
    oshape_normal = []
    oshape_folded = []
    oshape_packed = []
    for odma_ind, graph_out in enumerate(model.graph.output):
        o_tensor_name = graph_out.name
        # get inp tensor properties
        o_tensor_dt = model.get_tensor_datatype(o_tensor_name)
        o_tensor_shape_normal = tuple(model.get_tensor_shape(o_tensor_name))
        # go down into IODMA partition to get folded shape info etc
        # TODO consider setting these as attributes during dataflow partitioning
        o_producer = model.find_producer(o_tensor_name)
        assert (
            o_producer.op_type == "StreamingDataflowPartition"
        ), """
            Ensure CreateDataflowPartition called before driver creation."""
        df_model = ModelWrapper(getCustomOp(o_producer).get_nodeattr("model"))
        assert df_model.graph.node[-1].op_type == "IODMA_hls", "Partition must hold output IODMA"
        predecessors = model.find_direct_predecessors(o_producer)
        predecessor_output_num = list(predecessors[0].output).index(o_producer.input[0])
        predecessor_sdp = getCustomOp(predecessors[0])
        predecessor_df_model = ModelWrapper(predecessor_sdp.get_nodeattr("model"))
        last_node = predecessor_df_model.find_producer(
            predecessor_df_model.graph.output[predecessor_output_num].name
        )
        o_tensor_shape_folded = tuple(get_hw_custom_op(last_node).get_folded_output_shape())
        o_tensor_dummy_folded = gen_finn_dt_tensor(o_tensor_dt, o_tensor_shape_folded)
        o_tensor_dummy_packed = finnpy_to_packed_bytearray(o_tensor_dummy_folded, o_tensor_dt)
        o_tensor_shape_packed = o_tensor_dummy_packed.shape
        # append all output tensor info to relevant lists
        odt.append("DataType['%s']" % o_tensor_dt.name)
        oshape_normal.append(o_tensor_shape_normal)
        oshape_folded.append(o_tensor_shape_folded)
        oshape_packed.append(o_tensor_shape_packed)
        odma_names.append(getCustomOp(o_producer).get_nodeattr("instance_name"))

    return {
        "idt": idt,
        "idma_names": idma_names,
        "ishape_normal": ishape_normal,
        "ishape_folded": ishape_folded,
        "ishape_packed": ishape_packed,
        "odt": odt,
        "odma_names": odma_names,
        "oshape_normal": oshape_normal,
        "oshape_folded": oshape_folded,
        "oshape_packed": oshape_packed,
    }


def resolve_resize_param_input(model: ModelWrapper, node: NodeProto) -> tuple[int, bool]:
    """Identify which input of an ONNX Resize node carries the resampling
    parameter, across the different opset input signatures, and whether that
    parameter is a target output size (``sizes``) rather than ``scales``.

    Returns a ``(param_index, is_sizes)`` tuple where ``param_index`` is the
    index into ``node.input`` and ``is_sizes`` is True if the parameter is a
    ``sizes`` input. Handles:

    * ``(X, scales)`` (Resize-10)                  -> ``(1, False)``
    * ``(X, roi, scales)`` (Resize-11+, no sizes)  -> ``(2, False)``
    * ``(X, roi, scales, sizes)`` (Resize-11+)     -> ``(2, False)`` or ``(3, True)``
    """
    num_inputs = len(node.input)
    if num_inputs == 2:
        # Resize-10: (X, scales)
        return 1, False
    elif num_inputs == 3:
        # Resize-11+: (X, roi, scales), no sizes input
        return 2, False
    elif num_inputs == 4:
        # Resize-11+: (X, roi, scales, sizes); exactly one of scales/sizes is set
        scales_init = model.get_initializer(node.input[2])
        sizes_init = model.get_initializer(node.input[3])
        scales_exists = scales_init is not None and len(scales_init) != 0
        sizes_exists = sizes_init is not None and len(sizes_init) != 0
        assert scales_exists ^ sizes_exists, (
            "%s: Either scales or the target output size must be specified. "
            "Specifying both is prohibited." % node.name
        )
        return (2, False) if scales_exists else (3, True)
    else:
        raise ValueError("%s: Unsupported number of Resize inputs (%d)." % (node.name, num_inputs))
