# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration check system for FINN builds - catches incompatibilities early."""

import importlib
import json
import os
from dataclasses import dataclass, field, fields
from datetime import datetime
from enum import Enum
from typing import Any, List, Optional, Tuple

from finn.builder.build_dataflow_config import (
    AutoFIFOSizingMethod,
    DataflowBuildConfig,
    DataflowOutputType,
    ShellFlowType,
    VerificationStepType,
    verify_step_prereqs,
)
from finn.util.basic import (
    get_pynq_golden_dir,
    get_vivado_version,
    is_versal,
    part_map,
    pynq_golden_files,
    pynq_part_map,
    retired_pynq_boards,
    vitis_part_map,
)


class Severity(Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass
class Check:
    name: str
    severity: Severity
    passed: bool
    message: str
    suggestion: Optional[str] = None


@dataclass
class Report:
    timestamp: str
    vivado_version: Optional[Tuple[int, int]]
    checks: List[Check] = field(default_factory=list)

    def has_errors(self) -> bool:
        return any(c.severity == Severity.ERROR and not c.passed for c in self.checks)


def _check(
    name: str,
    severity: Severity,
    condition: bool,
    msg_fail: str,
    suggestion: Optional[str] = None,
) -> Check:
    """Helper to create a Check result."""
    if condition:
        return Check(name, severity, True, "OK")
    return Check(name, severity, False, msg_fail, suggestion)


def _cfg_default(field_name: str) -> Any:
    """The declared default of a DataflowBuildConfig field, so checks that compare
    against "unset" track the dataclass rather than a hard-coded copy of it."""
    for f in fields(DataflowBuildConfig):
        if f.name == field_name:
            return f.default
    raise AttributeError("DataflowBuildConfig has no field %r" % field_name)


def run_all_config_checks(cfg: DataflowBuildConfig) -> Report:
    """Run all configuration checks and return report."""
    v = get_vivado_version()
    # for the check messages; v is None without Vivado (XILINX_VIVADO unset)
    v_found = "%d.%d" % v if v else "unknown"
    checks = []

    has_bitfile = cfg.generate_outputs and DataflowOutputType.BITFILE in cfg.generate_outputs
    alveo_boards = set(vitis_part_map.keys())
    pynq_boards = set(pynq_part_map.keys())

    # Resolve the shell the build will actually use for the checks below: an unset
    # shell_flow_type is inferred from the board. A board with no shell is only an
    # error when a bitfile is requested, so leave resolved_shell as None here and let
    # the has_bitfile-gated checks below report it.
    try:
        resolved_shell = (
            cfg._resolve_shell_flow_type()
            if (cfg.shell_flow_type is not None or cfg.board is not None)
            else None
        )
    except Exception:
        resolved_shell = None

    # === Vivado Version Checks ===
    if cfg.board == "V80":
        checks.append(
            _check(
                "v80_vivado",
                Severity.ERROR,
                v is not None and v >= (2024, 2),
                f"V80 board requires Vivado 2024.2 or later, found {v_found}",
                "Upgrade to Vivado 2024.2 or later to use V80",
            )
        )

    if resolved_shell == ShellFlowType.SLASH_ALVEO:
        checks.append(
            _check(
                "slash_vivado",
                Severity.ERROR,
                v is not None and v >= (2025, 1),
                f"SLASH_ALVEO shell flow requires Vivado 2025.1, found {v_found}",
                "Upgrade to Vivado 2025.1 for SLASH support",
            )
        )

    if cfg.mlo:
        checks.append(
            _check(
                "mlo_vivado",
                Severity.ERROR,
                v is not None and v >= (2024, 2),
                f"MLO requires Vivado 2024.2 or later, found {v_found}",
                "Upgrade to Vivado 2024.2 or later for MLO support",
            )
        )

    if cfg.board == "AUP-ZU3_8GB":
        checks.append(
            _check(
                "aupzu3_vivado",
                Severity.ERROR,
                v is not None and v >= (2024, 1),
                f"AUP-ZU3_8GB board requires Vivado 2024.1 or later, found {v_found}",
                "Upgrade to Vivado 2024.1 or later to use AUP-ZU3_8GB",
            )
        )

    if v and v not in [(2022, 2), (2024, 2)]:
        checks.append(
            _check(
                "vivado_stable",
                Severity.INFO,
                False,
                f"Vivado {v[0]}.{v[1]} is used. Recommended versions are "
                "2022.2 and 2024.2, other versions can be used but may have unexpected issues.",
            )
        )

    # === Board + Shell Flow Compatibility ===
    if cfg.board and cfg.board not in part_map:
        checks.append(
            _check(
                "board_exists",
                Severity.ERROR,
                False,
                f"Board '{cfg.board}' not found in supported boards",
                f"Valid boards: {', '.join(sorted(part_map.keys()))}",
            )
        )

    if cfg.board in retired_pynq_boards:
        checks.append(
            _check(
                "zynq7000_retired",
                Severity.ERROR,
                False,
                f"Board '{cfg.board}' (Zynq-7000) was retired from official FINN "
                "support with the move to Vivado 2024.2.",
                "The build flow is unchanged and Vivado 2024.2 still supports the "
                "xc7z020 part, so you can re-enable this board by removing it from "
                "retired_pynq_boards in finn.util.basic. The AUP-ZU3_8GB "
                "(Zynq UltraScale+) board is the recommended supported replacement.",
            )
        )

    if cfg.shell_flow_type == ShellFlowType.VITIS_ALVEO and cfg.board is not None:
        checks.append(
            _check(
                "alveo_board_supported",
                Severity.ERROR,
                cfg.board in alveo_boards,
                f"Alveo board '{cfg.board}' is not a supported Alveo target. Support for "
                "some boards (e.g. U280) was dropped with the move to Vitis 2024.2",
                f"Valid Alveo boards: {', '.join(sorted(alveo_boards))}. To keep using a "
                "dropped board (e.g. U280) you can build with Vitis 2022.2 and re-add its "
                "part/platform entries to vitis_part_map/vitis_default_platform (and the "
                "matching Platform class in util/platforms.py).",
            )
        )

    if has_bitfile:
        is_v80 = cfg.board == "V80" or (cfg.fpga_part and cfg.fpga_part.startswith("xcv80"))
        is_slash = resolved_shell == ShellFlowType.SLASH_ALVEO
        if is_v80 or is_slash:  # Only check if V80 or SLASH is involved
            checks.append(
                _check(
                    "v80_slash",
                    Severity.ERROR,
                    is_v80 == is_slash,  # Pass if both match (both true or both false)
                    "V80 board and SLASH_ALVEO shell flow must be used together. "
                    f"Got board={cfg.board}, shell_flow_type={resolved_shell}",
                    "Use board='V80' with shell_flow_type=SLASH_ALVEO, or use a different "
                    "board with VITIS_ALVEO/VIVADO_ZYNQ",
                )
            )

    if has_bitfile and cfg.board in alveo_boards and resolved_shell != ShellFlowType.VITIS_ALVEO:
        checks.append(
            _check(
                "alveo_shell",
                Severity.ERROR,
                False,
                f"Alveo board '{cfg.board}' requires VITIS_ALVEO shell flow, "
                f"but {resolved_shell} was specified",
                "Set shell_flow_type=ShellFlowType.VITIS_ALVEO for Alveo U* boards",
            )
        )

    if has_bitfile and cfg.board in pynq_boards:
        expected_flow = (
            ShellFlowType.VIVADO_VERSAL
            if is_versal(pynq_part_map[cfg.board])
            else ShellFlowType.VIVADO_ZYNQ
        )
        checks.append(
            _check(
                "pynq_shell",
                Severity.ERROR,
                resolved_shell == expected_flow,
                f"PYNQ board '{cfg.board}' requires {expected_flow.name} shell flow, "
                f"but {resolved_shell} was specified",
                f"Set shell_flow_type=ShellFlowType.{expected_flow.name} for this board",
            )
        )

    if cfg.board == "VEK280" and has_bitfile:
        checks.append(
            _check(
                "versal_deploy",
                Severity.ERROR,
                False,
                f"Versal board '{cfg.board}' does not yet support bitfile generation. "
                "System deployment is not available for this Versal device",
                "Remove BITFILE from generate_outputs, or use a different board",
            )
        )

    if has_bitfile and cfg.board == "VCK190":
        golden_dir = get_pynq_golden_dir(cfg.board)
        missing = [f for f in pynq_golden_files if not os.path.isfile(os.path.join(golden_dir, f))]
        checks.append(
            _check(
                "vck190_golden",
                Severity.ERROR,
                not missing,
                f"VCK190 golden reference files missing from {golden_dir}: {', '.join(missing)}",
                "Launch the container with FINN_VCK190_GOLDEN=1 ./run-docker.sh to build them "
                "(needs Vivado, takes a while on first launch)",
            )
        )

    # === Required Field Dependencies ===
    if cfg.mlo and (cfg.loop_body_hierarchy is None or cfg.loop_body_range is None):
        missing = [f for f in ["loop_body_hierarchy", "loop_body_range"] if getattr(cfg, f) is None]
        checks.append(
            _check(
                "mlo_fields",
                Severity.ERROR,
                False,
                f"MLO requires {', '.join(missing)} to identify the repeating layer sequence",
                "Provide loop body metadata from PyTorch model hierarchy",
            )
        )

    if (
        has_bitfile
        and cfg.shell_flow_type in (ShellFlowType.VIVADO_ZYNQ, ShellFlowType.VIVADO_VERSAL)
        and cfg.board is None
    ):
        flow_name = (
            "VIVADO_VERSAL" if cfg.shell_flow_type == ShellFlowType.VIVADO_VERSAL else "VIVADO_ZYNQ"
        )
        checks.append(
            _check(
                "pynq_board",
                Severity.ERROR,
                False,
                f"BITFILE generation with {flow_name} requires 'board' to be set. "
                "PYNQBuild needs the board name and will fail in step_synthesize_bitfile "
                "if missing",
                f"Set board to a valid {flow_name} board name",
            )
        )

    if has_bitfile and cfg.shell_flow_type == ShellFlowType.VITIS_ALVEO:
        if cfg.board is None and cfg.vitis_platform is None:
            checks.append(
                _check(
                    "vitis_platform",
                    Severity.ERROR,
                    False,
                    "BITFILE generation with VITIS_ALVEO requires 'board' or 'vitis_platform' "
                    "to be set. VitisLink needs platform resolution and will fail in "
                    "step_synthesize_bitfile if missing",
                    "Set board (e.g., 'U250') or vitis_platform explicitly",
                )
            )

    needs_folding = cfg.generate_outputs and any(
        o != DataflowOutputType.ESTIMATE_REPORTS for o in cfg.generate_outputs
    )
    if needs_folding and cfg.target_fps is None and cfg.folding_config_file is None:
        checks.append(
            _check(
                "folding_missing",
                Severity.ERROR,
                False,
                "Neither target_fps nor folding_config_file is set. Nodes stay at "
                "their creation-time PE=1/SIMD=1, the most folded and slowest "
                "implementation, and the build will silently run to completion "
                "with it instead of failing fast",
                "Set target_fps for automatic folding, or provide folding_config_file "
                "for manual PE/SIMD settings, so a slow build isn't mistaken for "
                "a deliberate choice",
            )
        )

    # === Environment Variables ===
    if has_bitfile and resolved_shell == ShellFlowType.VITIS_ALVEO:
        missing = [
            v for v in ["VITIS_PATH", "PLATFORM_REPO_PATHS", "XILINX_XRT"] if v not in os.environ
        ]
        if missing:
            checks.append(
                _check(
                    "vitis_envvars",
                    Severity.ERROR,
                    False,
                    f"VITIS_ALVEO flow requires environment variables: {', '.join(missing)}",
                    "VITIS_PATH and XILINX_XRT are set by the Docker container (ensure "
                    "SKIP_XRT is not set). PLATFORM_REPO_PATHS must be set by the user",
                )
            )

    # === File Existence ===
    if cfg.folding_config_file and not os.path.isfile(cfg.folding_config_file):
        checks.append(
            _check(
                "folding_config",
                Severity.ERROR,
                False,
                f"folding_config_file not found: {cfg.folding_config_file}",
                "Check the path or remove folding_config_file and set target_fps "
                "to use automatic folding",
            )
        )

    if cfg.specialize_layers_config_file and not os.path.isfile(cfg.specialize_layers_config_file):
        checks.append(
            _check(
                "specialize_config",
                Severity.ERROR,
                False,
                f"specialize_layers_config_file not found: {cfg.specialize_layers_config_file}",
                "Check the path or remove specialize_layers_config_file "
                "to use default layer specialization",
            )
        )

    if cfg.verify_steps:
        for f, name in [
            (cfg.verify_input_npy, "verify_input_npy"),
            (cfg.verify_expected_output_npy, "verify_expected_output_npy"),
        ]:
            if f and not os.path.isfile(f):
                checks.append(
                    _check(
                        "verify_files",
                        Severity.ERROR,
                        False,
                        f"{name} not found: {f}",
                        "Provide valid verification input/output .npy files "
                        "or disable verification",
                    )
                )

        # each verify_steps entry is only ever triggered from inside one specific
        # step, itself part of one specific phase; if steps/start_step/stop_step
        # leaves that step out, the entry is silently never verified
        #
        # The (phase, step) prerequisite for each VerificationStepType is defined
        # next to the enum itself, in build_dataflow_config.verify_step_prereqs.
        try:
            # imported lazily via importlib (rather than a top-level import) since
            # build_dataflow imports this module, and a top-level import back
            # would be circular
            build_dataflow_mod = importlib.import_module("finn.builder.build_dataflow")
            resolved_names = {
                fn.__name__ for fn in build_dataflow_mod.resolve_build_steps(cfg, partial=True)
            }
        except (ValueError, AttributeError):
            # steps/start_step/stop_step can't be resolved; that will fail on its
            # own once the build actually starts, nothing more to check here
            resolved_names = None

        if resolved_names is not None:
            for vstep in cfg._resolve_verification_steps():
                phase_name, step_name = verify_step_prereqs.get(vstep, (None, None))
                phase_missing = phase_name and phase_name not in resolved_names
                step_missing = step_name not in resolved_names
                if phase_missing and step_missing:
                    # verify_steps entries may be VerificationStepType enum members
                    # or plain strings; normalize to the string form for the message
                    vstep_name = getattr(vstep, "value", vstep)
                    checks.append(
                        _check(
                            "verify_step_prereq",
                            Severity.WARNING,
                            False,
                            f"verify_steps includes {vstep_name}, but neither "
                            f"{phase_name} nor {step_name} is in the resolved "
                            "build steps (steps/start_step/stop_step). That "
                            "verification would silently never run",
                            f"Include {phase_name} (or {step_name}) in steps, "
                            "adjust start_step/stop_step so it runs, or remove "
                            "this entry from verify_steps",
                        )
                    )

    # === FIFO Sizing Strategy ===
    # an unknown auto_fifo_strategy only fails in step_set_fifo_depths, partway into
    # the build, so catch it here
    if cfg.auto_fifo_depths:
        strategy = cfg.auto_fifo_strategy
        valid = [m.value for m in AutoFIFOSizingMethod]
        checks.append(
            _check(
                "auto_fifo_strategy",
                Severity.ERROR,
                strategy in valid or strategy == "characterize",
                f"auto_fifo_strategy={strategy!r} is not a FIFO sizing strategy",
                "Set auto_fifo_strategy to one of " + ", ".join(valid),
            )
        )
        if strategy == "characterize":
            checks.append(
                _check(
                    "auto_fifo_strategy_deprecated",
                    Severity.WARNING,
                    False,
                    "auto_fifo_strategy 'characterize' has been replaced by 'heuristic_rtlsim' "
                    "(which it now runs) and will be removed in a future release",
                    "Set auto_fifo_strategy to 'heuristic_rtlsim' or 'heuristic_analytical'",
                )
            )
        # InsertAndSetFIFODepths cannot simulate a FINNLoop as part of its stitched
        # design; step_set_fifo_depths would only fail late in the build
        if cfg.mlo and strategy == AutoFIFOSizingMethod.LARGEFIFO_RTLSIM:
            checks.append(
                _check(
                    "auto_fifo_strategy_mlo",
                    Severity.ERROR,
                    False,
                    "auto_fifo_strategy 'largefifo_rtlsim' (the default) cannot size the FIFOs "
                    "around a FINNLoop; MLO models need a heuristic strategy. The FIFOs inside "
                    "the loop bodies are sized by simulating each body, whatever the strategy",
                    "Set auto_fifo_strategy to 'heuristic_rtlsim' or 'heuristic_analytical'",
                )
            )

    # === FIFO Debug Logging ===
    # fifo_log_flush_cycles reaches the RTL via int() in _attach_fifo_debug_logs and
    # InsertAndSetFIFODepths; None or a negative value only fails there, partway into
    # the build, so catch it here instead. 0 is legal: it disables periodic flushing.
    if cfg.debug_fifo and not isinstance(cfg.fifo_log_flush_cycles, int):
        checks.append(
            _check(
                "fifo_log_flush_cycles",
                Severity.ERROR,
                False,
                "debug_fifo=True but fifo_log_flush_cycles="
                f"{cfg.fifo_log_flush_cycles!r} is not an integer",
                "Set fifo_log_flush_cycles to a non-negative integer number of cycles, "
                "or 0 to only flush the logs when the simulation ends",
            )
        )
    elif (
        cfg.debug_fifo
        and isinstance(cfg.fifo_log_flush_cycles, int)
        and cfg.fifo_log_flush_cycles < 0
    ):
        checks.append(
            _check(
                "fifo_log_flush_cycles",
                Severity.ERROR,
                False,
                f"fifo_log_flush_cycles={cfg.fifo_log_flush_cycles} is negative",
                "Set fifo_log_flush_cycles to a non-negative integer number of cycles, "
                "or 0 to only flush the logs when the simulation ends",
            )
        )

    if not cfg.debug_fifo:
        fifo_log_opts = [
            (name, getattr(cfg, name), _cfg_default(name))
            for name in ["fifo_log_verbose", "fifo_log_flush_cycles"]
        ]
        customized = [(n, val) for n, val, default in fifo_log_opts if val != default]
        if customized:
            checks.append(
                _check(
                    "fifo_log_without_debug",
                    Severity.WARNING,
                    False,
                    ", ".join(f"{n}={v!r}" for n, v in customized)
                    + " differs from the default but debug_fifo=False, so no FIFO logs "
                    "are written and the setting has no effect",
                    "Set debug_fifo=True to enable FIFO logging, or drop these settings",
                )
            )

    # === Warnings ===
    if cfg.shell_flow_type is not None and not has_bitfile:
        checks.append(
            _check(
                "shell_no_bitfile",
                Severity.WARNING,
                False,
                f"shell_flow_type={cfg.shell_flow_type.name} is set but BITFILE is not in "
                "generate_outputs. Shell flow type is only used for bitfile generation",
                "Add BITFILE to generate_outputs or remove shell_flow_type",
            )
        )

    if not cfg.standalone_thresholds or cfg.default_swg_exception:
        checks.append(
            _check(
                "deprecated_options",
                Severity.WARNING,
                False,
                "standalone_thresholds and default_swg_exception have no effect: activations "
                "are always stand-alone layers after a DotProd layer, which also replaces the "
                "sliding window generator whose FIFOs default_swg_exception capped",
                "Remove standalone_thresholds and default_swg_exception from the configuration",
            )
        )

    if cfg.target_fps and cfg.folding_config_file:
        checks.append(
            _check(
                "fps_folding",
                Severity.WARNING,
                False,
                "Both target_fps and folding_config_file are set. target_fps drives automatic "
                "folding, but folding_config_file overrides it. Setting both is redundant",
                "Use target_fps for automatic folding OR folding_config_file for manual "
                "folding, not both",
            )
        )

    if cfg.mlo and cfg.generate_outputs:
        if (
            DataflowOutputType.ESTIMATE_REPORTS in cfg.generate_outputs
            or DataflowOutputType.RTLSIM_PERFORMANCE in cfg.generate_outputs
        ):
            checks.append(
                _check(
                    "mlo_performance",
                    Severity.INFO,
                    False,
                    "MLO throughput (estimate and RTLSIM_PERFORMANCE) assumes that the loop "
                    "controller keeps the loop body fully busy, with ideal external memory; "
                    "it is an upper bound. The RTLSIM_PERFORMANCE latency is not available "
                    "for MLO models",
                )
            )
    if cfg.mlo_parallel_rtlsim and not cfg.mlo:
        checks.append(
            _check(
                "mlo_parallel_rtlsim",
                Severity.WARNING,
                False,
                "mlo_parallel_rtlsim=True without mlo=True has no effect",
                "Enable mlo or remove mlo_parallel_rtlsim",
            )
        )
    if (
        cfg.mlo
        and cfg.mlo_parallel_rtlsim
        and VerificationStepType.STITCHED_IP_RTLSIM in cfg._resolve_verification_steps()
        and not cfg.verify_input_npy
    ):
        checks.append(
            _check(
                "mlo_parallel_rtlsim_input",
                Severity.ERROR,
                False,
                "mlo_parallel_rtlsim=True needs verify_input_npy: the parallel stitched-IP "
                "rtlsim derives its per-iteration golden frames from it",
                "Set verify_input_npy, or disable mlo_parallel_rtlsim",
            )
        )
    if cfg.mlo and cfg.verify_save_full_context:
        checks.append(
            _check(
                "mlo_context",
                Severity.WARNING,
                False,
                "MLO with verify_save_full_context=True: After step_hw_ip_gen, MLO becomes "
                "a single IP block. Node-by-node rtlsim cannot access intermediate tensors "
                "inside the MLO",
            )
        )

    if cfg.minimize_bit_width is False:
        checks.append(
            _check(
                "minimize_bit_width",
                Severity.WARNING,
                False,
                "minimize_bit_width=False: Bit width minimization is recommended for all "
                "builds. Disabling it may result in suboptimal resource utilization",
                "Set minimize_bit_width=True for better resource usage",
            )
        )

    # === Info ===
    if cfg.verify_save_full_context:
        checks.append(
            _check(
                "full_context",
                Severity.INFO,
                False,
                "verify_save_full_context=True: Full execution context is not available for "
                "stitched IP rtlsim. The simulation sees the entire design as one IP block, "
                "so only top-level inputs and outputs are visible",
            )
        )

    if cfg.verify_save_rtlsim_waveforms or cfg.fifosim_save_waveform:
        checks.append(
            _check(
                "waveform_size",
                Severity.INFO,
                False,
                "Waveform saving enabled: .wdb files can become very large, especially for "
                "longer simulations. Ensure sufficient disk space is available",
            )
        )

    if cfg.generate_outputs and DataflowOutputType.CPP_DRIVER in cfg.generate_outputs:
        checks.append(
            _check(
                "cpp_driver",
                Severity.INFO,
                False,
                "C++ driver requested: The C++ driver is a community-maintained project",
            )
        )

    if resolved_shell == ShellFlowType.SLASH_ALVEO:
        checks.append(
            _check(
                "slash_external",
                Severity.INFO,
                False,
                "SLASH_ALVEO shell flow is maintained externally. For issues specific to "
                "SLASH, please consult the SLASH documentation",
            )
        )

    return Report(timestamp=datetime.now().isoformat(), vivado_version=v, checks=checks)


def format_report(report: Report) -> str:
    """Format report for human-readable output."""
    lines = ["=" * 70, "FINN Build Configuration Check Report", "=" * 70]
    lines.append(f"Timestamp: {report.timestamp}")
    lines.append(
        f"Vivado: {report.vivado_version[0]}.{report.vivado_version[1]}"
        if report.vivado_version
        else "Vivado: Not detected"
    )
    lines.append("-" * 70)

    errors = [c for c in report.checks if c.severity == Severity.ERROR and not c.passed]
    warnings = [c for c in report.checks if c.severity == Severity.WARNING and not c.passed]
    infos = [c for c in report.checks if c.severity == Severity.INFO and not c.passed]

    for label, symbol, items in [
        ("ERRORS", "X", errors),
        ("WARNINGS", "!", warnings),
        ("INFO", "i", infos),
    ]:
        if items:
            lines.append(f"\n{label}:")
            for c in items:
                lines.append(f"  [{symbol}] {c.name}: {c.message}")
                if c.suggestion:
                    lines.append(f"      -> {c.suggestion}")

    lines.append(f"\nSUMMARY: {len(errors)} errors, {len(warnings)} warnings, {len(infos)} info")
    lines.append("=" * 70)
    return "\n".join(lines)


def save_report(report: Report, output_dir: str) -> str:
    """Save report to output_dir as .txt and .json. Returns path to text report."""
    txt_path = os.path.join(output_dir, "config_check_report.txt")
    json_path = os.path.join(output_dir, "config_check_report.json")

    with open(txt_path, "w") as f:
        f.write(format_report(report))

    with open(json_path, "w") as f:
        json.dump(
            {
                "timestamp": report.timestamp,
                "vivado_version": list(report.vivado_version) if report.vivado_version else None,
                "checks": [
                    {
                        "name": c.name,
                        "severity": c.severity.value,
                        "passed": c.passed,
                        "message": c.message,
                        "suggestion": c.suggestion,
                    }
                    for c in report.checks
                ],
                "summary": {
                    "errors": sum(
                        1 for c in report.checks if c.severity == Severity.ERROR and not c.passed
                    ),
                    "warnings": sum(
                        1 for c in report.checks if c.severity == Severity.WARNING and not c.passed
                    ),
                    "info": sum(
                        1 for c in report.checks if c.severity == Severity.INFO and not c.passed
                    ),
                },
            },
            f,
            indent=2,
        )

    return txt_path
