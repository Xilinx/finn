# Copyright (C) 2020, Xilinx, Inc.
# Copyright (C) 2025, Advanced Micro Devices, Inc.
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

from __future__ import annotations

import inspect
import json
import logging
import numpy as np
import os
import qonnx
import qonnx.util.basic
import shlex
import shutil
import warnings
from collections.abc import Callable, Sequence
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.util.basic import get_by_name, roundup_to_integer_multiple
from string import Template
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union, cast

import finn.util
from finn import resources
from finn.util.basic import get_driver_shapes, make_build_dir
from finn.util.data_packing import to_external_tensor, weight_stream_to_memory_image
from finn.util.fpgadataflow import get_hw_custom_op
from finn.util.launcher import ToolFailed, run_tool
from finn.util.rtlsim import dat_file_to_numpy_array

from . import template_driver

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.rtl.finn_loop import FINNLoop


def _extract_license_header(source_module: ModuleType) -> str:
    """Return the leading comment/blank-line block from a module's source file.

    Used so that generated minimal copies of a source file keep the original
    copyright/license notice intact."""
    src_lines = inspect.getsource(source_module).splitlines()
    header = []
    for line in src_lines:
        if line.startswith("#") or line.strip() == "":
            header.append(line)
        else:
            break
    return "\n".join(header).rstrip()


# Import blocks of the trimmed qonnx.util.basic and finn.util.data_packing copies
# in the generated PYNQ driver: the names their copied functions use at run time
MINIMAL_BASIC_IMPORTS = (
    "import numpy as np\n"
    "from typing import cast\n\n"
    "from qonnx.core.datatype import BaseDataType, DataType, FixedPointType"
)
MINIMAL_DATA_PACKING_IMPORTS = (
    "import numpy as np\n\n"
    "from qonnx.core.datatype import DataType, FixedPointType\n"
    "from qonnx.util.basic import roundup_to_integer_multiple"
)


def _generate_minimal_module(
    target_file: str,
    source_module: ModuleType,
    functions: Sequence[Callable[..., Any]],
    import_block: str,
) -> None:
    """Write a lightweight copy of source_module to target_file that contains
    only the given functions, the original license header and a minimal import
    block.

    The generated PYNQ driver only needs a small subset of the helper functions
    in qonnx.util.basic and finn.util.data_packing. Copying those files verbatim
    would pull heavy imports (onnx, bitstring) onto the deployment board, even
    though none of that functionality is exercised by the driver. Emitting a
    trimmed-down module keeps the board dependencies limited to numpy (+pynq)."""
    orig_module = source_module.__name__
    license_header = _extract_license_header(source_module)
    note = (
        "# This is a minimal version of {0}, containing only the subset of\n"
        "# functions required by the generated PYNQ driver. It is trimmed down to\n"
        "# keep the runtime dependencies on the deployment board lightweight\n"
        "# (avoiding heavy imports such as onnx / bitstring). Refer to the full\n"
        "# {0} in the original source tree for the complete implementation."
    ).format(orig_module)
    bodies = "\n\n\n".join(inspect.getsource(fn) for fn in functions)
    # annotations stay unevaluated: the trimmed import block does not import
    # the typing-only names (NDArray, BaseDataType, ...) the functions use
    content = (
        license_header
        + "\n\n"
        + note
        + "\n\nfrom __future__ import annotations\n\n"
        + import_block.strip()
        + "\n\n\n"
        + bodies.rstrip()
        + "\n"
    )
    with open(target_file, "w") as f:
        f.write(content)


class MakeCPPDriver(Transformation):
    """Create CPP code to correctly interface the generated
    accelerator, including data packing/unpacking. Should be called
    after conversion to HLS layers, folding and the creation of
    dataflow partitions for correct operation.
    platform: has to be "vitis-xrt", otherwise an error is thrown
    Outcome if successful: sets the cpp_driver_dir attribute in the ONNX
    ModelProto's metadata_props field, with the created driver dir as the
    value.
    runtime writeable weights not yet supported.
    """

    # TODO: Enable multiple input types! Now only assumes the first one
    @staticmethod
    def resolve_dt_name(s: str) -> str:
        s = s.replace("DataType[", "").replace("]", "")
        if s in ["BINARY", "TERNARY", "BIPOLAR"]:
            return "Datatype" + s[0] + s[1:].lower()
        elif s.startswith("U"):
            return "DatatypeUInt<" + s.replace("UINT", "") + ">"
        elif s.startswith("I"):
            return "DatatypeInt<" + s.replace("INT", "") + ">"
        elif "FLOAT" in s:
            return "DatatypeFloat"
        else:
            # TODO: Implement correct exporting for "DatatypeFixed",
            # which needs two template arguments
            raise RuntimeError(f"Unknown datatype for C++ Driver:{s}")

    def __init__(
        self,
        platform: str,
        version: str | None,
    ) -> None:
        super().__init__()
        self.platform: str = platform
        assert platform in [
            "vitis-xrt",
            "slash-vrt",
        ], "CPP driver only supports Vitis/XRT and SLASH/VRT devices, use PYNQ driver instead."
        self.version = version
        self.command_log_dir: Optional[str] = None

        # Define variables for the repository URL and commit hash
        if self.platform == "vitis-xrt":
            self.repository_url = "https://github.com/eki-project/finn-cpp-driver.git"
        else:
            self.repository_url = "https://github.com/JOOpdenhoevel/finn-vrt-driver.git"

        if version == "latest" or version is None:
            self.commit_hash = "HEAD"
        else:
            self.commit_hash = version

    # Get the base C++ driver repo
    def _run_command(
        self,
        command: Union[str, Sequence[str]],
        cwd: Optional[str] = None,
        debug: bool = False,
    ) -> None:
        """Run a driver-generation utility, keeping separate transcripts per operation."""
        argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not argv:
            raise ValueError("Empty command")
        stem = os.path.basename(argv[0])
        replay_dir = cwd or os.getcwd()
        if stem == "git":
            if self.command_log_dir is None:
                self.command_log_dir = make_build_dir(prefix="cpp_driver_logs_")
            replay_dir = self.command_log_dir
            if len(argv) > 1:
                stem += "-" + argv[1]
        try:
            result = run_tool(argv, cwd=cwd, replay=os.path.join(replay_dir, stem + ".sh"))
            if debug:
                log.debug(result.stdout.decode("utf-8", errors="replace"))
        except ToolFailed as exc:
            log.error(str(exc))
            raise

    def _build_vitis_config(self, model: ModelWrapper) -> list[dict[str, Any]]:
        """
        Build a configuration for the Vitis/XRT driver application
        """
        driver_shapes: Dict[str, Any] = get_driver_shapes(model)
        bitfile_path = model.get_metadata_prop("bitfile")

        # Path of the xclbin in the finn compiler project
        # Get kernel names using xclbinutil
        self._run_command(
            [
                "xclbinutil",
                "-i",
                bitfile_path,
                "--dump-section",
                "IP_LAYOUT:JSON:ip_layout.json",
                "--force",
            ],
            cwd=os.path.dirname(bitfile_path),
        )
        ips = None
        with open(os.path.join(os.path.dirname(bitfile_path), "ip_layout.json")) as f:
            ips = json.loads(f.read())["ip_layout"]["m_ip_data"]

        # Get only ips that are kernels
        def is_io(x: dict[str, Any]) -> bool:
            return (
                x["m_type"] == "IP_KERNEL"
                and x["m_base_address"] != "not_used"
                and ("idma" in x["m_name"] or "odma" in x["m_name"])
            )

        idmas = [x["m_name"] for x in ips if is_io(x) and "idma" in x["m_name"]]
        odmas = [x["m_name"] for x in ips if is_io(x) and "odma" in x["m_name"]]

        def formatKernelName(kname: str) -> str:
            kparts = kname.split(":")
            return kparts[0] + ":{" + kparts[1] + "}"

        # Create idma and odma entries
        jsonIdmas = []
        jsonOdmas = []
        for i in range(len(driver_shapes["idma_names"])):
            jsonIdmas.append(
                {
                    "kernelName": [
                        formatKernelName(name)
                        for name in idmas
                        if driver_shapes["idma_names"][i] == name.rsplit(":", 1)[-1]
                    ][0],
                    "normalShape": driver_shapes["ishape_normal"][i],
                    "foldedShape": driver_shapes["ishape_folded"][i],
                    "packedShape": driver_shapes["ishape_packed"][i],
                }
            )
        for i in range(len(driver_shapes["odma_names"])):
            jsonOdmas.append(
                {
                    "kernelName": [
                        formatKernelName(name)
                        for name in odmas
                        if driver_shapes["odma_names"][i] == name.rsplit(":", 1)[-1]
                    ][0],
                    "normalShape": driver_shapes["oshape_normal"][i],
                    "foldedShape": driver_shapes["oshape_folded"][i],
                    "packedShape": driver_shapes["oshape_packed"][i],
                }
            )

        data = []
        data.append(
            {
                "xrtDeviceIndex": 0,
                "xclbinPath": os.path.abspath(bitfile_path),
                "name": "MainDevice",
                "idmas": jsonIdmas,
                "odmas": jsonOdmas,
            }
        )
        return data

    def _build_slash_config(self, model: ModelWrapper) -> list[dict[str, Any]]:
        """
        Build a configuration for the Slash/VRT driver application
        """
        driver_shapes: Dict[str, Any] = get_driver_shapes(model)
        bitfile_path = model.get_metadata_prop("bitfile")
        assert bitfile_path is not None, "Bitfile missing, please run SlashLink first!"

        return [
            {
                "bdf": "Change me!",
                "bitfile": bitfile_path,
                "name": "MainDevice",
                "idmas": [
                    {
                        "kernelName": name,
                        "normalShape": shape_normal,
                        "foldedShape": shape_folded,
                        "packedShape": shaped_packed,
                    }
                    for (name, shape_normal, shape_folded, shaped_packed) in zip(
                        driver_shapes["idma_names"],
                        driver_shapes["ishape_normal"],
                        driver_shapes["ishape_folded"],
                        driver_shapes["ishape_packed"],
                    )
                ],
                "odmas": [
                    {
                        "kernelName": name,
                        "normalShape": shape_normal,
                        "foldedShape": shape_folded,
                        "packedShape": shaped_packed,
                    }
                    for (name, shape_normal, shape_folded, shaped_packed) in zip(
                        driver_shapes["odma_names"],
                        driver_shapes["oshape_normal"],
                        driver_shapes["oshape_folded"],
                        driver_shapes["oshape_packed"],
                    )
                ],
            }
        ]

    def apply(self, model: ModelWrapper) -> Tuple[ModelWrapper, bool]:
        driver_shapes: Dict[str, Any] = get_driver_shapes(model)
        ext_weight_dma_cnt: int  # noqa
        weights_dir: str  # noqa
        # ext_weight_dma_cnt, weights_dir = write_weights(model, cpp_driver_dir)

        # * Creating the driver dir if it doesnt exist yet
        # create a temporary folder for the generated driver
        cpp_driver_dir = make_build_dir(prefix="cpp_driver_")
        model.set_metadata_prop("cpp_driver_dir", cpp_driver_dir)
        # Diagnostics contain build-host paths; keep them outside the driver
        # tree copied into the deployment package.
        self.command_log_dir = make_build_dir(prefix="cpp_driver_logs_")
        model.set_metadata_prop("cpp_driver_log_dir", self.command_log_dir)
        json_path = os.path.join(cpp_driver_dir, "acceleratorconfig.json")
        header_path = os.path.join(cpp_driver_dir, "AcceleratorDatatypes.h")

        # Step-by-step equivalent of the provided bash script
        self._run_command(["git", "init"], cwd=cpp_driver_dir)
        self._run_command(
            ["git", "remote", "add", "origin", self.repository_url], cwd=cpp_driver_dir
        )
        self._run_command(
            ["git", "fetch", "origin", self.commit_hash, "--depth=1"], cwd=cpp_driver_dir
        )
        self._run_command(["git", "checkout", "FETCH_HEAD"], cwd=cpp_driver_dir)
        self._run_command(
            ["git", "submodule", "update", "--init", "--recursive"], cwd=cpp_driver_dir
        )

        # * Writing the header file
        inputDatatype: str = MakeCPPDriver.resolve_dt_name(
            driver_shapes["idt"][0].replace("'", "")
        )  # .get_canonical_name())
        outputDatatype: str = MakeCPPDriver.resolve_dt_name(
            driver_shapes["odt"][0].replace("'", "")
        )  # .get_canonical_name())
        with open(
            os.path.join(
                cpp_driver_dir, "src", "FINNCppDriver", "config", "FinnDriverUsedDatatypes.h.in"
            ),
            "r",
        ) as f_in:
            header = f_in.read()
            template_handler = Template(header)
            templated_str = template_handler.substitute(
                inputDatatype=inputDatatype, outputDatatype=outputDatatype
            )
            with open(header_path, "w+") as f:
                f.write(templated_str)

        # * Writing the json file
        # TODO: Update this for multi-fpga usage (more than one device!)
        if self.platform == "vitis-xrt":
            data = self._build_vitis_config(model)
        else:
            data = self._build_slash_config(model)

        with open(json_path, "w+") as f:
            f.write(json.dumps(data, indent=4))

        return (model, False)


class MakePYNQDriver(Transformation):
    """Create PYNQ Python code to correctly interface the generated
    accelerator, including data packing/unpacking. Should be called
    after conversion to HLS layers, folding and the creation of
    dataflow partitions for correct operation.

    platform: one of ["pynq-iodma", "vitis-xrt"]

    Outcome if successful: sets the pynq_driver_dir attribute in the ONNX
    ModelProto's metadata_props field, with the created driver dir as the
    value. If any layers use runtime-writable parameters, those will be gathered
    under the runtime_weights/ subfolder of the pynq_driver_dir.

    Layers with mem_mode="external" get their weights from a weight IODMA; their
    initial weights are written to runtime_weights/<idma>.npy and can be replaced
    there at runtime. runtime_writeable_weights does not apply to them (they have
    no AXI-lite weight interface), so no .dat file is generated for them.
    """

    def __init__(self, platform: str) -> None:
        super().__init__()
        if platform == "zynq-iodma":
            warnings.warn(
                'Platform "zynq-iodma" has been renamed to "pynq-iodma" and will be '
                "removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            platform = "pynq-iodma"
        self.platform = platform

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        # create a temporary folder for the generated driver
        pynq_driver_dir = make_build_dir(prefix="pynq_driver_")
        model.set_metadata_prop("pynq_driver_dir", pynq_driver_dir)

        # create the base FINN driver -- same for all accels
        driver_base_template = resources.join("qnn-data", "templates/driver/driver_base.py")
        driver_base_py = pynq_driver_dir + "/driver_base.py"
        shutil.copy(driver_base_template, driver_base_py)
        # driver depends on qonnx and finn packages
        # extract individual source files and copy to driver folder
        qonnx_target_path = pynq_driver_dir + "/qonnx"
        finn_target_path = pynq_driver_dir + "/finn"
        os.makedirs(qonnx_target_path + "/core", exist_ok=True)
        os.makedirs(qonnx_target_path + "/util", exist_ok=True)
        os.makedirs(finn_target_path + "/util", exist_ok=True)
        qonnx_path = qonnx.__path__[0]
        finn_util_path = finn.util.__path__[0]
        files_to_copy = []
        files_to_copy.append(
            (qonnx_path + "/core/datatype.py", qonnx_target_path + "/core/datatype.py")
        )
        files_to_copy.append(
            (qonnx_path + "/core/__init__.py", qonnx_target_path + "/core/__init__.py")
        )
        files_to_copy.append(
            (qonnx_path + "/util/__init__.py", qonnx_target_path + "/util/__init__.py")
        )
        files_to_copy.append(
            (
                finn_util_path + "/__init__.py",
                finn_target_path + "/util/__init__.py",
            )
        )
        for src_file, target_file in files_to_copy:
            shutil.copy(src_file, target_file)

        # qonnx.util.basic and finn.util.data_packing are not copied verbatim:
        # the driver only needs a handful of pure-numpy helpers from each, while
        # the full files import onnx (qonnx.util.basic) and bitstring
        # (finn.util.data_packing). Emitting a trimmed-down module keeps those
        # heavy dependencies off the deployment board.
        _generate_minimal_module(
            qonnx_target_path + "/util/basic.py",
            qonnx.util.basic,
            [
                qonnx.util.basic.roundup_to_integer_multiple,
                qonnx.util.basic.gen_finn_dt_tensor,
            ],
            MINIMAL_BASIC_IMPORTS,
        )
        dp = finn.util.data_packing
        _generate_minimal_module(
            finn_target_path + "/util/data_packing.py",
            dp,
            [
                dp.finnpy_to_packed_bytearray,
                dp._pack_whole_byte_container,
                dp._pack_bit_double_reverse,
                dp._pack_general,
                dp.finnpy_to_int_array,
                dp.int_array_to_packed_bytearray,
                dp.packed_bytearray_to_finnpy,
                dp.prepare_values,
                dp.unsiged_array_to_signed,
                dp.packed_bytearray_to_finnpy_fast,
                dp.data_prepared_to_finnpy_bipolar,
                dp.data_prepared_to_finnpy_ternary,
                dp.data_prepared_to_finnpy_fixed,
                dp.data_prepared_to_finnpy_int,
                dp.packed_bytearray_to_finnpy_float,
            ],
            MINIMAL_DATA_PACKING_IMPORTS,
        )

        driver_shapes: Dict[str, Any] = get_driver_shapes(model)

        weights_base_dir = pynq_driver_dir + "/weights"
        runtime_weights_dir = weights_base_dir + "/runtime_weights"
        mlo_weights_dir = weights_base_dir + "/mlo_weights"

        idma_idx = 0
        ext_weight_dma_cnt = 0
        ext_weight_passes_dict: Dict[str, int] = {}

        for node in model.graph.node:
            assert (
                node.op_type == "StreamingDataflowPartition"
            ), "CreateDataflowPartition needs to be applied before driver generation"

            if len(node.input) > 0:
                producer = model.find_producer(node.input[0])
                init_tensor = model.get_initializer(node.input[0])
            else:
                producer = None
                init_tensor = None

            if producer is None:  # input dma?
                sdp_inst = getCustomOp(node)
                idma_name = sdp_inst.get_nodeattr("instance_name")
                df_model = ModelWrapper(sdp_inst.get_nodeattr("model"))
                assert df_model.graph.node[0].op_type == "IODMA_hls"
                iodma_node = getCustomOp(df_model.graph.node[0])
                if iodma_node.get_nodeattr("burstMode") == "wrap":  # input weights dma?
                    dma_sdp_output = sdp_inst.onnx_node.output[0]
                    dma_target_sdp = getCustomOp(model.find_consumer(dma_sdp_output))
                    dma_target_model = ModelWrapper(dma_target_sdp.get_nodeattr("model"))
                    # follow the partition output, as a DWC may sit after the IODMA
                    dma_consumer = dma_target_model.find_consumer(df_model.graph.output[0].name)
                    # skip FIFOs/DWCs: the driver replays the weight image as often
                    # per inference as the consuming layer reads its weights
                    while dma_consumer.op_type.startswith(
                        ("StreamingFIFO", "StreamingDataWidthConverter")
                    ):
                        dma_consumer = dma_target_model.find_consumer(dma_consumer.output[0])
                    consumer_inst = get_hw_custom_op(dma_consumer)
                    if hasattr(consumer_inst, "get_weight_passes"):
                        # a tiled, lane-parallel or transposed DotProd serves several
                        # output pixels per pass
                        passes = int(consumer_inst.get_weight_passes())
                    else:
                        oshape = dma_target_model.get_tensor_shape(dma_consumer.output[0])
                        passes = int(oshape[1] * oshape[2]) if len(oshape) == 4 else 1
                    ext_weight_passes_dict[idma_name] = passes

                    init_tensor = df_model.get_initializer(iodma_node.onnx_node.input[0])
                    ext_weight_dma_cnt += 1
                    w_dtype = df_model.get_tensor_datatype(iodma_node.onnx_node.input[0])
                    if hasattr(consumer_inst, "get_iodma_weight_image"):
                        # beats of the consumer's weight stream, lane 0 first
                        # (InsertIODMA): lane 0 at the least significant bits,
                        # the least significant byte first; packed in the datatype
                        # of the stream, which differs from the tensor's for an
                        # XNOR popcount (BIPOLAR values, BINARY tensor)
                        w_dtype = consumer_inst.get_input_datatype(1)
                        beat_bits = init_tensor.shape[-1] * w_dtype.bitwidth()
                        if beat_bits % 8 != 0:
                            # the image pads each beat to whole bytes, while
                            # InsertIODMA sizes the IODMA's transfer in the
                            # weights' logical bits: it would replay a short pass
                            raise ValueError(
                                f"{dma_consumer.name}: weight beats of {beat_bits} bits are "
                                "not a whole number of bytes; the weight IODMA is sized in "
                                "logical bits and would not replay the padded image"
                            )
                        init_external_tensor = weight_stream_to_memory_image(init_tensor, w_dtype)
                    else:
                        init_external_tensor = to_external_tensor(init_tensor, w_dtype)
                    # generate external weights npy files
                    os.makedirs(runtime_weights_dir, exist_ok=True)
                    np.save(runtime_weights_dir + "/" + idma_name + ".npy", init_external_tensor)
                idma_idx += 1

        mlo_weight_entries = []
        mlo_total_bytes = 0
        mlo_axilite_ips = []
        for sdp_node in model.graph.node:
            dataflow_model = ModelWrapper(getCustomOp(sdp_node).get_nodeattr("model"))
            for node in dataflow_model.graph.node:
                if node.op_type != "FINNLoop":
                    continue
                fl_inst = cast("FINNLoop", getCustomOp(node))
                if get_by_name(node.attribute, "address_offset") is None:
                    continue
                fl_code_gen_dir = fl_inst.get_nodeattr("code_gen_dir_ipgen")
                fl_body = fl_inst.get_nodeattr("body")
                for idx, lb_inp in enumerate(fl_body.graph.input):
                    consumer = fl_body.find_consumer(lb_inp.name)
                    if consumer is None or not consumer.op_type.startswith("DotProd"):
                        continue
                    dat_src = "%s/memblock_%s_id_%d.dat" % (fl_code_gen_dir, consumer.op_type, idx)
                    if not os.path.isfile(dat_src):
                        continue
                    address_offset = int(getCustomOp(consumer).get_nodeattr("address_offset"))
                    num_bytes = int(dat_file_to_numpy_array(dat_src).shape[0])
                    dat_name = "%s_memblock_%s_id_%d.dat" % (node.name, consumer.op_type, idx)
                    os.makedirs(mlo_weights_dir, exist_ok=True)
                    shutil.copy(dat_src, mlo_weights_dir + "/" + dat_name)
                    mlo_weight_entries.append(
                        {
                            "dat_file": dat_name,
                            "address_offset": address_offset,
                            "num_bytes": num_bytes,
                        }
                    )
                    if sdp_node.name not in mlo_axilite_ips:
                        mlo_axilite_ips.append(sdp_node.name)
                # full buffer size = weight regions + intermediate-frame region
                loop_address_offset = int(fl_inst.get_nodeattr("address_offset"))
                mlo_total_bytes = loop_address_offset + fl_inst.intermediate_frame_bytes()

        if len(mlo_weight_entries) > 0:
            mlo_config = {
                "total_size_bytes": int(roundup_to_integer_multiple(mlo_total_bytes, 32)),
                "weights": mlo_weight_entries,
                "address_config_ips": mlo_axilite_ips,
            }
        else:
            mlo_config = {}

        # fill in the driver template
        driver_py = pynq_driver_dir + "/driver.py"
        driver = template_driver.pynq_driver_template

        driver = driver.replace("$PLATFORM$", self.platform)
        driver = driver.replace("$INPUT_FINN_DATATYPE$", str(driver_shapes["idt"]).replace('"', ""))
        driver = driver.replace("$INPUT_SHAPE_NORMAL$", str(driver_shapes["ishape_normal"]))
        driver = driver.replace("$INPUT_SHAPE_FOLDED$", str(driver_shapes["ishape_folded"]))
        driver = driver.replace("$INPUT_SHAPE_PACKED$", str(driver_shapes["ishape_packed"]))
        driver = driver.replace(
            "$OUTPUT_FINN_DATATYPE$", str(driver_shapes["odt"]).replace('"', "")
        )
        driver = driver.replace("$OUTPUT_SHAPE_NORMAL$", str(driver_shapes["oshape_normal"]))
        driver = driver.replace("$OUTPUT_SHAPE_FOLDED$", str(driver_shapes["oshape_folded"]))
        driver = driver.replace("$OUTPUT_SHAPE_PACKED$", str(driver_shapes["oshape_packed"]))
        driver = driver.replace("$INPUT_DMA_NAME$", "%s" % str(driver_shapes["idma_names"]))
        driver = driver.replace("$OUTPUT_DMA_NAME$", "%s" % str(driver_shapes["odma_names"]))
        driver = driver.replace("$NUM_INPUTS$", str(len(driver_shapes["idma_names"])))
        driver = driver.replace("$NUM_OUTPUTS$", str(len(driver_shapes["odma_names"])))
        driver = driver.replace("$EXT_WEIGHT_NUM$", str(ext_weight_dma_cnt))
        driver = driver.replace("$EXT_WEIGHT_PASSES$", str(ext_weight_passes_dict))
        mlo_config_str = json.dumps(mlo_config, indent=4).replace("\n", "\n    ")
        driver = driver.replace("$MLO_WEIGHT_CONFIG$", mlo_config_str)

        with open(driver_py, "w") as f:
            f.write(driver)

        # add validate.py to run full top-1 test (only for suitable networks)
        validate_py = pynq_driver_dir + "/validate.py"
        validate_template = resources.join("qnn-data", "templates/driver/validate.py")
        shutil.copy(validate_template, validate_py)

        # generate weight files for runtime-writable layers

        for sdp_ind, sdp_node in enumerate(model.graph.node):
            assert sdp_node.op_type == "StreamingDataflowPartition"
            # get dataflow model
            sdp_node = getCustomOp(sdp_node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            dataflow_model = ModelWrapper(dataflow_model_filename)
            rt_layer_ind = 0
            for node in dataflow_model.graph.node:
                if node.op_type.startswith(("DotProd", "Thresholding")):
                    node_inst = getCustomOp(node)
                    is_rt_weights = node_inst.get_nodeattr("runtime_writeable_weights")
                    # external weights were rewired to a weight IODMA by InsertIODMA and
                    # are delivered from runtime_weights/<idma>.npy (see above)
                    is_ext_weights = (
                        node.op_type.startswith("DotProd")
                        and node_inst.get_nodeattr("mem_mode") == "external"
                    )
                    if is_rt_weights == 1 and not is_ext_weights:
                        fcl_w = dataflow_model.get_initializer(node.input[1])
                        os.makedirs(runtime_weights_dir, exist_ok=True)
                        w_filename = runtime_weights_dir + "/%d_%d_%s.dat" % (
                            sdp_ind,
                            rt_layer_ind,
                            node.name,
                        )
                        # the ops with runtime-writeable weights have make_weight_file
                        cast(Any, node_inst).make_weight_file(
                            fcl_w, "decoupled_runtime", w_filename
                        )
                        rt_layer_ind += 1
                elif node.op_type == "StreamingDataflowPartition":
                    warnings.warn(
                        """Nested StreamingDataflowPartition are not supported
                    """
                    )
                else:
                    continue

        return (model, False)
