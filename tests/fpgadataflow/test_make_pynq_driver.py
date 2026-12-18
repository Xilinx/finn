# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import ast
import importlib.util
import numpy as np
import os
import sys
import types
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.util.basic import (
    gen_finn_dt_tensor,
    qonnx_make_model,
    roundup_to_integer_multiple,
)

from finn import resources
from finn.transformation.fpgadataflow.create_dataflow_partition import (
    CreateDataflowPartition,
)
from finn.transformation.fpgadataflow.floorplan import Floorplan
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.insert_iodma import InsertIODMA
from finn.transformation.fpgadataflow.make_driver import MakePYNQDriver
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.basic import robust_rmtree
from finn.util.data_packing import npy_to_rtlsim_input


def _make_dotprod(inp, outp, wname, mem_mode):
    return helper.make_node(
        "DotProd_hls",
        [inp, wname],
        [outp],
        domain="finn.custom_op.fpgadataflow.hls",
        backend="fpgadataflow",
        Kind="fc",
        IFMChannels=8,
        OFMChannels=8,
        SIMD=2,
        PE=2,
        inputDataType="INT8",
        weightDataType="INT2",
        outputDataType="INT8",
        mem_mode=mem_mode,
        runtime_writeable_weights=1,
    )


def _make_two_dotprod_model():
    """Two runtime-writable DotProds, the first with on-chip, the second with external weights."""
    nodes = [
        _make_dotprod("inp", "mid", "w0", "internal_decoupled"),
        _make_dotprod("mid", "outp", "w1", "external"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="driver_graph",
        inputs=[helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 8])],
        outputs=[helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 8])],
        value_info=[helper.make_tensor_value_info("mid", TensorProto.FLOAT, [1, 8])],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="driver-model"))
    for tensor in ["inp", "mid", "outp"]:
        model.set_tensor_datatype(tensor, DataType["INT8"])
    for wname in ["w0", "w1"]:
        model.set_tensor_datatype(wname, DataType["INT2"])
        model.set_initializer(wname, gen_finn_dt_tensor(DataType["INT2"], (8, 8)))
    return model


@pytest.mark.fpgadataflow
def test_make_pynq_driver_external_runtime_writeable_weights():
    # the flow of MakePYNQProject up to the partitioning, without IP generation
    model = _make_two_dotprod_model()
    model = model.transform(InferDataLayouts())
    for trn in [InsertIODMA(32), InsertDWC(), Floorplan(), CreateDataflowPartition()]:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())

    # MakeZYNQProject names the partition instances; the node names suffice here
    for node in model.graph.node:
        getCustomOp(node).set_nodeattr("instance_name", node.name)

    # before the fix, reading the (moved) initializer of the external DotProd crashed here
    model = model.transform(MakePYNQDriver("pynq-iodma"))
    driver_dir = model.get_metadata_prop("pynq_driver_dir")
    rt_dir = os.path.join(driver_dir, "weights", "runtime_weights")
    files = sorted(os.listdir(rt_dir))

    # the decoupled DotProd gets its AXI-lite .dat file, the external one only the .npy
    # of its weight IODMA
    dat_files = [f for f in files if f.endswith(".dat")]
    npy_files = [f for f in files if f.endswith(".npy")]
    assert len(dat_files) == 1, files
    assert "DotProd" in dat_files[0] and dat_files[0].split("_")[1] == "0", dat_files
    assert len(npy_files) == 1, files
    assert npy_files[0][: -len(".npy")] in [n.name for n in model.graph.node]
    robust_rmtree(driver_dir)


def _external_weight_driver_image(pe, simd, wdt, impl, w=None, idt="INT8"):
    """Build a DotProd with external weights w (by default an 8x8 matrix of
    random wdt weights), run the passes of PYNQBuild that need no tools and
    then MakePYNQDriver. Returns the image written for the weight IODMA, the
    simulation stimulus of the weight stream (DotProd.execute_rtlsim) and the
    width of its beats in bits. An XNOR popcount (BIPOLAR idt and wdt) gets
    its weight tensor in the BINARY encoding of ConvertBipolarToXnorPopcount."""
    w_dtype = DataType[wdt]
    xnor = idt == wdt == "BIPOLAR"
    if w is None:
        rng = np.random.default_rng(pe * 10 + simd)
        lo, hi = (0, 1) if xnor else (w_dtype.min(), w_dtype.max())
        w = rng.integers(lo, hi + 1, (8, 8)).astype(np.float32)
    mw, mh = w.shape
    node = helper.make_node(
        "DotProd_" + impl,
        ["inp", "w"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow." + impl,
        backend="fpgadataflow",
        Kind="fc",
        IFMChannels=mw,
        OFMChannels=mh,
        SIMD=simd,
        PE=pe,
        inputDataType=idt,
        weightDataType=wdt,
        outputDataType="INT32",
        mem_mode="external",
    )
    graph = helper.make_graph(
        nodes=[node],
        name="external_weights",
        inputs=[helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, mw])],
        outputs=[helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, mh])],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="driver-model"))
    model.set_tensor_datatype("inp", DataType["BINARY" if xnor else idt])
    model.set_tensor_datatype("outp", DataType["INT32"])
    model.set_tensor_datatype("w", DataType["BINARY"] if xnor else w_dtype)
    model.set_initializer("w", w)

    inst = getCustomOp(model.graph.node[0])
    width = inst.get_kernel_instream_width(1)
    stimulus = npy_to_rtlsim_input(inst.get_weight_stream(w), w_dtype, width)

    model = _make_driver(model)
    driver_dir = model.get_metadata_prop("pynq_driver_dir")
    rt_dir = os.path.join(driver_dir, "weights", "runtime_weights")
    (npy_file,) = [f for f in os.listdir(rt_dir) if f.endswith(".npy")]
    image = np.load(os.path.join(rt_dir, npy_file))
    robust_rmtree(driver_dir)
    return image, stimulus, width, _weight_iodma_pass_bytes(model)


def _weight_iodma_pass_bytes(model: ModelWrapper) -> int:
    """The bytes the weight IODMA (burst mode wrap) of the partitioned model
    reads per pass, NumBytes of its kernel: the whole words of its AXI-MM
    interface in its transfer."""
    (dma,) = [
        getCustomOp(body.graph.node[0])
        for body in (ModelWrapper(getCustomOp(n).get_nodeattr("model")) for n in model.graph.node)
        if body.graph.node[0].op_type == "IODMA_hls"
        and getCustomOp(body.graph.node[0]).get_nodeattr("burstMode") == "wrap"
    ]
    num_bits = int(np.prod(dma.get_normal_input_shape())) * dma.get_input_datatype().bitwidth()
    word_bits = dma.get_nodeattr("intfWidth")
    assert num_bits % word_bits == 0, "the IODMA moves whole words"
    return num_bits // 8


def _make_driver(model: ModelWrapper) -> ModelWrapper:
    """Run the passes of PYNQBuild that need no tools, then MakePYNQDriver;
    returns the partitioned model, the driver directory in its metadata
    property pynq_driver_dir."""
    # shallow FIFOs too, so that a FIFO sits between the weight IODMA and the DotProd
    part = "xczu7ev-ffvc1156-2-e"
    model = model.transform(InferDataLayouts())
    for trn in [
        InsertIODMA(64),
        InsertDWC(),
        SpecializeLayers(part),
        Floorplan(),
        CreateDataflowPartition(),
    ]:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())
    for node in model.graph.node:
        sdp = getCustomOp(node)
        body = ModelWrapper(sdp.get_nodeattr("model"))
        body = body.transform(InsertFIFO(create_shallow_fifos=True))
        body = body.transform(SpecializeLayers(part))
        body = body.transform(GiveUniqueNodeNames(node.name + "_"))
        body.save(sdp.get_nodeattr("model"))
        sdp.set_nodeattr("instance_name", node.name)
    return model.transform(MakePYNQDriver("pynq-iodma"))


def _assert_image_is_stream(image, stimulus, width, dma_bytes):
    """Read the image as the weight IODMA delivers it (each beat padded to
    whole bytes, the lowest address first, the first byte in the least
    significant bits) and compare it with the stimulus: one pass of the
    stream, which the IODMA replays, reading dma_bytes per pass."""
    assert image.dtype == np.uint8 and image.ndim == 1
    # the IODMA replays exactly the image the driver allocates and fills
    assert dma_bytes == len(image)
    stride = roundup_to_integer_multiple(width, 8) // 8
    assert len(image) % stride == 0
    words = [
        int.from_bytes(image[i : i + stride].tobytes(), "little")
        for i in range(0, len(image), stride)
    ]
    assert len(stimulus) % len(words) == 0
    passes = len(stimulus) // len(words)
    assert [hex(x) for x in words * passes] == [hex(x) for x in stimulus]


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
@pytest.mark.parametrize("wdt", ["INT2", "INT3", "INT4", "INT5"])
@pytest.mark.parametrize("pe,simd", [(1, 1), (2, 1), (1, 4), (2, 2), (4, 1), (4, 2), (4, 4)])
def test_make_pynq_driver_external_weight_image_is_weight_stream(pe, simd, wdt, impl):
    """The image the driver writes for the weight IODMA of a DotProd with
    external weights, read from memory as the IODMA delivers it (each beat
    padded to whole bytes, the lowest address first, the first byte in the
    least significant bits), holds the words the DotProd receives in
    simulation: npy_to_rtlsim_input of get_weight_stream. The IODMA reads the
    whole image per pass, also for beats that are not whole bytes (e.g. 2, 12
    or 20 bits)."""
    image, stimulus, width, dma_bytes = _external_weight_driver_image(pe, simd, wdt, impl)
    _assert_image_is_stream(image, stimulus, width, dma_bytes)


@pytest.mark.fpgadataflow
def test_make_pynq_driver_external_weight_image_keeps_uint64():
    """UINT64 weights above the int64 range keep all their bits in the image."""
    w = np.tile(np.array([0, 1, 2**63, 3 * 2**62], dtype=np.float32), (4, 1))
    image, stimulus, width, dma_bytes = _external_weight_driver_image(1, 1, "UINT64", "hls", w)
    _assert_image_is_stream(image, stimulus, width, dma_bytes)
    assert {3 * 2**62, 2**63} <= set(stimulus)


def _load_driver_base(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The driver template's base module, with stand-ins for the board-only pynq."""
    pynq = types.ModuleType("pynq")
    pynq.Overlay = object  # type: ignore[attr-defined]
    pynq.allocate = None  # type: ignore[attr-defined]
    ps = types.ModuleType("pynq.ps")
    ps.Clocks = None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynq", pynq)
    monkeypatch.setitem(sys.modules, "pynq.ps", ps)
    path = resources.join("qnn-data", "templates/driver/driver_base.py")
    spec = importlib.util.spec_from_file_location("finn_driver_base", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("hw_ext_weights", [0, 2])
def test_driver_missing_weight_dir_with_external_weights(monkeypatch, tmp_path, hw_ext_weights):
    """Without its weight directory, a driver whose accelerator reads external
    weights must fail on loading instead of waiting for the weight streams."""
    driver_base = _load_driver_base(monkeypatch)
    overlay = types.SimpleNamespace(
        runtime_weight_dir=str(tmp_path / "runtime_weights"),
        _io_shape_dict={"number_of_external_weights": hw_ext_weights},
        ip_dict={},
    )
    if hw_ext_weights:
        with pytest.raises(AssertionError, match="external weight tensors"):
            driver_base.FINNExampleOverlay.load_external_weights(overlay)
    else:
        driver_base.FINNExampleOverlay.load_external_weights(overlay)
        assert overlay.external_weights == []


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("th", [1, 2])
def test_make_pynq_driver_external_weight_passes(th):
    """The driver replays the weight image as often per inference as the
    DotProd reads its weights: once per tile of TH output pixels, not once
    per output pixel (a 3x3 convolution of a 4x4 map, 2x2 output pixels)."""
    node = helper.make_node(
        "DotProd_rtl",
        ["inp", "w"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        Kind="conv",
        IFMChannels=4,
        OFMChannels=4,
        IFMDim=[4, 4],
        KernelSize=[3, 3],
        SIMD=2,
        PE=2,
        TH=th,
        inputDataType="INT8",
        weightDataType="INT4",
        outputDataType="INT32",
        mem_mode="external",
    )
    graph = helper.make_graph(
        nodes=[node],
        name="external_weights_conv",
        inputs=[helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4, 4, 4])],
        outputs=[helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 2, 2, 4])],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="driver-model"))
    model.set_tensor_datatype("inp", DataType["INT8"])
    model.set_tensor_datatype("outp", DataType["INT32"])
    model.set_tensor_datatype("w", DataType["INT4"])
    model.set_initializer("w", gen_finn_dt_tensor(DataType["INT4"], (4, 4, 3, 3)))
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_config_errors() == []
    assert inst.get_weight_passes() == 4 // th

    driver_dir = _make_driver(model).get_metadata_prop("pynq_driver_dir")
    with open(os.path.join(driver_dir, "driver.py")) as f:
        driver = f.read()
    robust_rmtree(driver_dir)
    line = next(ln for ln in driver.splitlines() if '"external_weights_passes"' in ln)
    passes = list(ast.literal_eval(line.split(":", 1)[1].strip().rstrip(",")).values())
    assert passes == [4 // th]


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
@pytest.mark.parametrize("pe,simd", [(2, 4), (4, 4)])
def test_make_pynq_driver_external_weight_image_xnor(pe, simd, impl):
    """An XNOR popcount streams its weights as BIPOLAR (+-1, one bit each)
    while its weight tensor holds them in the BINARY encoding: the driver packs
    the image in the datatype of the stream, as the layer reads it."""
    image, stimulus, width, dma_bytes = _external_weight_driver_image(
        pe, simd, "BIPOLAR", impl, idt="BIPOLAR"
    )
    _assert_image_is_stream(image, stimulus, width, dma_bytes)
