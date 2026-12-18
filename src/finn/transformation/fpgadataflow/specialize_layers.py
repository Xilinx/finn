# Copyright (C) 2023, Advanced Micro Devices, Inc.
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

import warnings
from onnx import NodeProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.base import Transformation
from typing import TYPE_CHECKING, cast

from finn.custom_op.fpgadataflow.hls import custom_op as hls_variants
from finn.custom_op.fpgadataflow.rtl import custom_op as rtl_variants
from finn.custom_op.fpgadataflow.rtl.dotprod_rtl import dotprod_rtl_unsupported
from finn.util.basic import DSP_VERSIONS, get_dsp_block, is_versal
from finn.util.fpgadataflow import get_hw_custom_op

#: Default of SpecializeLayers' fabric_max_bits (DataflowBuildConfig
#: fabric_dotp_max_bits): the widest w * a of automatic fabric dot products
FABRIC_MAX_BITS = 16


if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.dotprod import DotProd
    from finn.custom_op.fpgadataflow.requant import Requant


def _determine_impl_style(
    node: NodeProto, fpgapart: str, model: ModelWrapper, fabric_max_bits: int = FABRIC_MAX_BITS
) -> str:
    optype = node.op_type

    # check if there is an HLS or RTL variant or both
    hls_variant = optype + "_hls" in hls_variants.keys()
    rtl_variant = optype + "_rtl" in rtl_variants.keys()

    # check if user has specified a preferred_impl_style
    node_inst = get_hw_custom_op(node)
    impl_style = node_inst.get_nodeattr("preferred_impl_style")

    # MLO threshold set selection (in1_V) is implemented in RTL only
    if optype == "Thresholding" and node_inst.get_nodeattr("mlo_max_iter"):
        if impl_style == "hls":
            warnings.warn(
                "Thresholding_hls does not support MLO (mlo_max_iter > 0). "
                "Node %s will automatically be set to RTL variant." % node.name
            )
        return "rtl"

    # if impl_style not set, for "simple" layers always try
    # to use rtl variant if available
    if impl_style == "":
        if rtl_variant:
            if optype == "DotProd":
                # below 4 bits, LUT multipliers in HLS beat the DSPs of dotp_axi
                # (re-evaluate with a compressor-based fabric dot product)
                if _dotprod_fabric(node, fpgapart, fabric_max_bits):
                    return "rtl"
                if _dotprod_low_precision(node) or not _dotprod_rtl_possible(node, fpgapart):
                    return "hls"
                return "rtl"
            elif optype in ["ElementwiseAdd", "ElementwiseSub", "ElementwiseMul"]:
                if _elementwise_rtl_possible(node, fpgapart):
                    return "rtl"
                else:
                    return "hls"
            elif optype == "LayerNorm":
                if _layernorm_rtl_possible(node, fpgapart):
                    return "rtl"
                else:
                    return "hls"
            elif optype == "PWPolyF":
                _pwpolyf_rtl_possible(node, fpgapart)
                return "rtl"
            elif optype == "HWSoftmax":
                if _softmax_rtl_possible(node, fpgapart):
                    return "rtl"
                else:
                    return "hls"
            elif optype == "Requant":
                if _requant_rtl_possible(node, fpgapart, model):
                    return "rtl"
                else:
                    return "hls"
            return "rtl"
        # but if no rtl variant, set impl_style to hls
        elif hls_variant:
            return "hls"
        # if there is neither an rtl nor hls variant
        # throw error
        else:
            raise Exception(
                """Node {} with optype {} has no hw implementation variant)""".format(
                    node.name, optype
                )
            )

    # check if user setting can be fulfilled
    # otherwise change impl_style
    elif impl_style == "hls":
        if hls_variant:
            return "hls"
        elif rtl_variant:
            if optype == "PWPolyF":
                _pwpolyf_rtl_possible(node, fpgapart)
            warn_str = """There is no HLS variant of %s. Node %s will automatically be
                        set to RTL variant.""" % (
                node.op_type,
                node.name,
            )
            warnings.warn(warn_str)
            return "rtl"
        else:
            raise Exception(
                """Node {} with optype {} has no hw implementation variant)""".format(
                    node.name, optype
                )
            )
    elif impl_style == "rtl":
        if optype == "DotProd":
            # on the DSP cores, else on the fabric (the XNOR popcount)
            if _dotprod_rtl_possible(node, fpgapart) or _dotprod_rtl_possible(
                node, fpgapart, fabric=True
            ):
                return "rtl"
            warnings.warn(
                "%s: DotProd_rtl cannot implement this layer, falling back to DotProd_hls"
                % node.name
            )
            return "hls"
        elif optype == "PWPolyF":
            _pwpolyf_rtl_possible(node, fpgapart)
            return "rtl"
        elif optype == "LayerNorm":
            if _layernorm_rtl_possible(node, fpgapart):
                return "rtl"
            else:
                warn_str = """There is no RTL variant for %s. The node will automatically be
                        set to HLS variant. The RTL Layernorm layer currently only supports
                        float32 inputs and uses DSP58, so only versal devices supported.""" % (
                    node.name,
                )
                warnings.warn(warn_str)
                return "hls"
        elif optype == "HWSoftmax":
            if _softmax_rtl_possible(node, fpgapart):
                return "rtl"
            else:
                warn_str = """There is no RTL variant for %s. The node will automatically be
                        set to HLS variant. The RTL SoftMax layer uses DSPFP32, so only
                        versal devices are supported.""" % (
                    node.name,
                )
                warnings.warn(warn_str)
                return "hls"
        elif optype in ["ElementwiseAdd", "ElementwiseSub", "ElementwiseMul"]:
            if _elementwise_rtl_possible(node, fpgapart):
                return "rtl"
            else:
                warn_str = """There is no RTL variant for %s. The node will automatically be
                        set to HLS variant. The RTL Elementwise layers use DSP58 and require
                        Versal devices. For int/int, both operand widths and signedness must
                        match, and MUL width is limited by DSP58 capacity.""" % (
                    node.name,
                )
                warnings.warn(warn_str)
                return "hls"
        elif optype == "Requant":
            if _requant_rtl_possible(node, fpgapart, model):
                return "rtl"
            else:
                warn_str = """There is no RTL variant for %s. The node will automatically be
                        set to HLS variant. The RTL Requant layers require non-narrow
                        quantization and either integer inputs or FLOAT32 inputs on a Versal
                        device (the float requantf core uses DSPFP32), and, for integer
                        inputs, scales and biases its fixed-point datapath can hold.""" % (
                    node.name,
                )
                warnings.warn(warn_str)
                return "hls"

        if rtl_variant:
            return "rtl"
        elif hls_variant:
            warn_str = """There is no RTL variant of %s. Node %s will automatically be
                        set to HLS variant.""" % (
                node.op_type,
                node.name,
            )
            warnings.warn(warn_str)
            return "hls"
        else:
            raise Exception(
                """Node {} with optype {} has no hw implementation variant)""".format(
                    node.name, optype
                )
            )
    else:
        raise Exception(
            """Invalid value for attribute preferred_impl_style! Is currently set to: {}
            has to be set to one of the following value ("hls", "rtl")""".format(
                impl_style
            )
        )


def _dotprod_low_precision(n: NodeProto) -> bool:
    """Whether an operand of a DotProd layer is narrower than 4 bits: such layers
    default to DotProd_hls with LUT multipliers (resType lut)."""
    node_inst = get_hw_custom_op(n)
    return min(node_inst.get_input_datatype(i).bitwidth() for i in (0, 1)) < 4


def _dotprod_fabric(n: NodeProto, fpgapart: str, fabric_max_bits: int | None = None) -> bool:
    """Whether a DotProd layer takes fabric dot products automatically
    (DotProd_rtl with dotpImpl fabric, compressor trees absorbing the bit
    products): operands of w * a <= fabric_max_bits bits (FABRIC_MAX_BITS by
    default; 0 disables the automatic choice) that the fabric computes, XNOR
    popcounts counting as 1 x 1 bits. Placed and routed (sweep 2026-12-07,
    UltraScale+ and Versal, SIMD 8 and 32, PE 1 and 4): against the DSP cores,
    the fabric takes no more LUTs up to 3 x 3 bits and 1.25 to 1.47 x the LUTs
    at 4 x 4 bits, no DSPs and half the FFs; beyond 16 bits the LUTs per saved
    DSP rise to 16-79 (UltraScale+) and 70-173 (Versal, DSP58 INT8). Against
    the HLS LUT multipliers it takes 0.33 to 0.59 x the LUTs, against the HLS
    XNOR path 0.4 to 0.54 x."""
    if fabric_max_bits is None:
        fabric_max_bits = FABRIC_MAX_BITS
    node_inst = get_hw_custom_op(n)
    w = node_inst.get_input_datatype(1).bitwidth()
    a = node_inst.get_input_datatype(0).bitwidth()
    return w * a <= fabric_max_bits and _dotprod_rtl_possible(n, fpgapart, fabric=True)


def _dotprod_rtl_possible(n: NodeProto, fpgapart: str, fabric: bool = False) -> bool:
    """Whether dotp_axi supports the operands and the mem_mode of a DotProd
    layer (signed weights, no embedded weights, nonzero padding only in HLS;
    on the fabric also the XNOR popcount of BIPOLAR operands)."""
    node_inst = get_hw_custom_op(n)
    if node_inst.get_nodeattr("mem_mode") == "internal_embedded":
        return False
    return dotprod_rtl_unsupported(cast("DotProd", node_inst), fpgapart, fabric) is None


def _elementwise_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    # Checks whether RTL-based ElementwiseOp is possible.
    # Only supports float/float and int/float paths on Versal.
    # Int/int uses HLS to avoid bitwidth mismatch issues after MinimizeBitWidth.
    if not is_versal(fpgapart):
        return False

    node_inst = get_hw_custom_op(n)
    lhs_dtype = node_inst.get_input_datatype(0)
    rhs_dtype = node_inst.get_input_datatype(1)

    lhs_float = lhs_dtype == "FLOAT32"
    rhs_float = rhs_dtype == "FLOAT32"

    # Only use RTL for float/float or int/float scenarios
    # Int/int defaults to HLS to avoid bitwidth mismatch after MinimizeBitWidth
    if not lhs_float and not rhs_float:
        return False

    # Float inputs must be FLOAT32 (not FLOAT16 etc.)
    if lhs_float and lhs_dtype != "FLOAT32":
        return False
    if rhs_float and rhs_dtype != "FLOAT32":
        return False

    lhs_style = node_inst.get_nodeattr("lhs_style")
    rhs_style = node_inst.get_nodeattr("rhs_style")

    # Both const makes no sense for streaming
    if lhs_style == "const" and rhs_style == "const":
        return False

    # Check shape constraints for input/const mode
    lhs_shape = node_inst.get_nodeattr("lhs_shape")
    out_shape = node_inst.get_nodeattr("out_shape")
    if lhs_style == "input" and list(lhs_shape) != list(out_shape):
        return False

    # Broadcasting check for const side
    if rhs_style == "const":
        rhs_shape = node_inst.get_nodeattr("rhs_shape")
        if len(rhs_shape) != len(out_shape) and len(rhs_shape) != len(out_shape) - 1:
            for dim_c, dim_o in zip(rhs_shape, out_shape[-len(rhs_shape) :]):
                if dim_c != 1 and dim_c != dim_o:
                    return False

    return True


def _layernorm_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    # Checks whether RTL-based Layernorm is supported
    # Currently, we only support float32 inputs and versal fabric
    if not is_versal(fpgapart):
        return False
    node_inst = get_hw_custom_op(n)
    idt = node_inst.get_input_datatype(0)
    if idt != "FLOAT32":
        return False
    else:
        return True


def _pwpolyf_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    # PWPolyF uses the Versal DSPFP32 primitive.
    if not is_versal(fpgapart):
        raise Exception(
            "PWPolyF node %s cannot be specialized for FPGA part %s. "
            "PWPolyF_rtl uses the Versal DSPFP32 primitive and is only supported "
            "on Versal devices." % (n.name, fpgapart)
        )
    return True


def _softmax_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    # Checks whether RTL-based SoftMax is supported.
    # The RTL softmax core uses DSPFP32, so only Versal devices are supported.
    return is_versal(fpgapart)


def _requant_rtl_possible(n: NodeProto, fpgapart: str, model: ModelWrapper) -> bool:
    # Checks whether RTL-based Requant is supported
    # RTL Requant requires full range (narrow=0) and either:
    # - Integer input   -> integer requant.sv path, if its fixed-point datapath
    #                      holds every scale and bias (as decompose_params checks), or
    # - FLOAT32 input    -> requantf.sv path (DSPFP32, Versal only)
    node_inst = cast("Requant", get_hw_custom_op(n))
    idt = node_inst.get_input_datatype(0)
    narrow = node_inst.get_nodeattr("narrow")
    if narrow != 0:
        return False
    if idt.is_integer():
        # parameters streamed per loop iteration (MLO) are not known here
        if any(i and model.get_initializer(i) is None for i in n.input[1:]):
            return True
        try:
            node_inst.decompose_params(
                node_inst.get_scale(model),
                node_inst.get_bias(model),
                DSP_VERSIONS[get_dsp_block(fpgapart)],
            )
        except ValueError as error:
            warnings.warn(f"{error} Requant_rtl cannot hold it, using Requant_hls.")
            return False
        return True
    if idt == "FLOAT32":
        return is_versal(fpgapart)  # requantf.sv path (DSPFP32 -> Versal only)
    return False


class SpecializeLayers(Transformation):
    """Specialize all layers to either HLS or RTL variants"""

    def __init__(self, fpgapart: str, fabric_max_bits: int = FABRIC_MAX_BITS) -> None:
        """fabric_max_bits: the widest operand product w * a of DotProd layers
        that the automatic choice puts on fabric dot products (0: none);
        a layer's preferred_impl_style takes precedence."""
        super().__init__()
        self.fpgapart = fpgapart
        self.fabric_max_bits = fabric_max_bits

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        graph = model.graph
        node_ind = 0
        graph_modified = False
        for node in graph.node:
            # Skip nodes that are not hw layers
            if not node.domain == "finn.custom_op.fpgadataflow":
                continue
            # For shuffle nodes the specialisation happens after
            # the ShuffleDecomposition transformation with a
            # dedicated InferInnerOuterShuffle transformation
            if node.op_type == "Shuffle":
                continue
            node_ind += 1
            impl_style = _determine_impl_style(node, self.fpgapart, model, self.fabric_max_bits)
            # the automatic choice also picks the fabric dot products, an
            # explicit RTL choice where only the fabric can compute the layer
            fabric = False
            if node.op_type == "DotProd" and impl_style == "rtl":
                if get_hw_custom_op(node).get_nodeattr("preferred_impl_style") == "":
                    fabric = _dotprod_fabric(node, self.fpgapart, self.fabric_max_bits)
                else:
                    fabric = not _dotprod_rtl_possible(node, self.fpgapart)
            optype = node.op_type + "_" + impl_style

            new_node = helper.make_node(
                optype,
                node.input,
                node.output,
                domain="finn.custom_op.fpgadataflow." + impl_style,
            )
            # add all attributes
            for attribute in node.attribute:
                if attribute.name != "preferred_impl_style":
                    new_node.attribute.append(attribute)
            # layers whose arithmetic depends on the DSP generation record it here,
            # where the target part is known (e.g. Requant_rtl's operand widths)
            new_inst = get_hw_custom_op(new_node)
            if "dsp_block" in new_inst.get_nodeattr_types():
                new_inst.set_nodeattr("dsp_block", get_dsp_block(self.fpgapart))
            if optype == "DotProd_hls" and _dotprod_low_precision(new_node):
                new_inst.set_nodeattr("resType", "lut")
            if optype == "DotProd_rtl" and fabric:
                new_inst.set_nodeattr("dotpImpl", "fabric")
            graph.node.insert(node_ind, new_node)
            # remove old nodes
            graph.node.remove(node)
            graph_modified = True
        return (model, graph_modified)
