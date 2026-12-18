.. _dotprod:

************************************************
DotProd: Matrix-Vector Products and Convolutions
************************************************

``DotProd`` is the hardware layer for all dot products in FINN. One layer type
implements:

* fully-connected layers (MatMul), with leading dimensions such as batch, heads
  or sequence as ``numInputVectors`` input vectors,
* dense convolutions, 1D and 2D, with stride, dilation and padding,
* grouped convolutions, and depthwise convolutions (``Group == IFMChannels ==
  OFMChannels``),
* transposed convolutions (ConvTranspose with group 1),
* XNOR popcounts of BIPOLAR activations and weights (binarized networks),
* matrix multiplications of two activations (``mem_mode = dynamic``, e.g. in
  attention).

The padding and the sliding window of a convolution are part of the layer:
FINN no longer lowers convolutions into separate padding, window generation and
matrix-vector layers.

The layer is defined in :py:mod:`finn.custom_op.fpgadataflow.dotprod`, with the
backends :py:mod:`finn.custom_op.fpgadataflow.hls.dotprod_hls` (``DotProd_hls``)
and :py:mod:`finn.custom_op.fpgadataflow.rtl.dotprod_rtl` (``DotProd_rtl``).

Inference
=========

:py:mod:`finn.transformation.fpgadataflow.infer_dotprod.InferDotProd` (also
available as ``InferDotProd`` in
:py:mod:`finn.transformation.fpgadataflow.convert_to_hw_layers`) replaces every
dot-product layer that :py:mod:`finn.util.dotp_match` recognizes by a DotProd
with PE = SIMD = 1: MatMul, Conv (dense, grouped, depthwise, 1D and 2D, with
dilation and padding, also ``auto_pad``), ConvTranspose, their XNOR-popcount
forms (``XnorPopcountMatMul``, ``XnorPopcountConv``) and FINN's ``Im2Col`` +
``MatMul``.

* The operands must be integers. A product of two BIPOLAR operands is converted
  with ``ConvertBipolarToXnorPopcount`` first. XNOR popcounts with padding and
  transposed XNOR popcounts are left alone.
* Convolutions in NCHW get ``Transpose`` nodes to and from the channels-last
  DotProd, which streamlining moves and cancels.
* A MatMul of two integer activations, ``(*lead, N, K) x (*lead, K, MH)``,
  becomes a DotProd with dynamic weights, one matrix per lead index.

The builder runs ``InferDotProd`` in ``step_streamline``, after
``ConvertBipolarToXnorPopcount`` and ``Streamline``, so that the transposes it
inserts cancel in the same step. ``step_convert_to_hw`` runs it again as a
catch-all for dot-product layers a custom streamlining step left behind.

Activations are separate layers
-------------------------------

The output of a DotProd is the accumulator of its dot products
(``outputDataType``, minimized to the range of the actual weights). A DotProd
never includes an activation: a following ``MultiThreshold`` becomes a
``Thresholding`` layer (``InferThresholdingLayer``), or a ``Requant`` layer for
wide outputs (``InferRequantLayer``), which is folded independently of the
DotProd.

With BIPOLAR inputs and BIPOLAR weights, the dot product is the XNOR popcount:
the number of matching positions, an unsigned value in [0, K] for the dot
product length K. Both operands may arrive in their BINARY encoding {0, 1}.

Attributes and weights
======================

The attributes rebuild the layer geometry, the folding and the datatypes:

.. list-table:: DotProd attributes
   :header-rows: 1
   :widths: 30 70

   * - **Attribute**
     - **Meaning**
   * - ``Kind``
     - ``fc`` (MatMul), ``conv`` (Conv, incl. grouped and depthwise) or ``deconv`` (ConvTranspose)
   * - ``IFMChannels``, ``OFMChannels``
     - input channels C (for ``fc`` the dot product length K) and output channels MH
   * - ``numInputVectors``
     - leading dimensions of the input, each a frame of its own
   * - ``IFMDim``, ``KernelSize``, ``Stride``, ``Dilation``, ``Padding``, ``Group``
     - convolution geometry with 1 (W) or 2 (H, W) spatial dimensions as in ONNX; ``Padding`` as ONNX pads
   * - ``PadValue``
     - value of the padding elements (default 0)
   * - ``OFMDim``
     - output size of a transposed convolution (``deconv`` only)
   * - ``PE``, ``SIMD``
     - folding: output channels per beat and products per dot product and beat
   * - ``inputDataType``, ``weightDataType``, ``outputDataType``
     - operand types and the accumulator type
   * - ``mem_mode``, ``ram_style``, ``runtime_writeable_weights``
     - weight source and memory, see :ref:`mem_mode`
   * - ``pumpedMemory``
     - weight memory on the doubled clock, see :ref:`double_pumping`
   * - ``TH``, ``Lanes``, ``pumpedCompute``, ``dsp_block``
     - ``DotProd_rtl`` only: tiling, pixel lanes, pumped compute and the DSP generation (set by ``SpecializeLayers``)
   * - ``addMultiImpl``
     - ``DotProd_rtl`` only: ``compressor`` (default) or ``tree``, the fabric additions of the lane-sliced core
   * - ``resType``
     - ``DotProd_hls`` only: ``auto``, ``lut`` or ``dsp`` for the multiplications

Tensors are channels-last: the input is ``(*numInputVectors, K)`` for a
fully-connected layer and ``(*numInputVectors, [H,] W, C)`` for a convolution.
The weights keep the layout of the ONNX operator they come from: ``(K, MH)``
for MatMul, ``(MH, C/G, [KH,] KW)`` for Conv and ``(C, MH, [KH,] KW)`` for
ConvTranspose.

:py:mod:`finn.util.dotp_lowering` turns them into the *logical weight matrix*
of the dot products: ``W[MH, K]`` for dense and grouped layers, ``W[C, K]`` for
depthwise layers and ``W[P, MH, K]`` for transposed convolutions with P stride
phases. Column k is the k-th activation of a dot product in arrival order, for
convolutions the im2col order ``(kh, kw, c)``. :py:mod:`finn.util.weight_layout`
serves this matrix: it cuts it into tiles of PE x SIMD weights, ordered so that
a dot product accumulates SF = K/SIMD tiles, and derives every weight file
(``params.h``, ``memblock.dat``, the external memory image, the runtime weight
files) and every weight server from the same layout.

Composition
===========

Both backends compose the layer from the same chain of stages, kernels of the
kernel library (``finnlib``). Each stage is present only if the layer needs it:

.. code-block:: text

    [crop] -> [pad] -> input_gen | window | column buffers -> dot products -> [reorder] -> [crop]

.. list-table:: Stages of a DotProd layer
   :header-rows: 1
   :widths: 22 33 45

   * - **Stage**
     - **HLS (``hls/``)**
     - **RTL (``rtl/``)**
   * - input crop, pad
     - ``finn::Crop``, ``finn::Pad``
     - ``crop``, ``pad``
   * - activation read
     - ``finn::InputGen``, or ``finn::Window`` or the column buffers of the generated top with several kernel positions per beat
     - ``input_gen`` (with banks for pixel lanes), or ``window`` or ``colbuf_window``
   * - dot products
     - ``finn::Dotp`` (dense or depthwise lanes)
     - ``dotp_axi`` on DSP48E1, DSP48E2 or DSP58
   * - output reorder
     - ``finn::InputGen``
     - ``input_gen``
   * - output crop
     - ``finn::Crop``
     - ``crop``

``DotProd_hls`` generates a dataflow function of the library's HLS kernels.
``DotProd_rtl`` instantiates the SystemVerilog composition
``rtl/linalg/dotprod.sv``, whose parameters are all derived from the
lowering.

* **Input crop and pad**: the pad stage adds the padding of a convolution (with
  ``PadValue``); the input crop removes rows and columns that a transposed
  convolution with leading pads beyond its kernel does not need.
* **Read nest**: ``input_gen`` (``rtl/shape/input_gen.sv``,
  ``hls/shape/input_gen.hpp``) keeps the padded feature map in a circular buffer and emits
  its elements in the order of a perfect loop nest. Each level has an iteration
  count and an address coefficient; a coefficient of 0 replays the same data,
  e.g. the input window for every group of PE output channels. The buffer depth
  that keeps the generator stall-free is derived from the nest and mirrored in
  :py:mod:`finn.util.input_gen` for the resource and FIFO models. A dot product
  ends (``last``) with the joint completion of its innermost levels.
* **Dot products**: the kernels accumulate the beats of a dot product until
  ``last`` and emit PE results per beat. Each beat takes a weight tile of PE x
  SIMD weights (for a depthwise layer, SIMD kernel taps of PE channels).
* **Output reorder and crop**: an output ``input_gen`` brings results into NHWC
  order where the dot products do not emit them in that order (tiling, pixel
  lanes, the stride phases of a transposed convolution); the output crop trims a
  transposed convolution to its ONNX output size.

The read nests, outermost level first (SF = K/SIMD or C/SIMD input folds, NF =
MH/PE output folds, CF channel folds of the input stream):

.. list-table:: Read nests of input_gen
   :header-rows: 1
   :widths: 30 70

   * - **Layer**
     - **Nest**
   * - fully connected
     - ``{NF, SF}``: the SF beats of a vector are replayed for every output fold
   * - dense and grouped convolution
     - ``{OH, OW, G, NF/G, KH, KW, CF/G}``: one window per output pixel, replayed for each output fold of its group
   * - depthwise convolution
     - ``{OH, OW, CF, KH, KW}`` over elements of PE channels (CF = C/PE)
   * - transposed convolution
     - ``{QH, QW, SH*SW*NF, taps_h, taps_w, SF}``: every input window of about K/S taps per axis is replayed for all stride phases and output folds

Kinds
=====

Fully connected
---------------

A MatMul with static weights ``(K, MH)``; every leading dimension of the input
(batch, heads, sequence, pixels) is an input vector of its own. ``RemoveCNVtoFCFlatten``
absorbs the flattening ``Reshape`` (and a preceding ``Transpose``) between the
convolutional and the fully-connected part of a network into the weights of the
first fully-connected DotProd.

Convolutions
------------

Dense, grouped and depthwise convolutions with 1 or 2 spatial dimensions,
stride, dilation and asymmetric padding. A grouped convolution is dense per
group: each group reads its own C/G channels for its MH/G output channels, so
the weights have no block-diagonal zeros. Only G = C = MH is depthwise, with PE
channel lanes. A channel multiplier (C/G = 1, MH/G > 1) is per-group dense.

Transposed convolutions
-----------------------

A transposed convolution (ConvTranspose, group 1) is computed with the stride
phases innermost: each input window is replayed for the SH x SW phases, and the
dot product of a phase uses the slice of the kernel that falls onto its output
pixels. This takes S² fewer products than a convolution over a pixel-padded
input. The weights are laid out phase by phase at compile time, the output
reorder brings the phase blocks into rows, and the output crop cuts the
requested output size (``OFMDim``, covering ``output_padding``).

Folding
=======

PE (output channels per beat) and SIMD (products per dot product and beat) are
set by :py:mod:`finn.transformation.fpgadataflow.set_folding.SetFolding` or by the
folding configuration, e.g.:

.. code-block:: json

    {
        "DotProd_rtl_0": {
            "PE": 8,
            "SIMD": 16
        }
    }

The legal values depend on the kind, see :ref:`dotprod_folding`.
``get_config_errors()`` lists the reasons why a folding cannot be built.
``SetFolding`` raises SIMD of a dense layer first (as long as SIMD times the
weight bit width stays within ``mvau_wwidth_max``), then PE; for a depthwise
layer it raises PE, then SIMD, then the pixel lanes. Its target becomes the
layer's ``cycleBudget`` (see below).

Several kernel positions per beat (window)
------------------------------------------

SIMD of a dense convolution is normally bounded by its input channels. Beyond
them, or for a SIMD that does not divide them, and for a depthwise convolution
with SIMD > 1, a *window* replaces the read nest (:py:mod:`finn.util.window`).
It keeps the rows of the kernel in line buffers and serves KH x g kernel
columns per beat. A dot product completes every S = (kernel columns)/g beats,
each window is replayed for the NF output folds, and the weight columns follow
the order of the window (``Window.weight_order``).

- Dense convolutions (G = 1) without dilation take the channel folds of a pixel
  as adjacent columns of E channels: the window sees a feature map C/E times as
  wide, with KW and SW counted in columns, which keeps the im2col order of the
  elements. The candidates are the E dividing C and the g dividing KW * C/E for
  which KH * g * E is a multiple of SIMD; a width split cuts a beat into
  KH * g * E / SIMD dot-product beats. The input stream carries E channels per
  beat.
- Each candidate is served by the window core (``window`` of the kernel
  library, ``finn::Window`` in HLS), which holds the window in tap
  registers, or by *column buffers* (``colbuf_window``; the same algorithm in
  the generated HLS top), which write each column of KH taps once into g LUTRAM
  buffers and read it NF times. The buffers are as deep as a LUTRAM column
  anyway (32 entries), at most a band ahead, so that the input runs ahead of a
  band start. Column buffers are preferred from S >= 4 beats (S = 3 if no
  rotation of the buffers is needed), the window core below.
- The dot products take the same cycles for every candidate, the input does
  not: wider columns take fewer input beats, deeper buffers wait less. The plan
  takes the cheapest candidate (smallest beat, then the preferred server, then
  the most channels E) whose cycles stay within the dot products' or the
  layer's ``cycleBudget``, whichever is larger; if none does, the fewest
  cycles. ``SetFolding`` sets the budget to its target, so that a layer with
  headroom stays small and a bottleneck runs at the rate of its dot products;
  without a budget (0, e.g. a folding config without it) the layer gets its
  fewest cycles. ``windowImpl`` (``"auto"``, ``"window"``, ``"colbuf"``)
  restricts the servers.
- Dilated dense convolutions take whole pixels of C channels (SIMD = KH * g * C
  with a width split), depthwise ones serve SIMD = KH * g taps of PE channels; a
  depthwise window layer of ``DotProd_rtl`` also serves pixel lanes.

Tiling (TH, RTL)
----------------

With ``TH > 1``, TH input vectors (fully connected) or TH adjacent output pixels
(convolutions) share each weight tile: the read nest gets the TH vectors
innermost, the weight stream carries each tile once per TH vectors, and an output
reorder ``{TH, NF}`` restores the order of the results. Tiling reduces the
weight bandwidth and memory reads by TH; it applies to dense layers without the
window backend and not to ``mem_mode = dynamic``. TH must divide the number of
input vectors or the output width.

Pixel lanes (Lanes, RTL)
------------------------

With ``Lanes > 1``, a depthwise ``DotProd_rtl`` computes ``Lanes`` adjacent
output pixels per beat. ``input_gen`` serves the taps of all lanes in one beat
from interleaved memory banks (:py:mod:`finn.util.taps`), and the DSP slices of
``dotp_axi`` pack the activations of the lanes side by side in their wide
operand while broadcasting the channel weight. An output reorder serializes the
lanes. ``Lanes`` must divide the output width. Together with PE (channels per
beat), it raises the throughput of depthwise layers beyond one output pixel per
cycle.

Memory modes and pumping
========================

The weights are embedded in the HLS code (``internal_embedded``, ``DotProd_hls``
only), stored in a memory streamer next to the kernel (``internal_decoupled``,
the default, optionally runtime-writeable over AXI-lite), streamed in from
outside the accelerator (``external``), taken from a second activation input
(``dynamic``, fully-connected layers only) or fetched from external memory over
AXI-MM (``external_mem``, ``DotProd_rtl`` only, used by multi-layer offload).
See :ref:`mem_mode`.

``pumpedCompute`` (``DotProd_rtl``, SIMD > 1, TH = 1) runs the dot products on
the doubled clock ``ap_clk2x``, half of the SIMD elements per cycle;
``pumpedMemory`` runs the weight memory of ``internal_decoupled`` on
``ap_clk2x`` with half-width lines. See :ref:`double_pumping`.

The lane-sliced core of ``DotProd_rtl`` sums the lane parts of its DSP slices
over SIMD in the fabric. ``addMultiImpl = "compressor"`` (the default, on all
fabric families) builds these additions as compressor trees
(``rtl/arith/add_multi_comp.vhdl``), ``"tree"`` as binary adder trees.
The compressor trees read their schedules during elaboration from a project
cache that ``PrepareIP`` writes (``WriteCompressorCache``,
:py:mod:`finn.util.compressor_sched`); a configuration missing from the cache is
computed during elaboration, more slowly, with a warning. The HDL names the
cache by its absolute path, as it does the ``.dat`` files of the weight
memories, so a packaged IP is not relocatable. Node and stitched-IP rtlsim
replace the compressor trees by a plain sum of the same latency and width
(``compressorSim = "behavioral"``, the default), which simulates much faster and
skips the schedules; ``compressorSim = "netlist"`` simulates the trees as
synthesized. Synthesis always takes the trees.

Backend selection
=================

``SpecializeLayers`` chooses ``DotProd_rtl`` where ``dotp_axi`` can compute the
layer on the DSP slices of the part: signed integer weights and integer
activations within the DSP datapath, and streamed weights. Without a
``preferred_impl_style``, layers with operands of w * a <= 16 bits and XNOR
popcounts take ``DotProd_rtl`` with fabric dot products (``dotpImpl =
"fabric"``, below); wider layers take the DSP slices if both operands have at
least 4 bits, else ``DotProd_hls`` with ``resType = "lut"``. Otherwise, e.g.
for unsigned weights or ``internal_embedded``, it chooses ``DotProd_hls`` as
well.

The bound of 16 bits is a default, not a boundary: the fabric trades up to
about 1.5 x the LUTs of the DSP path for all of its DSPs at 4 x 4 bits and
more LUTs per saved DSP beyond. ``DataflowBuildConfig.fabric_dotp_max_bits``
(``SpecializeLayers(fpgapart, fabric_max_bits)``) sets it per build: raise it
where DSPs are scarce, lower it where LUTs are, 0 disables the automatic
fabric choice. Per layer, ``preferred_impl_style`` in the
``specialize_layers_config_file`` overrides the automatic choice, and
``dotpImpl`` in the folding config selects the fabric or the DSP slices of a
``DotProd_rtl`` layer.
With ``preferred_impl_style = "rtl"``, ``DotProd_rtl`` takes operands from 2
bits on the DSP slices unless ``dotpImpl`` says otherwise; a request that
cannot be fulfilled falls back to HLS with a warning. See
:ref:`specialization_rules`.

**Fabric dot products.** With ``dotpImpl = "fabric"``, ``dotp_axi``
instantiates ``compress_dotp`` (``rtl/arith/compress_dotp.vhdl``) instead of the DSP
cores: one compressor tree per output sums the bit products of all SIMD
multiplications, computing each bit product inside the full-adder LUT of its
first stage (radix-4 Booth partial products instead for signed x signed
operands with weights of 6 bits or more; for an XNOR popcount the XNOR of the
two BIPOLAR bits), and accumulates until ``last``. The
sign correction is not added per beat: the accumulator restarts from it, the
correction of the K products of a dot product. The schedules are computed by
``finn.util.compressor_dotp`` and read by the VHDL elaboration from the
project cache (``WriteCompressorCache``, an index of its own beside the
``add_multi`` one); ``compressorSim`` selects behavioral multiplications or
the trees in rtlsim. The trees are fully pipelined on every family: a register
follows every compression stage, and the latency is the schedule's stage count.
Neither tiling (TH > 1) nor ``pumpedCompute`` is supported
on the fabric. Placed and routed, the fabric takes no more LUTs than the DSP
cores up to 3 x 3 bits and 1.25 to 1.4 x at 4 x 4 bits, without DSPs and with
half the FFs; it takes 0.33 to 0.55 x the LUTs of the HLS LUT multipliers and
0.4 to 0.5 x those of the HLS XNOR path.

The HLS backend has neither tiling nor pixel lanes, the RTL backend has no
embedded weights.

Performance and resource models
===============================

``get_exp_cycles()`` is the FIFO sizing tree model of the composition
(``fifo_sizing/tree_models/dotprod.py``) over one inference, plus the weight
fetch of ``external_mem``. The resource estimates cost the memories of the
composition (weight memory, read-nest buffer or banks, window line buffers,
reorder), the DSPs from the core selection of ``dotp_axi`` (RTL) and the LUTs
from fitted models.

See Also
========

- :ref:`folding_factors` - Folding factor constraints
- :ref:`mem_mode` - Weight memory modes
- :ref:`specialization_rules` - HLS vs RTL selection
- :ref:`double_pumping` - Pumped compute and memory
- :py:mod:`finn.custom_op.fpgadataflow.dotprod` - DotProd layer
- :py:mod:`finn.util.dotp_lowering` - Lowering of dot-product layers to loop nests
- :py:mod:`finn.util.weight_layout` - Layout of the served weights
- `rtl/linalg <https://github.com/Xilinx/finn-hlslib/tree/finnlib/rtl/linalg>`_ and `hls/linalg <https://github.com/Xilinx/finn-hlslib/tree/finnlib/hls/linalg>`_ of the kernel library - implementation source code
