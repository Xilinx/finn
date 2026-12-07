.. _folding_factors:

*************************************
Folding Factor Constraints
*************************************

This page documents the divisibility constraints for PE and SIMD folding parameters for each FINN hardware layer.

Overview
========

Folding parameters (PE and SIMD) control the degree of parallelism for each hardware layer. These parameters must satisfy specific divisibility constraints based on the layer's dimensions.

**Common parameters:**

- **PE**: Processing Elements - controls output parallelism
- **SIMD**: Single Instruction Multiple Data - controls input parallelism

**Constraint notation:**

- ``%`` denotes the modulo operator (must divide evenly)
- ``K``: dot product length of a fully-connected layer (input features)
- ``MH``: output channels (output features); ``C``: input channels; ``G``: groups
- ``KH``, ``KW``: kernel height/width; ``OW``: output width

Constraint Table
================

.. list-table:: Folding factor constraints
   :header-rows: 1
   :widths: 30 20 50

   * - **Layer**
     - **Parameters**
     - **Constraints**
   * - Addstreams (deprecated, use ElementwiseBinary)
     - PE
     - inp_channels % PE == 0
   * - ChannelwiseOp (deprecated, use ElementwiseBinary)
     - PE
     - channels % PE == 0
   * - DotProd
     - PE & SIMD
     - see :ref:`dotprod_folding` below
   * - DuplicateStreams
     - PE
     - channels % PE == 0
   * - ElementwiseBinary
     - PE
     - last_dim % PE == 0
   * - StreamingEltwise (deprecated, use ElementwiseBinary)
     - PE
     - inp_channels % PE == 0
   * - Globalaccpool
     - PE
     - channels % PE == 0
   * - HWTopK
     - PE
     - Labels % PE == 0
   * - Pool
     - PE
     - inp_channels % PE == 0
   * - PWPolyF
     - PE
     - NumChannels % PE == 0
   * - Thresholding
     - PE
     - MH % PE == 0
   * - Upsampler
     - SIMD
     - inp_channels % SIMD == 0

.. _dotprod_folding:

DotProd
=======

The constraints of a ``DotProd`` layer (see :ref:`dotprod`) depend on its kind.
``get_config_errors()`` of the layer lists the violated ones, and
``verify_node()`` reports them.

.. list-table:: DotProd folding constraints
   :header-rows: 1
   :widths: 30 70

   * - **Layer kind**
     - **Constraints**
   * - Fully connected (``Kind = fc``)
     - K % SIMD == 0 & MH % PE == 0
   * - Dense and grouped convolution (``Kind = conv``)
     - (C/G) % SIMD == 0 & (MH/G) % PE == 0
   * - Dense convolution with several kernel positions per beat (window)
     - G == 1 & SIMD == KH * g * C with KW % g == 0 & MH % PE == 0
   * - Depthwise convolution (``Group == IFMChannels == OFMChannels``)
     - C % PE == 0 & (SIMD == 1 or SIMD == KH * g with KW % g == 0)
   * - Transposed convolution (``Kind = deconv``)
     - C % SIMD == 0 & MH % PE == 0

A dense convolution with SIMD beyond its input channels, and a depthwise one
with SIMD > 1, take KH x g kernel positions per beat (the window backend): a dot
product completes every KW/g beats. Grouped convolutions with G > 1 are bounded
by the channels of a group.

The RTL backend (``DotProd_rtl``) adds:

- ``TH`` (tiling): TH vectors share a weight tile; dense layers only (fully
  connected and dense or grouped convolutions, not depthwise, transposed or
  window layers, not ``mem_mode = dynamic``). TH divides the number of input
  vectors (the product of ``numInputVectors``) of a fully-connected layer and
  OW of a convolution.
- ``Lanes`` (pixel lanes): depthwise convolutions only, Lanes divides OW.
- ``pumpedCompute``: SIMD > 1 and TH == 1.

The HLS backend (``DotProd_hls``) has neither tiling nor pixel lanes. On both
backends, ``pumpedMemory`` needs ``mem_mode = internal_decoupled``, and an XNOR
popcount (BIPOLAR inputs and weights) takes neither padding nor transposed
convolutions.

Pool and Thresholding layers fold independently of a preceding ``DotProd``: the
pooling layer contains its own input generation, and the thresholds are a layer
of their own.

Usage
=====

These constraints are enforced by the ``SetFolding`` transformation and must be satisfied when manually configuring folding parameters via the folding config JSON file.

``SetFolding`` folds a dense ``DotProd`` by raising SIMD first, while SIMD times
the weight bit width stays within ``mvau_wwidth_max`` (a builder option, 36 by
default), including the window SIMDs of a dense convolution, then PE. A
depthwise ``DotProd`` raises PE, then SIMD (kernel positions per beat), then the
pixel lanes of the RTL backend. Every step keeps the folding legal.

See Also
========

- :ref:`nw_prep` - Network preparation and folding configuration
- :ref:`dotprod` - The DotProd layer
- :py:mod:`finn.transformation.fpgadataflow.set_folding.SetFolding` - Automatic folding transformation
