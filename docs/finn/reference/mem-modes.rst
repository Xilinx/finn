.. _mem_mode:

*************************************
Memory Modes
*************************************

FINN supports multiple memory modes for layers that store parameters (weights, thresholds, lookup tables). The ``mem_mode`` attribute controls how parameter values are accessed during execution, which has direct influence on the resulting circuit.

**Layers with mem_mode attribute:**

.. list-table:: Supported mem_mode values by layer and backend
   :header-rows: 1
   :widths: 40 20 40

   * - **Layer**
     - **Backend**
     - **Supported mem_mode values**
   * - DotProd
     - HLS
     - internal_embedded, internal_decoupled, external, dynamic
   * - DotProd
     - RTL
     - internal_decoupled, external, dynamic, external_mem
   * - Thresholding
     - HLS, RTL
     - internal_embedded (fixed, no attribute)
   * - ElementwiseBinary (for constant operands)
     - HLS
     - internal_embedded, internal_decoupled
   * - ElementwiseBinary (for constant operands)
     - RTL
     - internal_decoupled
   * - Lookup
     - HLS
     - internal_embedded, internal_decoupled

This page uses the dot-product layer (DotProd, see :ref:`dotprod`) as the primary example, but the same principles apply to other layers with the ``mem_mode`` attribute.

Memory Mode Overview
====================

The ``mem_mode`` attribute determines how parameters (weights, thresholds, lookup tables) are stored and accessed:

**internal_embedded**
    Parameters are embedded directly into the hardware module as constants. They become part of the synthesized circuit and cannot be changed at runtime. This results in a simpler design but can lead to longer synthesis times and less control over memory resource usage. (DotProd: HLS backend only)

**internal_decoupled**
    Parameters are stored in separate memory blocks and streamed to the compute unit via a dedicated weight streamer. The memory and compute logic are decoupled, allowing better control over memory primitives (LUTRAM, BRAM, URAM) and enabling runtime weight updates via AXI-Lite interface.

**external**
    Parameters are streamed from an external source at runtime, through an additional input stream of the layer. The parameter memory is not included in the IP block. (DotProd only)

**dynamic**
    The weights are a second activation input of the layer, e.g. the matrix multiplication of two activations in an attention block. A loader stores the incoming matrix and replays it for the dot products. (DotProd, fully-connected layers only)

**external_mem**
    The layer fetches its weights from external memory (DDR or HBM) over an AXI-MM port. This is the mode of the dot-product layers in the loop body of a multi-layer offload (see :doc:`/components/mlo`). (DotProd RTL backend only)

Supported Memory Modes
======================

- **internal_embedded** (formerly "const" mode)
- **internal_decoupled** (formerly "decoupled" mode, default)
- **external**
- **dynamic**
- **external_mem**

The following diagram shows for each memory mode where the weights of the dot-product layer live and how they reach its kernel. Every layer takes its activations on ``in0_V`` and emits on ``out0_V``. In all modes but internal_embedded, the kernel takes its weights as a stream on ``in1_V``, fed by a weight server of the kernel library (``finnlib``; ``memstream``, ``dynamic_load``, ``fetch_weights``) in a block-design hierarchy named after the node, or directly from outside the layer (external).

.. image:: ../img/mem_mode.*
   :width: 100%
   :align: center
   :alt: The five memory modes of the DotProd layer

internal_embedded Mode
======================

In *internal_embedded* mode, the weights are "baked in" to the HLS code of the layer (``DotProd_hls``). During IP block generation, the weight values are written into a ``params.h`` file as an array of constant-initialized weight tiles and synthesized together with the code.

**Implementation**: the kernel object ``finn::Dotp`` of the library (``hls/linalg/dotp.hpp``; dense or depthwise lanes) with the weights as an argument of its ``execute()``.

**Architecture**: The resulting IP block has only the data input and output streams. FIFOs inserted between the layers connect to these streams.

**Advantages:**

- Smaller resource footprint
- Easier to debug layer in cppsim since no additional components

**Disadvantages:**

- Can lead to very long HLS synthesis times for certain weight array shapes
- Less control over weight memory FPGA primitives, Vivado HLS doesn't always make the best resource allocation decisions

internal_decoupled Mode
=======================

In *internal_decoupled* mode, the dot-product kernel has an additional input on which it receives the weights as a stream. A weight streamer next to the kernel reads the weights from its memory and feeds this input.

**Implementation**: ``finn::Dotp`` of the library with streamed weights (``DotProd_hls``) or its ``dotprod`` composition (``rtl/linalg/dotprod.sv``, ``DotProd_rtl``), combined with the library's weight streamer ``memstream`` (``rtl/infra/memstream.sv``).

**Architecture**: The layer becomes a block-design hierarchy named after the node, holding the kernel and the weight streamer (wrapper ``<node name>_memstream_wrapper.v``). The weights are stored in a ``memblock.dat`` file in the order of the weight stream (see :py:mod:`finn.util.weight_layout`) and initialize the weight memory. From the outside, the hierarchy has only the data input and output streams, behaving the same as internal_embedded mode. With ``runtime_writeable_weights = 1``, it also has an AXI-lite interface through which the weights can be read and written at runtime.

**Advantages:**

- Better control over the used memory primitives (see the ``ram_style`` attribute)
- Potentially faster HLS synthesis time since weight array shape is no longer part of HLS synthesis
- The weight memory can run on a doubled clock (``pumpedMemory``, see :ref:`double_pumping`)

**Disadvantages:**

- Slightly higher resource footprint due to the additional weight streamer

external Mode
=============

In *external* mode, the weight stream input of the layer becomes an input of the stitched IP. The weights must be streamed in from outside the accelerator for every inference, e.g. by a weight IODMA, which ``InsertIODMA`` adds for these layers in the Zynq and Vitis flows.

dynamic Mode
============

In *dynamic* mode, the weight matrix is computed by the network itself and arrives on the second input of the layer. ``InferDotProd`` uses this mode for the MatMul of two integer activations. The layer takes one matrix per group of ``numInputVectors[-1]`` input vectors, e.g. per batch and attention head, stores it in a loader (``dynamic_load`` of the library) and replays it for the dot products.

external_mem Mode
=================

In *external_mem* mode (``DotProd_rtl`` only), the ``fetch_weights`` unit of the library reads the weights from external memory over an AXI-MM interface, which the stitched IP exposes as ``m_axi_weights_id_<i>``. The image of the weights in external memory is written into ``memblock.dat``. Loop rolling for multi-layer offload sets this mode for the dot-product layers of the loop body, which then fetch the weights of the current iteration (see :doc:`/components/mlo`).

ram_style Attribute
===================

The ``ram_style`` attribute works in conjunction with ``mem_mode`` to control which FPGA memory primitive is used for parameter storage in ``internal_decoupled`` mode.

Supported Values
----------------

**For weights (DotProd_hls, DotProd_rtl):**

- ``auto`` - Let Vivado decide (default)
- ``block`` - Use BRAM
- ``distributed`` - Use LUTRAM
- ``ultra`` - Use UltraRAM (URAM), requires ``runtime_writeable_weights=1`` on non-Versal devices

Thresholding Memory Control
---------------------------

**Thresholding_hls** and **Thresholding_rtl** use a different mechanism than ``ram_style``. Their binary search keeps one threshold memory per PE and search stage, stage ``s`` holding ``NumChannels/PE * 2^s`` thresholds. Runtime-writeable thresholds (``runtime_writeable_weights=1``) are written into these memories through AXI-lite in the same address layout for both. Depth triggers select the memory primitive by this depth:

- ``depth_trigger_bram`` - Memory depth threshold for using BRAM (default: 512)
- ``depth_trigger_uram`` - Memory depth threshold for using URAM (default: 0)

**Selection logic** (a trigger of 0 is disabled):

- If ``depth >= depth_trigger_uram``: Use URAM
- Else if ``depth >= depth_trigger_bram``: Use BRAM
- Else, with ``depth_trigger_bram`` set: Use LUTs (LUTRAM, or LUT logic for constant thresholds)
- With both triggers 0, the tools decide. Vivado maps every stage memory from a depth of about 64 to its own BRAM, however little of it is used, so that BRAM use can exceed the threshold data several times.

The default of 512 places only memories into BRAM that fill at least half of a BRAM18 (for thresholds of up to 18 bits). Thresholding_hls cannot use URAM, which HLS cannot initialize, and rejects a ``depth_trigger_uram``. Set the triggers via the folding configuration to override it:

.. code-block:: json

    {
        "Thresholding_rtl_0": {
            "PE": 16,
            "depth_trigger_bram": 128,
            "depth_trigger_uram": 4096
        }
    }

Setting mem_mode and ram_style
===============================

The ``mem_mode`` and ``ram_style`` attributes can be set via the folding configuration JSON file. Note that layer names include the backend suffix (``_hls`` or ``_rtl``) after specialization:

.. code-block:: json

    {
        "DotProd_hls_0": {
            "PE": 16,
            "SIMD": 8,
            "mem_mode": "internal_decoupled",
            "ram_style": "block"
        }
    }

**Defaults:**

- ``mem_mode``: ``internal_decoupled``
- ``ram_style``: ``auto`` (for DotProd)

For more information about the network preparation flow and folding configuration, see :ref:`nw_prep`.

See Also
========

- :ref:`nw_prep` - Network preparation and configuration
- :ref:`dotprod` - The DotProd layer
- :py:mod:`finn.custom_op.fpgadataflow.dotprod` - DotProd layer
- :py:mod:`finn.util.weight_layout` - Layout of the served weights
