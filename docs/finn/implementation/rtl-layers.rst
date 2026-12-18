.. _rtl_layers:

*************************************
Implementing RTL Variants
*************************************

This guide explains how to implement RTL backend variants for FINN hardware layers.

Overview
========

RTL variants instantiate kernels of the kernel library (``finnlib``), whose RTL
sources live in its ``rtl/<group>/`` directories (groups ``linalg``, ``nonlin``,
``arith``, ``infra``, ``shape``). Every kernel FINN instantiates on its own offers a
*canonical AXI top* there: a SystemVerilog module with typed parameters and ports
named by their role (``ap_clk``, ``ap_rst_n``, ``s_axis_<name>_*``,
``m_axis_<name>_*``, ``s_axilite_*``, ``m_axi_<name>_*``). An RTL variant states
which top it uses, with which generics and how its ports map to the node's
interfaces; FINN generates the wrapper from that.

**Location**: ``src/finn/custom_op/fpgadataflow/rtl/<layer>_rtl.py``

**Inherits from**: Base layer + ``RTLBackend``

Generated Verilog Wrapper
=========================

Vivado IP Integrator references a module by a Verilog (``.v``) top, while the
library's kernels are written in SystemVerilog (``.sv``). ``RTLBackend.generate_hdl()``
therefore renders two files per node from the layer's ``get_wrapper_spec()``
(``src/finn/util/rtl_wrapper.py``):

1. ``<top>.v`` - the Verilog top with FINN's interface names (``in<i>_V_*``,
   ``out<i>_V_*``, ...) and the ``X_INTERFACE_*`` attributes the block design needs
2. ``<top>_core.sv`` - its SystemVerilog core, which instantiates the library's
   canonical top with the generics as SystemVerilog literals and pads the streams
   to whole bytes

The sources of the kernel itself come from the library: ``get_rtl_file_list()``
asks the library's reader (``rtl/abc_reader.py``, through ``src/finn/util/finnlib.py``)
for the kernel's ordered source list, its dependencies first, as declared in the
kernel's ``.abc`` file.

Example: LayerNorm_rtl
=======================

**RTL layer implementation**: ``src/finn/custom_op/fpgadataflow/rtl/layernorm_rtl.py``

- Inherits from ``LayerNorm`` + ``RTLBackend``
- ``get_wrapper_spec()`` returns the kernel ``nonlin/layernorm_axi``, its generics
  (``N``, ``SIMD``, ``NUM_RSQRT_REFINEMENTS``) and the port map
  (``in0_V`` to ``s_axis_input``, ``out0_V`` to ``m_axis_output``)
- ``generate_hdl()``, ``get_rtl_file_list()`` and ``code_generation_ipi()`` of
  ``RTLBackend`` render the wrapper, list the library's sources of
  ``nonlin/layernorm_axi`` (``layernorm.sv``, ``accuf.sv``, ...) with the wrapper,
  and instantiate it in the block design

**Reference implementation**: See ``src/finn/custom_op/fpgadataflow/rtl/layernorm_rtl.py`` for complete example.

Required Methods
================

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Method
     - Purpose
   * - ``get_wrapper_spec(model, fpgapart, clk)``
     - State the library kernel, its generics and the port map of the wrapper
   * - ``generate_hdl(model, fpgapart, clk)``
     - Generate the Verilog wrapper (``RTLBackend`` renders ``get_wrapper_spec()``)
   * - ``get_rtl_file_list(abspath)``
     - Return list of all HDL files (the library's sources + the wrapper; ``RTLBackend`` default)
   * - ``code_generation_ipi()``
     - Generate Vivado IPI TCL commands (add_files + create_bd_cell; ``RTLBackend`` default)

A layer with HDL of its own, not a kernel of the library, overrides the last three
instead of ``get_wrapper_spec()``.

Module Constraints
==================

A layer may need implementation constraints on its HDL modules, e.g. placement
properties of particular nets. ``get_xdc_files()`` (``HWCustomOp``, default: none)
returns them as pairs (XDC file, module). The XDC file lives next to the module's
source in the library (e.g. ``rtl/nonlin/thresholding.xdc``, which the kernel's
``.abc`` file lists) and is written
relative to an instance of the module. ``CreateStitchedIP`` adds it to the
stitching project and packages it with the stitched IP, scoped to the module
(``SCOPED_TO_REF``) and for implementation only. Vivado then reads it once per
instance of the module wherever the IP is implemented: OOC place and route,
Zynq and Vitis shells, also for IPs packaged as synthesized checkpoints.
``ExportPortableRTL`` exports it to ``constraints/<module>.xdc``.

Return a file only in configurations whose hardware contains the selected objects,
and do not use ``-quiet`` in it: a constraint that matches nothing, e.g. after a
change of the HDL, then shows up as a critical warning
(``[Common 17-55] 'set_property' expects at least one object``). A module scoped
XDC in a design without the module is reported as well
(``[Designutils 20-1281] Could not find module``).

RTL Simulation
==============

RTL variants can provide rtlsim execution using XSI (Xilinx Simulator Interface). The ``execute_node()`` method dispatches based on ``exec_mode``:

- ``cppsim``: Falls back to base layer Python execution
- ``rtlsim``: Uses ``RTLBackend.execute_node()`` via XSI

Adding a New RTL Layer
======================

**Step 1: Add the kernel to the kernel library**

1. Implement the SystemVerilog module ``rtl/<group>/<kernel>.sv`` in the library
2. Add its canonical AXI top ``rtl/<group>/<kernel>_axi.sv`` (ports as described
   in the library's README)
3. Declare sources, dependencies and testbenches in ``rtl/<group>/<kernel>.abc`` and
   ``rtl/<group>/<kernel>_axi.abc``, with a testbench for each
4. To develop the kernel and its FINN backend together, point FINN at your checkout
   of the library: ``FINN_RESOURCES_FINNLIB=/path/to/checkout``; once the kernel is
   merged there, move FINN's pin of ``finnlib`` (``scripts/update-resource.py``)

**Step 2: Create RTL variant in FINN**

1. Create ``src/finn/custom_op/fpgadataflow/rtl/<layer>_rtl.py``
2. Inherit from base layer + ``RTLBackend``
3. Implement ``get_wrapper_spec()``: the kernel (``"<group>/<kernel>_axi"``), its
   generics and the port map (``Stream``, ``AxiLite``, ... of ``finn.util.rtl_wrapper``)

**Step 3: Register in FINN**

1. Add import to ``src/finn/custom_op/fpgadataflow/rtl/__init__.py``
2. Update SpecializeLayers if needed
3. Add tests in ``tests/fpgadataflow/``

See Also
========

- :doc:`customop-pattern` - CustomOp class hierarchy
- :doc:`hls-layers` - Implementing HLS variants
- :doc:`specialization-rules` - HLS vs RTL selection
- `style_sv.md <https://github.com/Xilinx/finn-hlslib/blob/finnlib/rules/style_sv.md>`_ - SystemVerilog coding conventions
- `The kernel library <https://github.com/Xilinx/finn-hlslib/tree/finnlib>`_ - HLS and RTL kernels, canonical AXI tops (``rtl/<group>/``)
