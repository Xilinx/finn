.. _command_line:

*******************
Command Line Entry
*******************

Although FINN is primarily *compiler infrastructure* that provides the capabilities
researchers can use to explore custom QNN inference, we also provide
two command line entry points for productivity and ease-of-use:

* *Simple dataflow build mode:* Best-effort dataflow build by JSON build config file to convert your ONNX model.
* *Advanced build mode:* Provide your own build script with full flexibility

.. note:: **When setting up builds using either build mode, you should keep all required data (model, config files etc.) inside the build folder and not use symlinks.**

.. warning::
  If you are using a neural network with a topology that is substantially
  different to the FINN end-to-end examples, the simple dataflow build mode below
  is likely to fail. For those cases, we recommend inspecting the intermediate
  models the builder saves after every step to find where the flow fails, and
  adding the transformations your network needs as custom build steps with
  ``inject_steps_before`` / ``inject_steps_after`` (see the
  `advanced builder settings tutorial <https://github.com/Xilinx/finn/blob/main/notebooks/advanced/4_advanced_builder_settings.ipynb>`_).
  A build script with custom steps can be run from the command line with the
  "advanced mode".


Simple dataflow build mode
--------------------------

This mode is intended for simpler networks whose topologies resemble the
FINN end-to-end examples.
It runs a fixed build flow spanning tidy-up, streamlining, HW conversion
and hardware synthesis.
It can be configured to produce different outputs, including stitched IP for
integration in Vivado IPI as well as bitfiles.

To use it, first create a folder with the necessary configuration and model files:

1. Create a new folder for the dataflow build. It's best to keep this folder
   outside the FINN repo folder for cleaner separation. Let's call this folder
   ``dataflow_build_dir``.
2. Put your ONNX model to be converted under ``dataflow_build_dir/model.onnx``.
   The filename is important and must exactly be ``model.onnx``.
3. Create a JSON file with the build configuration. It must be named ``dataflow_build_dir/dataflow_build_config.json``.
   Read more about the build configuration options on :py:mod:`finn.builder.build_dataflow_config.DataflowBuildConfig`.
   You can find an example .json file under ``src/finn/qnn-data/build_dataflow/dataflow_build_config.json``
   (in an installed FINN, under ``build_dataflow`` in the directory ``finn resources path qnn-data`` prints)
4. (Optional) create a JSON file with the specialize layers configuration. It must be named ``dataflow_build_dir/specialize_layers_config.json``
   You can find an example .json file under ``src/finn/qnn-data/build_dataflow/specialize_layers_config.json``.
5. (Optional) create a JSON file with the folding configuration. It must be named ``dataflow_build_dir/folding_config.json``.
   You can find an example .json file under ``src/finn/qnn-data/build_dataflow/folding_config.json``.
   Instead of specifying the folding configuration, you can use the `target_fps` option in the build configuration
   to control the degree of parallelization for your network.

Now you can invoke the simple dataflow build as follows, without Docker or in FINN's container:

::

  build_dataflow /path/to/model
  ./docker/run --volume /path/to/model:/path/to/model -- build_dataflow /path/to/model

Depending on the chosen output products, the dataflow build will run for a while
as it goes through the build phases:

.. code-block:: none

  Building dataflow accelerator from build_dataflow/model.onnx
  Outputs will be generated at output_tfc_w1a1_AUP-ZU3_8GB
  Build log is at output_tfc_w1a1_AUP-ZU3_8GB/build_dataflow.log
  Running step: phase_prepare_model [1/6]
  Running step: phase_optimize_model [2/6]
  Running step: phase_convert_to_hardware [3/6]
  Running step: phase_optimize_hardware [4/6]
  Running step: phase_build_hardware [5/6]
  Running step: phase_generate_outputs [6/6]


Build phases and steps
----------------------

The default build flow is organized into a small number of *phases*, each of
which groups together several fine-grained *steps* that logically belong
together. The default phases are:

* ``phase_prepare_model`` -- import the model and tidy it up
  (``step_qonnx_to_finn``, ``step_tidy_up``)
* ``phase_optimize_model`` -- streamline the model (``step_streamline``)
* ``phase_convert_to_hardware`` -- infer hardware layers, create the dataflow
  partition, specialize layers to HLS/RTL and roll up loops
  (``step_convert_to_hw``, ``step_create_dataflow_partition``,
  ``step_specialize_layers``, ``step_loop_rolling``)
* ``phase_optimize_hardware`` -- configure parallelism, apply folding, minimize
  bit widths, decompose transposes, size FIFOs and generate estimate reports
  (``step_target_fps_parallelization``, ``step_apply_folding_config``,
  ``step_minimize_bit_width``, ``step_transpose_decomposition``,
  ``step_set_fifo_depths``, ``step_generate_estimate_reports``)
* ``phase_build_hardware`` -- generate HLS C++ / RTL code and synthesize IP
  blocks (``step_hw_codegen``, ``step_hw_ipgen``)
* ``phase_generate_outputs`` -- create the requested deliverables such as
  stitched IP, RTL-sim performance measurements, bitfile, driver and deployment
  package (``step_create_stitched_ip``, ``step_measure_rtlsim_performance``,
  ``step_synthesize_bitfile``, ``step_make_driver``, ``step_deployment_package``)

You can read a brief description of what each phase does on
:py:mod:`finn.builder.build_dataflow_phases` and of each individual step on
:py:mod:`finn.builder.build_dataflow_steps`. Note that a step whose output
products are not enabled will still run, but will do nothing.

.. note::
  ``step_set_fifo_depths`` (FIFO sizing) needs synthesis and rtl simulation for
  every strategy except ``heuristic_analytical``. In an estimate-only build (only
  ``ESTIMATE_REPORTS`` requested) it is skipped for those strategies, and
  ``heuristic_analytical`` sizes the FIFOs from the operators' tree models only,
  so the estimate flow stays fast and synthesis-free either way. How the
  heuristic strategies size FIFOs is described in :ref:`fifo_sizing_heuristics`.

The fine-grained steps are still available and can be composed into a custom
``steps`` list in the build configuration for standard (non-MLO) models, mixing
phases and steps as needed. Note that models using multi-level offloading (MLO,
i.e. ``FINNLoop`` nodes) must use the phases: the orchestration that processes
loop bodies lives inside the phases, so a flat list of fine-grained steps will
not build an MLO model correctly.

.. note::
  When restricting a build with ``start_step`` / ``stop_step``, use the phase
  names (e.g. ``start_step="phase_build_hardware"``) since the build loop
  operates at the phase level. Intermediate ONNX checkpoints are still saved per
  internal step, so files like ``step_hw_ipgen.onnx`` will exist.


Generated outputs
-----------------

.. note:: **All reports mentioned below are Python dictionaries exported as JSON.**

You will find the generated outputs under the subfolder you specified in the
build configuration, which can include a variety of folders and files
depending on the chosen output products.

The following outputs will be generated regardless of which particular outputs are selected:

* ``build_dataflow.log`` is the build logfile. It holds the records of FINN's loggers and the Python warnings
  of the build, each with its level and the configured step or phase that produced it, and the output of
  tools launched through ``finn.util.launcher.run_tool(..., log_output=True)`` (such as xelab and the
  C++ rtlsim compiler). The C++ rtlsim executable writes only its ``rtlsim_xsi.stdout.log`` and
  ``rtlsim_xsi.stderr.log`` transcripts; its progress output is not copied to the console or build log.
  The console shows the step timeline, FINN's warnings and errors, and a count of Python warnings; with
  ``verbose`` it also shows the other INFO records, the tool output and each Python warning (DEBUG
  records stay in the file). Nothing redirects stdout/stderr: ``print()`` output and the logs of other
  libraries go to the console only, and ``breakpoint()`` or ``pdb`` work inside a step
* External-tool transcripts use ``<stem>.stdout.log`` and ``<stem>.stderr.log`` beside the replay
  script in the corresponding build directory. A tool failure quotes its diagnostic and names its
  transcript, preferring stderr when stdout is empty and stderr has output.
  Git utility logs and replays are stored in a separate
  ``cpp_driver_logs_*`` build directory, recorded as ``cpp_driver_log_dir`` in model metadata,
  so they are excluded from the generated C++ driver deliverable.
* ``time_per_step.json`` will report the time (in seconds) each build step took
* ``final_hw_config.json`` will contain the final (after parallelization, FIFO sizing etc) hardware configuration for the build. It is written by the FIFO sizing step, so it is not produced for estimate-only builds where FIFO sizing is skipped (see the note above)
* ``template_specialize_layers_config.json`` is an example json file that can be used to set the specialize layers config
* ``intermediate_models/`` will contain the ONNX file(s) produced after each build step
* ``debug/fifo_logs/`` will contain debug logs of each StreamingFIFO when ``debug_fifo=True`` is set in the ``DataflowBuildConfig`` (see :ref:`streaming_fifo`)

The other output products are controlled by the `generate_outputs` field in the
build configuration), and are detailed below.

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.ESTIMATE_REPORTS` produces a variety of reports to estimate resource usage and performance *without* running any synthesis. This can be useful for setting up the parallelization and other hardware configuration:

  * ``report/estimate_layer_cycles.json`` -- cycles per layer estimation from analytical model
  * ``report/estimate_layer_resources.json`` -- resources per layer estimation from analytical model
  * ``report/estimate_layer_config_alternatives.json`` -- resources per layer estimation from analytical model, including what other config alternatives would have yielded
  * ``report/estimate_network_performance.json`` -- whole-network performance estimation from analytical model
  * ``report/op_and_param_counts.json`` -- per-layer and total number of operations and parameters (independent of parallelization)

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.STITCHED_IP`: produces a stitched Vivado IP block design that can be integrated with other FPGA designs in Vivado IPI:

  * ``stitched_ip/finn_vivado_stitch_proj.xpr`` -- Vivado project (including Vivado IP Integrator block design) to generate the stitched IP
  * ``stitched_ip/ip`` -- exported Vivado IP for the stitched design
  * if the design has double-pumped nodes, the stitched IP exposes an ``ap_clk2x`` input for their double-speed clock, or derives it from ``ap_clk`` by an internal clock generator with ``clk2x_source = Clk2xSource.GENERATOR`` (see :ref:`double_pumping`)

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.RTLSIM_PERFORMANCE`: measure latency and performance for the stitched IP in RTL simulation, using XSI

  * ``report/rtlsim_performance.json`` -- accelerator throughput and latency from RTL simulation.
    MLO designs are measured in parts: each loop body's initiation interval II_body on the
    standalone body IP, giving f_clk / (L * II_body) for L iterations, and each region outside
    the loops on its own; the throughput is the minimum. It assumes that the loop controller
    keeps the body fully busy, with ideal external memory, so it is an upper bound
    (``"performance_interpretation": "upper_bound_body_fully_busy"``), and it has no latency.

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.OOC_SYNTH` runs out-of-context synthesis for the stitched IP. This is useful for getting post-synthesis resource counts and achievable clock frequency without having to produce a full bitfile with DMA engines:

  * ``report/ooc_synth_and_timing.json`` -- resources and achievable clock frequency from out-of-context synthesis

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.BITFILE` will run Vivado (for Zynq), Vitis, or Slash to insert the FINN accelerator inside a shell, with DMA engines instantiated to move data to/from main memory:

  * ``bitfile/finn-accel.(bit|xclbin|vbin)`` -- generated bitfile depending on platform
  * double-pumped designs are supported by the Zynq and Vitis flows (see :ref:`double_pumping`)
  * ``report/post_synth_resources.xml`` -- FPGA resource utilization after synthesis
  * ``report/post_route_timing.rpt`` -- post-route timing report


* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.PYNQ_DRIVER` will generate a PYNQ Python driver that can be used to interface the generated accelerator:

  * ``driver/driver.py`` -- Python driver that can be used on PYNQ on Zynq or Vitis Alveo platforms to launch the accelerator

* :py:mod:`finn.builder.build_dataflow_config.DataflowOutputType.DEPLOYMENT_PACKAGE`:

  * ``deploy/`` -- deployment package folder with a bitfile and driver, ready to be copied to target hardware platform

Verification of intermediate steps
----------------------------------

FINN dataflow builds go through many steps before the bitfile is generated,
and the flow may produce erronous models due to bugs or unsupported features.
When running new models throught this process it's a good idea to enable the
verification features of the dataflow build. In this way, FINN will use the
input you provide to run through the intermediate models, produce some output
and compare it against the expected output that you provide.

This is achieved by setting up the following members of the build configuration:

* Set ``verify_steps`` to be a list of :py:mod:`finn.builder.build_dataflow_config.VerificationStepType`
  where each element in the list indicates the output of a particular step
  that will be verified. See the documentation of the ``VerificationStepType``
  for more information.
* Set ``verify_input_npy`` to the .npy filename to use as the test input to the
  verification process. We recommend using a single input example as the
  verification execution time can be lengthy for rtlsim, especially for larger
  networks. The shape of the numpy array must match the expected shape by
  the model.
* Set ``verify_expected_output_npy`` to the .npy filename to use as the "golden"
  output that the generated outputs will be compared against. The shape of the
  numpy array must match the produced output shape of the model.

The output of the verification is twofold:

* A message like ``Verification for folded_hls_cppsim : SUCCESS`` will appear in
  the build logfile.
* The output generated by the model at each verified step will be saved as a
  .npy file under ``verification_output/`` where each file created will indicate
  the verification step and the result of the verification (FAIL/SUCCESS).

The `verification and debugging notebook <https://github.com/Xilinx/finn/blob/main/notebooks/end2end_example/bnn-pynq/tfc_end2end_verification.ipynb>`_
shows what each verification step does internally, and how to investigate further when one of them fails.

Advanced mode
--------------

In other cases, you may want to have more control over the build process to
implement your own FINN flow with a different combination of compilation steps,
applying preprocessing to the model, calling custom transformations and so on.
Execute the custom build directory's Python script as follows:

1. Create a new folder for the custom build. It's best to keep this folder
outside the FINN repo folder for cleaner separation. Let's call this folder
``custom_build_dir``.

2. Create one or more Python files under this directory that perform the build(s)
you would like when executed, for instance ``custom_build_dir/build.py`` and
``custom_build_dir/build_quick.py``.
You should also put any ONNX model(s) or other
Python modules you may want to include in your build flow in this folder (so that they get
mounted into FINN's container when you build there). Besides the data placement,
you have complete freedom on how to implement the build flow here, including
calling the steps from the simple dataflow build mode above,
making calls to FINN library functions, preprocessing and altering models, building several variants etc.
You can find a basic example of a build flow under ``src/finn/qnn-data/build_dataflow/build.py``.

You can launch the desired custom build flow from that folder, without Docker or in FINN's container, using:

::

 cd /path/to/custom_build_dir
 python <name-of-build-flow>.py
 /path/to/finn/docker/run -- python <name-of-build-flow>.py

``docker/run`` mounts the working directory into the container at
its own path and runs the command there.

If you would like to learn more about advance builder settings, please have a look at `our tutorial about this topic <https://github.com/Xilinx/finn/blob/main/notebooks/advanced/4_advanced_builder_settings.ipynb>`_.
