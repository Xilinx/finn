.. _getting_started:

***************
Getting Started
***************

.. note::

   **This page is a temporary placeholder.** The Getting Started guide is being
   rewritten for FINN's new installation and will replace this page soon. Until then,
   the install and run sections give the commands only, without explanation.
   ``docker/README.md`` in the repository describes the container and every variable,
   and ``finn doctor`` reports what FINN finds on your machine.

FINN is a Python package for Linux (Python 3.12 or later). It uses the AMD tools
(Vivado, Vitis HLS and Vitis) that your shell has set up, and does not install them.
Without them, FINN still transforms and estimates models and generates code.

Install FINN
============

Install FINN with uv
********************

::

  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv venv --python 3.12 finn-env
  source finn-env/bin/activate
  uv pip install --torch-backend cpu "finn[brevitas] @ git+https://github.com/Xilinx/finn.git@dev"

Install from a checkout
***********************

For the notebooks and the tests. The checkout requires uv 0.10.0::

  curl -LsSf https://astral.sh/uv/0.10.0/install.sh | sh
  git clone -b dev https://github.com/Xilinx/finn.git
  cd finn
  uv sync
  source .venv/bin/activate

Install FINN's container
************************

Requires Docker usable without ``sudo``::

  git clone -b dev https://github.com/Xilinx/finn.git
  cd finn
  ./docker/run -- finn doctor

``./docker/run`` alone starts a shell in the container. ``docker/README.md`` describes
its options and variables, and how ``run-docker.sh`` maps to it.

Set up the AMD tools
********************

Before starting FINN or ``docker/run``, source a release's ``settings64.sh``, and set a
licence if your parts need one::

  source /tools/Xilinx/2025.2/Vivado/settings64.sh
  export XILINXD_LICENSE_FILE=2100@licence-server

``finn doctor`` reports what FINN finds. ``finn doctor --require-tools`` fails unless
the AMD tools are usable.

Running FINN
============

::

  build_dataflow /path/to/model
  ./docker/run -v /path/to/model:/path/to/model -- build_dataflow /path/to/model
  jupyter lab notebooks          # in a checkout
  ./docker/run --notebook        # in the container

See :ref:`command_line` for the build modes. For Alveo builds, add ``--runtime xrt`` to
``docker/run``, or source XRT's ``setup.sh`` without Docker.

Where FINN keeps files
**********************

* ``FINN_BUILD_DIR``: build output, ``/tmp/finn_build_<uid>`` by default.
* ``FINN_HOME``: downloaded resources and the simulator binding, ``~/.finn`` by default.
* ``NUM_DEFAULT_WORKERS``: processes for parallel work, 1 by default (4 in the container).

``docker/README.md`` lists every variable.

Board setup
***********

The board setup and hardware sections below are carried over from the previous guide.
To run accelerators on a board, follow :ref:`getting_started:PYNQ board first-time setup`,
:ref:`getting_started:Vitis-based Alveo first-time setup` or
:ref:`getting_started:Slash-based Alveo first-time setup`.

Supported FPGA Hardware
=======================
**Vivado IPI support for any Xilinx FPGA:** FINN generates a Vivado IP Integrator (IPI) design from the neural network with AXI stream (FIFO) in-out interfaces, which can be integrated onto any Xilinx-AMD FPGA as part of a larger system. It’s up to you to take the FINN-generated accelerator (what we call “stitched IP” in the tutorials), wire it up to your FPGA design and send/receive neural network data to/from the accelerator.

**Shell-integrated accelerator + driver:** For quick deployment, we target boards supported by  `PYNQ <http://www.pynq.io/>`_ . For these platforms, we can build a full bitfile including DMAs to move data into and out of the FINN-generated accelerator, as well as a Python driver to launch the accelerator. We support the AUP-ZU3, Kria SOM, Ultra96, ZCU102 and ZCU104 boards, as well as UltraScale+-based Alveo datacenter accelerator cards.

Retired boards (Pynq-Z1/Pynq-Z2)
********************************
The Zynq-7000 based Pynq-Z1 and Pynq-Z2 boards were retired from official support with the move to Vivado 2024.2. The AUP-ZU3 (a Zynq UltraScale+ board from the AMD University Program) is the recommended supported replacement for academic use.

These boards are no longer officially supported and have been removed from our CI and testing, so we make no guarantees about them. That said, the build flow itself is unchanged and Vivado 2024.2 still supports the ``xc7z020`` part, so you can re-enable them at your own decision by removing them from the ``retired_pynq_boards`` set in ``src/finn/util/basic.py``. The board entries in ``pynq_part_map``, ``pynq_native_port_width`` and ``util/platforms.py`` are kept in place. Supply the retired board files in a local assembled tree selected by ``FINN_BOARD_FILES_PATH``, or declare them as a pinned ``vivado-boards`` resource in a package's ``resources.toml`` (see "Your own resources" in ``docker/README.md``).

PYNQ board first-time setup
****************************
We use *host* to refer to the PC running FINN, which will build the accelerator+driver and package it up, and *target* to refer to the PYNQ board. To be able to access the target from the host, you'll need to set up SSH public key authentication:

Start on the target side:

1. Note down the IP address of your PYNQ board. This IP address must be accessible from the host.
2. Ensure the ``bitstring`` package is installed: ``sudo pip3 install bitstring``

Continue on the host side (replace the ``<PYNQ_IP>`` and ``<PYNQ_USERNAME>`` with the IP address and username of your board from the first step):

1. Without Docker, use your own ``~/.ssh``. For the container, create the ``ssh_keys`` directory where you cloned finn (``mkdir ssh_keys``), which the container mounts as its ``~/.ssh``
2. Go into that directory (e.g. ``cd ~/.ssh`` or ``cd /path/to/finn/ssh_keys``)
3. Run ``ssh-keygen`` to create a key pair e.g. ``id_rsa`` private and ``id_rsa.pub`` public key
4. Run ``ssh-copy-id -i id_rsa.pub <PYNQ_USERNAME>@<PYNQ_IP>`` to install the keys on the remote system
5. Test that you can ``ssh <PYNQ_USERNAME>@<PYNQ_IP>`` without having to enter the password. Pass the ``-v`` flag to the ssh command if it doesn't work to help you debug.


Vitis-based Alveo first-time setup
**********************************
The Vitis toolchain targets UltraScale and UltraScale+-based Alveo cards, such as the U250. We use *host* to refer to the PC running FINN, which will build the accelerator+driver and package it up, and *target* to refer to the PC where the Alveo card is installed. These two can be the same PC, or connected over the network -- FINN includes some utilities to make it easier to test on remote PCs too. Prior to first usage, you need to set up both the host and the target in the following manner:

On the target side:

1. Install Xilinx XRT.
2. Install the Vitis platform files for Alveo and set up the ``PLATFORM_REPO_PATHS`` environment variable to point to your installation, for instance ``/opt/xilinx/platforms``.
3. Create a conda environment named *finn-pynq-alveo* by following this guide `to set up PYNQ for Alveo <https://pynq.readthedocs.io/en/latest/getting_started/alveo_getting_started.html>`_. It's best to follow the recommended environment.yml (set of package versions) in this guide.
4. Activate the environment with `conda activate finn-pynq-alveo` and install the bitstring package with ``pip install bitstring``.
5. Done! You should now be able to e.g. ``import pynq`` in Python scripts.



On the host side:

1. Install Vitis 2024.2 or later and source its ``settings64.sh``, which sets ``XILINX_VITIS``.
2. Without Docker, install Xilinx XRT on the host and source its ``setup.sh``; FINN's container gets its pinned XRT userspace with ``./docker/run --runtime xrt`` instead.
3. Install the Vitis platform files for Alveo and set up the ``PLATFORM_REPO_PATHS`` environment variable to point to your installation. *This must be the same path as the target's platform files (target step 2)*
4. `Set up public key authentication <https://www.digitalocean.com/community/tutorials/how-to-configure-ssh-key-based-authentication-on-a-linux-server>`_. Without Docker, the key in your ``~/.ssh`` serves; for the container, copy your private key to the ``finn/ssh_keys`` folder on the host to get password-less deployment and remote execution.
5. Done!

Slash-based Alveo first-time setup
***********************************
The Slash toolchain targets Versal-based Alveo cards such as the V80 using the ``slashkit``
linker. We use *host* to refer to the PC running FINN, which will
build the accelerator and package it up, and *target* to refer to the PC where the V80
card is installed. These two can be the same PC, or connected over the network.

Prior to first usage, you need to build the Slash packages from source and set up both
the host and the target. Please refer to the `Slash GitHub repository
<https://github.com/Xilinx/slash>`_ for instructions on how to build all Slash packages,
including the ``slashkit`` linker package.

On the target side:

1. Install all Slash runtime packages as described in the `Slash GitHub repository
   <https://github.com/Xilinx/slash>`_.
2. Done!

On the host side:

1. Build the ``slashkit`` Debian package from the `Slash GitHub repository
   <https://github.com/Xilinx/slash>`_ and copy it to a location accessible on the host.
2. Without Docker, install the Slash packages on the host. For the container, supply
   the packages named by ``docker/runtimes/slash.env`` and
   ``docker/runtimes/slashkit.env`` under ``docker/packages/``, and select them with
   ``./docker/run --runtime xrt,slash,slashkit``, which builds that image.
3. `Set up public key authentication <https://www.digitalocean.com/community/tutorials/how-to-configure-ssh-key-based-authentication-on-a-linux-server>`_.
   Without Docker, the key in your ``~/.ssh`` serves; for the container, copy your private key
   to the ``finn/ssh_keys`` folder on the host to get password-less deployment and
   remote execution.
4. Done!

Hardware recommendations
========================

We recommend running the FINN compiler on a system with sufficiently
strong hardware:

* **RAM.** Depending on your target FPGA platform, your system must have sufficient RAM to be
  able to run Vivado/Vitis synthesis for that part. See `this page <https://www.xilinx.com/products/design-tools/vivado/vivado-ml.html#memory>`_
  for more information. For targeting Zynq and Zynq UltraScale+ parts, at least 8 GB is recommended. Larger parts may require up to 16 GB.
  For targeting Alveo parts with Vitis or Slash, at least 64 GB RAM is recommended.

* **CPU.** FINN can parallelize HLS synthesis and several other operations for different
  layers, so using a multi-core CPU is recommended. However, this should be balanced
  against the memory usage as a high degree of parallelization will require more
  memory. See ``NUM_DEFAULT_WORKERS`` in `Where FINN keeps files`_ for more on
  how to control the degree of parallelization.

* **Storage.** While going through the build steps, FINN will generate many files as part of
  the process. For larger networks, you may need 10s of GB of space for the temporary
  files generated during the build.
  By default, these generated files will be placed under ``/tmp/finn_build_<uid>``.
  You can override this location by using the ``FINN_BUILD_DIR`` environment
  variable.
  Mapping the generated file dir to a fast SSD will result in quicker builds.
