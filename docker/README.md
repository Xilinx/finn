# FINN environments

FINN is a Python package that reads AMD's environment. Natively, a venv holds FINN
and its locked dependencies, and the shell that starts it has sourced a release's
`settings64.sh`. The container is the same thing on a known Ubuntu: an image of
FINN's locked dependencies, started like a shell that sourced `settings64.sh`. It
serves deployment, a reproducible distro, agent sandboxes and CI; it is not the only
way to run FINN.

FINN uses uv 0.10.0, Python 3.12 and one committed `uv.lock`; native development,
the image, documentation and CI install from the dependency groups in
`pyproject.toml`.

## Native use

Install the system prerequisites (`sudo ./scripts/install-system-deps.sh`), then:

```bash
source /tools/Xilinx/2025.2/Vivado/settings64.sh   # or the site's Vivado module
uv sync                      # the locked environment in .venv
source .venv/bin/activate    # or prefix commands with `uv run`
finn doctor                  # what FINN finds, and what it can run here
./scripts/quicktest-local.sh
```

uv checks its own version against `pyproject.toml` (`required-version`) and
picks Python 3.12 from `.python-version`. Resources are fetched, and the XSim
binding (`finn_xsi`) is built for the sourced Vivado, the first time FINN needs them;
`finn resources fetch --all` fetches every declared resource ahead of use
offline, and `python -m finn.xsi.setup` prebuilds the binding.

FINN reads the AMD tools' own environment, as a release's `settings64.sh` or a
site's module sets it: `XILINX_VIVADO`, `XILINX_HLS`, `XILINX_VITIS` and the tools
on `PATH`. It builds none of it, so switching releases is sourcing another
`settings64.sh` in a new shell, and one FINN process uses one release. FINN refuses
an environment whose variables or tools come from different releases. With no AMD
tools set up, a step that needs them names the newest release installed under
`/tools/Xilinx`, `/opt/Xilinx` or `~/Xilinx` and the `settings64.sh` to source; it
never uses it by itself.

`finn doctor` reports, and changes nothing: the release in the environment and
whether its tools agree, other installed releases, the compiler, Python headers,
licence settings, the XSim binding, each resource's source, and what FINN can run
with what is set up. It also prints what FINN knows about the release in use that
the installation does not show (`finn.util.releases`: a release's own behaviour and
what FINN does about it). It exits 1 for a broken environment, such as tools of two
releases, and 0 without tools; `--json` is for CI.

## The container

```bash
source /tools/Xilinx/2025.2/Vivado/settings64.sh   # optional: AMD tools, as natively
export XILINXD_LICENSE_FILE=2100@licence-server
./docker/run                                       # a shell
./docker/run -- python -m pytest -m util
./docker/run --runtime xrt -- build_dataflow /path/in/the/checkout
./docker/run --notebook                            # Jupyter, ports 8888 and 8081
```

The container is defined in [container.py](./container.py): the checkout, the
working directory, `FINN_HOME` and the build directory, mounted at their host
paths; the caller's uid; with the AMD tools, the install roots of `XILINX_VIVADO`,
`XILINX_VITIS` and `XILINX_HLS`, read-only, and AMD's own variables. `docker/run` derives its variables from the host
and starts it with plain `docker run`, which needs no Docker Compose (Ubuntu's
`docker.io` ships none); `--dry-run` prints the variables and the command.
`docker/run` runs with the host's `python3`, which must be Python 3.9 or later.

AMD tools follow the shell, as natively: with `XILINX_VIVADO`, `XILINX_VITIS` or
`XILINX_HLS` set (a sourced `settings64.sh`, a site module, a CI job), those set are
passed on, their install roots are mounted and the container sources the
`settings64.sh` of each (not again for a tool an earlier one set up) at start, in
login shells and, through `BASH_ENV`, in every bash, so `docker exec` sessions have
the tools too. `docker/run` passes the host's `XILINX_VITIS` and `XILINX_HLS` as well,
so a shell with another release's tools set now fails before the container starts;
start from one release's `settings64.sh`.
`FINN_TOOL_DIR_OVERRIDE`'s directory comes first on `PATH`, ahead of the release's
tools.
`--no-tools` leaves them out; `finn doctor` shows what came in. Licences and platforms
use AMD's names: `XILINXD_LICENSE_FILE` and `LM_LICENSE_FILE` (licence files among
them are mounted read-only; `port@host` servers need nothing) and
`PLATFORM_REPO_PATHS`. `FINN_TOOL_DIR_OVERRIDE`, a directory of site wrappers (an
LSF dispatcher), is mounted and passed on; keep the build directory and `FINN_HOME`
on storage the farm sees at the same paths, since generated Tcl embeds them.

The container runs as the caller, with a passwd/group identity from private
`libnss_wrapper` files, including for OpenSSH and `docker exec`. Its `HOME` is
throwaway; persistent state lives in `FINN_HOME`. The development image installs
the mounted checkout at start, editable and without dependencies, after checking
that its `uv.lock` matches the image's; the release image has FINN installed.
`ssh_keys/` in the checkout, when present, becomes the container's `~/.ssh`.

### Site settings

A site's additions to the container, such as a compute-farm kit's mounts, variables,
network and tool wrappers, go in a site file that `FINN_SITE` names. The kit ships
it, so a job names one file instead of repeating the kit's requirements. It is INI,
which any host Python reads:

```ini
[container]
network = host
mounts =                     # SOURCE[:TARGET][:ro|rw], one per line
    {site}:/opt/kit:ro       # {site}: this file's directory, symlinks resolved once
    /opt/licenses:ro
pass = LSF_QUEUE             # host variables passed on when set, over [env]'s

[env]
LSF_QUEUE = long

[tools]                      # applies when the AMD tools come in
dir = /opt/kit/shim          # wrappers first on PATH (FINN_TOOL_DIR_OVERRIDE)
remote = nfs nfs4            # the wrapped tools run on hosts that see only these
```

The site's network replaces FINN's, and FINN's mounts give way to the site's on the
same target; `docker/run`'s own `--hostname`, `-v` and `-e` come after the site's.
With `[tools] remote`, `docker/run` stops before starting unless the checkout,
`FINN_HOME` and the build directory are on one of those filesystem types (`stat -f`,
as the kit's wrapper checks), since generated scripts name them, and refuses the
release image (`--release`, or any image whose environment sets `FINN_RELEASE=1`),
whose own RTL and HLS sources those hosts cannot see. `-e` cannot set `FINN_ROOT`,
`FINN_HOME` or `FINN_BUILD_DIR`: `docker/run` mounts them from the shell. Because `{site}` is resolved when
the container starts, a build keeps one kit for
its life even if a `current` link moves under it. A mount source that does not
exist, an unknown key, or a variable `docker/run` sets itself (`BASH_ENV`, which would
replace the container's own, `FINN_TOOL_DIR_OVERRIDE`, `FINN_ROOT`, `FINN_HOME`,
`FINN_BUILD_DIR`, `USER`), in `[env]` or `pass`, stops `docker/run` before anything
starts; errors name a faulty line by number and never quote it. Each target is
mounted once: the site's, then FINN's, then `docker/run`'s own, and a `-v` on a
target already mounted stops it. `docker/run --explain-site` summarizes
the settings without their values.

FINN's test inputs cross when set, with or without the tools: `VERIFICATION_EN`,
and `VERIFICATION_IO` and `IMAGENET_VAL_PATH`, whose directories are mounted
read-only at their own paths. `-v SOURCE:TARGET[:MODE]`, `-e NAME[=VALUE]` and
`--hostname NAME` add mounts, variables and the container's host name.

### Images

```bash
docker buildx bake                       # finn:dev
FINN_RUNTIMES=xrt docker buildx bake     # finn:dev-xrt
docker buildx bake release               # finn:release: FINN from its wheel
```

`docker/run` builds the image it needs when it is missing (`--build` rebuilds,
`--no-build` refuses; `FINN_IMAGE` names another). The image's stages
(`docker/Dockerfile`) are `base` (Ubuntu, the locked dependencies, the kernel
library in a read-only resource cache, the entrypoint), `finn` (plus the runtimes in
`FINN_RUNTIMES`) and `release` (plus FINN's wheel, no source tree). Building needs
Docker Buildx with Bake (`docker buildx bake --help`; install
`docker-buildx-plugin` if it is missing); CI's `finn_ci image build` falls back to
BuildKit's `docker build` of the same target where Buildx is missing. For Apptainer or Singularity, build a
SIF from the release image: `apptainer build finn.sif docker-daemon://finn:release`.

Runtimes are independent of the AMD tools. `xrt` installs upstream's XRT 2.18.179
userspace from the pinned, checksummed URL in `docker/runtimes/xrt.env`, kept in
BuildKit's cache between builds; `slash` and `slashkit` name packages you supply in
`docker/packages/`. Kernel modules and host daemons remain host responsibilities.

## Where FINN keeps files

| Variable | Default | Holds |
| --- | --- | --- |
| `FINN_HOME` | `~/.finn` | persistent, content-keyed state: everything below without its own variable |
| `FINN_RESOURCES_DIR` | `$FINN_HOME/resources` | fetched resources and assembled board files |
| `FINN_XSI_PATH` | `$FINN_HOME/xsi` | XSim binding builds, one per source, compiler, Python ABI and Vivado installation |
| `FINN_GOLDEN_DIR` | `$FINN_HOME/golden/<board>-<key>` | golden references; when set, a site directory holding `<board>/`, used as supplied |
| (none) | `$FINN_HOME/identity/<uid>` | the container user's passwd/group files |
| `FINN_BUILD_DIR` | `/tmp/finn_build_<uid>` | disposable build output; nothing in it is reused |
| `FINN_RESOURCES_SYSTEM_CACHE` | `/opt/finn/resources` | the image's read-only resource cache |
| `FINN_RESOURCES_<NAME>` | unset | a local directory replacing one resource, unverified |
| `FINN_BOARD_FILES_PATH` | assembled in `FINN_RESOURCES_DIR` | an already assembled site board tree |

Deleting `FINN_HOME` costs only rebuilds and downloads; deleting the build
directory loses only build output. `finn resources clean` removes cached
resources, XSim binding builds and golden references; `--unused` keeps those the current
pins, installation and Vivado use. It also removes what an interrupted fetch or build
left beside an entry, such as a stage directory NFS would not let go. A site
`FINN_GOLDEN_DIR` is never cleaned.
FINN writes nothing into a checkout but the native `.venv` and the editable
install's metadata.

## Dependencies

Use `uv add`, `uv lock --upgrade-package NAME` and `uv sync --locked` for Python
updates. QONNX is pinned to a Git commit in `pyproject.toml`; Brevitas comes from
PyPI. The extras
`brevitas` and `notebooks` are for users; the groups `test`, `ci`, `docs` and `dev`
are the repository's own and resolve together.

PyTorch is the CPU build by default (the `cpu` group). FINN does not use CUDA;
for a GPU environment, `uv sync --locked --no-group cpu --group cuda` selects the
CUDA 13.2 build from the same lock.

For native co-development of a dependency, use uv's local source support
(`uv add --editable /absolute/checkout`), and restore the committed selection
before submitting unrelated work. In containers, mount the checkout and use a
per-command overlay instead:

```bash
./docker/run --volume /absolute/qonnx:/absolute/qonnx -- uv run --locked --with-editable /absolute/qonnx python your_test.py
```

Like the Brevitas candidate job, an overlay resolves separately unless constrained
with a generated `uv export`.

## External resources

Every directory tree FINN uses that is not Python code is a resource declared in
`src/finn/resources.toml`, and FINN reaches it by name or kind through
`finn.resources`, never by a path into a checkout:

- FINN's own trees: `rtllib` (`finn-rtllib/`), `finn-xsi` (`finn_xsi/`) and
  `qnn-data` (`src/finn/qnn-data/`). They are
  package data under `finn/_sources`: in a checkout symbolic links to the trees,
  in a wheel the files themselves, so an installed FINN needs no checkout.
- Fetched trees, each at a Git commit with a content digest: the kernel library
  `finnlib` (finn-hlslib's `finnlib` branch, kept whole: the HLS include root is
  its `hls/`, its RTL is under `rtl/`), the five upstream Vivado board
  repositories, and the PYNQ golden sources.

```bash
finn resources list
finn resources fetch --all              # ahead of offline use
finn resources path finnlib
finn resources clean --unused
```

Caches are content-addressed and published atomically under file locks.
`FINN_RESOURCES_<NAME>` (uppercase, `-` as `_`, e.g. `FINN_RESOURCES_FINNLIB`)
replaces a resource with a local directory, unverified. `FINN_RESOURCES_OFFLINE=1`
forbids downloads; to prepare an offline machine, fetch into a directory with
`--dest PATH` elsewhere and select it with `FINN_RESOURCES_DIR`. Maintainers move
a pin with `scripts/update-resource.py NAME --ref REF`.

### Your own resources

An installed package adds resources through an entry point in the
`finn.resources` group, naming a module that contains a `resources.toml`, for
example the RTL of its custom operators:

```toml
# acme_finn/resources.toml; pyproject.toml: [project.entry-points."finn.resources"] acme = "acme_finn"
[resources.acme-hls]
kind = ["hls-include"]
package = "acme_finn"
subdir = "hls/include"

[resources.acme-boards]
kind = ["vivado-boards"]
git = "https://example.com/acme/boards.git"
commit = "FULL_COMMIT"
digest = "sha256:..."         # scripts/update-resource.py --digest DIR of that tree
```

A package may only add resources; `FINN_RESOURCES_<NAME>=/dir` replaces any
resource for a session (another finn-hlslib, a fork of finn-rtllib).

Every `hls-include` resource is an include directory for HLS C++ simulation and
IP generation, and every `vivado-boards` resource joins the assembled board
repository, so resources of these kinds take effect without code. Custom
operators reach any other resource with `finn.resources.path(NAME)` or
`finn.resources.join(NAME, ...)`.

The board repositories are assembled into the upstream flat layout in the
resource cache. No image contains the board sources, which may not be
redistributed; of the fetched resources, images hold only finn-hlslib. A board
build fetches them into `FINN_HOME`, which the container mounts from the host.
For offline board builds, fetch them while online
(`docker/run -- finn resources fetch --all`), or prepare a directory with
`--dest` and select it with `FINN_RESOURCES_DIR`, as above.

XSim binding builds are keyed by their sources, Python ABI, compiler, compile and link
settings, pybind11 version and Vivado installation. `finn resources golden` builds
the VCK190 golden reference from the pinned PYNQ sources with the selected
Vivado; the pinned Tcl declares Vivado 2025.2.

## Migrating from run-docker.sh

| Before | Now |
| --- | --- |
| `run-docker.sh` | `docker/run [--runtime NAME] -- COMMAND...` |
| `run-docker.sh test`, `quicktest` | `docker/run -- python -m pytest`, `docker/run -- bash docker/quicktest.sh [MODE]` |
| `run-docker.sh build_dataflow DIR` | `docker/run -v DIR:DIR -- build_dataflow DIR` |
| `run-docker.sh notebook` | `docker/run --notebook` |
| `scripts/finn-env.sh` | `source .venv/bin/activate` after `uv sync`, with the AMD tools from a sourced `settings64.sh` |
| `FINN_XILINX_PATH`, `FINN_XILINX_VERSION` | `XILINX_VIVADO`, from a sourced `settings64.sh` or set to `<root>/<release>/Vivado`; both still read when it is unset, by the container and natively by `. scripts/xilinx-release.sh` |
| `VIVADO_PATH`, `VITIS_PATH`, `HLS_PATH` | `XILINX_VIVADO`, `XILINX_VITIS`, `XILINX_HLS`; the container still sets the old names for a site's wrappers |
| `fetch-repos.sh`, Python clones in `deps/` | `uv.lock` and verified resources |
| `deps/pynq_golden` | `$FINN_HOME/golden`, or `FINN_GOLDEN_DIR` |
| `requirements.txt`, `docs/requirements.txt` | dependency groups and `uv.lock`; `uv export` if needed |
| `FINN_DOCKER_TAG`, `FINN_DOCKER_NO_CACHE` | `FINN_IMAGE`; `docker/run --build` |
| `FINN_SKIP_XRT_DOWNLOAD`, `XRT_DEB_VERSION` | `--runtime xrt` with the pinned manifest; `SOURCE=supply` for site packages |
| `FINN_SKIP_DEP_REPOS`, `FINN_SKIP_BOARD_FILES` | resources on first use; `FINN_RESOURCES_OFFLINE=1` with a prepared cache |
| `FINN_DOCKER_EXTRA` | a site file in `FINN_SITE`, or `-v`/`-e`/`--hostname`; still read, deprecated, while `FINN_SITE` is unset |
| `DOCKER_INTERACTIVE`, `FINN_INST_NAME` | terminals are detected |
| `FINN_SINGULARITY` | `apptainer build finn.sif docker-daemon://finn:release` |

What `docker/run` still reads from a `run-docker.sh` setup:

- A job written for `run-docker.sh` may name the release with `FINN_XILINX_PATH` and
  `FINN_XILINX_VERSION` instead of `XILINX_VIVADO`: the root is mounted and the
  container sources `settings64.sh` from `<path>/<version>/Vivado` or
  `<path>/Vivado/<version>`, with the release's Vitis and Vitis HLS beside it, and
  stops at start when neither has one. Natively, `. scripts/xilinx-release.sh` does the
  same.
- Whether the release comes from `XILINX_VIVADO` or from these two, the container
  also sets `run-docker.sh`'s names for it,
  `VIVADO_PATH`, `VITIS_PATH` and `HLS_PATH` (Vitis's tree from 2024.2), which a site's
  LSF wrapper forwards to the farm.
- `FINN_DOCKER_EXTRA`, `run-docker.sh`'s extra `docker run` arguments, is still
  read while `FINN_SITE` is unset, with a deprecation note, in `run-docker.sh`'s
  order: FINN's definition, then the arguments as given (split as shell words), then
  `docker/run`'s `--hostname`, `-v` and `-e`. FINN's own network and mounts give way
  to the ones the extra names, since `docker run` would join both networks and
  refuses two mounts on one target. A `-e BASH_ENV=...` in it runs after the
  container's own, in every bash. When `FINN_SITE` is set, `FINN_DOCKER_EXTRA` is
  ignored, so a job can set both while branches with `run-docker.sh` still run.
- `VERIFICATION_EN`, `VERIFICATION_IO` and `IMAGENET_VAL_PATH` reach the container
  as `run-docker.sh` passed them, the two directories mounted, now read-only, and so
  does `NUM_DEFAULT_WORKERS` (4 in the container when unset).
- `FINN_HOST_BUILD_DIR` is read, deprecated, as the build directory while
  `FINN_BUILD_DIR` is unset.
- `FINN_ROOT`, the checkout, is still read: FINN finds its checkout from where it is
  installed, and `FINN_ROOT` overrides it (tests that read the checkout's files from an
  installed wheel set it).
