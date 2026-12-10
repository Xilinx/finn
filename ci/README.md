# FINN Jenkins CI guide

## How the pipeline works

The [Jenkinsfile](./Jenkinsfile) is a declarative pipeline of four stages, delegating most logic to the `finn_ci` Python package.

1. **Validate**: computes the sharding plan once, prepares a timing snapshot from historical records, checks executor budget, and prunes the shared trees.
2. **Build Docker Image**: builds the FINN image with `python3 -m finn_ci image build` (`docker buildx bake`, or BuildKit's `docker build` without Buildx, under a content-addressed tag) and publishes it to NFS (if `FINN_CI_NFS_ROOT` is set) so the test shards load it instead of rebuilding. Every container then starts through `docker/run`.
3. **Run Tests**: fans out one parallel branch per shard. Each branch runs `python -m pytest -m <marker> --num-shards N --shard-id i` inside the container and stashes results/artifacts.
4. **Check Stage Results** unstashes every shard's reports, aggregates one board zip per `(hwTestType, board)` (a zip that fails to publish, e.g. on a duplicate deployment name, does not hold back the others), and refreshes the persistent timing master file.

Terms used throughout:

- **row** is one entry in the `STAGES` list in [finn_ci/config.py](./finn_ci/config.py). Here is where you can configure the sharding/worker policy.
- **stage** means either the four Jenkins pipeline stages above or a row's parallel branch name (e.g. "fpgadataflow (1/2)").
- **shard** is one slice of a row's tests, selected with `--num-shards` and `--shard-id`, running as its own parallel branch on its own agent workspace.
- **stash** is the per-shard report bundle, containing a shard's JUnitXML, HTML, timings, and shard-map sidecar files.
- **group** refers to a `@pytest.mark.xdist_group`. The test-to-shard assignment logic always keeps these groups together.
- **LSF** is IBM's "Load Sharing Facility", the compute-farm infrastructure FINN can use to offload heavy EDA work during CI runs. It is completely optional.

---

## For contributors and test authors

For external contributors who would like to write or edit tests in FINN:

### Run the tests locally

You do not need Jenkins to run the same tests locally. From a checkout:

```bash
./ci/scripts/run.sh python -m pytest -m sanity_bnn
```

substituting any marker from the `STAGES` table in [finn_ci/config.py](./finn_ci/config.py). The sharding flags are optional and change nothing when omitted. If running tests in parallel locally with `-n <N>` (i.e. multiple workers), add `--dist loadgroup` too, so the checkpoint-linked tests stay on one worker.

### Add a new test

Decorate it with the existing markers. For example, `@pytest.mark.fpgadataflow`. The next CI run picks it up automatically. If the test reuses a checkpoint another test produces (loaded with `load_test_checkpoint_or_skip`), put both under the same `@pytest.mark.xdist_group(...)` so the sharder keeps them on one worker.

### Clean up scratch in a test

Do not write scratch into the current working directory. Use FINN's `make_build_dir()` and tear it down with the `robust_rmtree()` helper. Successful tests should remove disposable scratch, while failed tests can keep it for diagnosis.

### Add a new BNN parameter value

Edit the `_BNN_WBITS`, `_BNN_ABITS`, and `_BNN_TOPOLOGY` constants in `tests/end2end/test_end2end_bnn_pynq.py`. Nothing else is needed.

---

## For privileged Jenkins users

### Trigger a build

The job DSL targets "dev" by default. Currently, targeting a different branch means editing the DSL and running a seed job.

> See [Known limitations](#known-limitations) for the plan to remove this manual step.

To start a build, click *Build with Parameters* and select the stage you would like to run.


| `STAGES` value     | Rows that run            | Use when                                      | Needs `FINN_CI_NFS_ROOT`?                                      |
| ------------------ | ------------------------ | --------------------------------------------- | -------------------------------------------------------------- |
| `sanity` (default) | Sanity rows only         | Per-PR quick check                            | Recommended (publishes `bnn_build_sanity` zips for HW handoff) |
| `full`             | Every CI row except benchmark | Nightly / pre-merge full matrix          | Yes (otherwise no handoff and no timing master update)         |
| `fpgadataflow`     | fpgadataflow row(s) only | Debugging just the fpgadataflow family        | Recommended (publishes `mlo_build` zips)                       |
| `end2end`          | end2end + BNN rows only  | Debugging just the end2end family             | Recommended (End2end publishes `ext_weights_build`, BNN rows `bnn_build_full` zips) |
| `benchmark`        | finn-examples suite only | Manual benchmark runs (excluded from `full`)  | No (build-only, no HW handoff yet)                             |


The above table is unit tested for drift against the actual stage tables. Bitstream artifact handoff is skipped if an NFS root directory is not set. Note that "sanity" is the only stage that will be available directly after running a seed job.

`local_setup` is another stage that can be added for non-Docker tests. Set `FINN_LOCAL_BUILD_LABEL` in the DSL to bind the stage to an agent that has the requisite dependencies set up.

### Trigger a HW build

The HW job picks its board zips up automatically from the build job named by `build_job_name` (default `finn`). Three parameters cover the exceptions:

- `build_job_name` selects which job's `ci_runs/<jobKey>/` tree to scan for per-board READY zips.
- `build_dir` is a full path to one build directory, forcing every board through it. Use it to pin a specific build or for off-Jenkins recovery.
- `allow_fallback` accepts a board falling back to an older READY zip without marking the HW build UNSTABLE.

### Debug one stage

Trigger a build with the matching `STAGES` value and use `STAGE_FILTER` in the GUI to match via substring to the shard's display name, for example, `STAGE_FILTER=BNN U55C`.

### Pin a test to a specific shard

`@pytest.mark.shard(N)` pins a test and any `xdist_group` siblings to shard N.

### Find which stage and shard runs a given test

For an archived Jenkins build, open `reports/shard_map.txt` and grep for the nodeid or any useful substring. The row format is in the Reference section.

---

## For maintainers

### Infrastructure configuration

`FINN_CI_NFS_ROOT` (shared storage directory) is the only CI-pipeline-specific env var a Jenkins operator sets, and it is optional. Everything else derives from it. Wire it into the job DSL as a global env variable. When unset, the pipeline still runs but with the following features degraded:

- No shared Docker image cache (each agent rebuilds locally)
- No build-to-HW artifact handoff (HW pipeline won't be able to use this build)
- No persistent timing master file (sharding falls back to round-robin)

The HW job ([Jenkinsfile_HW](./Jenkinsfile_HW)) is the exception: it hard-fails when `FINN_CI_NFS_ROOT` is unset, because it has no board zips to read otherwise.

Optional CI-related overrides are listed below, with sensible defaults:


| Env var                    | Defaults to                            | What it changes                                                                                                             |
| -------------------------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `FINN_LOCAL_BUILD_LABEL`   | `finn-build`                           | Agent label for the optional non-Docker stage (`uv sync`), requires a host with dependencies in place.                 |
| `FINN_CI_LOCAL_CACHE_ROOT` | `${WORKSPACE_TMP:-/tmp}/finn-ci-cache` | Pip + XDG cache root for the same non-Docker stage.                                                                         |
| `FINN_CI_MIN_FREE_GB`      | `120`                                  | Minimum free space (GB) on the agent scratch volume below which a shard refuses to start.                                   |
| `FINN_LSF_NFS_STAGING`     | unset                                  | Staging area for LSF jobs, setting this variable enables a range of LSF functionality. Only needed if using an LSF cluster. |
| `FINN_HW_RECOVERY_JOB`     | unset                                  | Jenkins job the HW pipeline may ask to recover a board that a reboot did not fix. Unset means no board recovery is attempted. |
| `REBOOT_WAIT_CAP_MINUTES`  | `10`                                   | Cap on the HW pipeline's wait for a rebooted board to reconnect. It bounds a polling wait rather than setting a fixed sleep, so raise it only for a lab whose slowest board boots in longer. |

### Test configuration

Every parallel stage is defined by one row of `STAGES` in [finn_ci/config.py](./finn_ci/config.py). The Jenkinsfile loads the entire config bundle during `Validate`, and the pytest plugin responsible for distributing the shards at the executor level ([finn_ci/plugin.py](./finn_ci/plugin.py)) consumes the same configuration.

A `STAGES` row `marker` is restricted to an "a or b or c" pattern because it is interpolated into a shell `-m` argument, so `and`/`not` are rejected. This only constrains `STAGES` rows. Ad-hoc runs such as `pytest -m "fpgadataflow and not slow"` are unaffected and can still be sharded locally.

If a stage is completing slowly, it may be possible to speed it up by increasing the shard or worker count.

The board-tethered [Jenkinsfile_HW](./Jenkinsfile_HW) follows the same pattern with a separate `HW_SHARDS` table, derived from `BOARDS` rather than declared by hand.

### Adding a new CI param

`finn_ci.config.STAGES` rows carry a `param` field that maps onto the `STAGES` Jenkins choice. For instance, "sanity" in Jenkins maps to 'Sanity - Build Hardware', 'Sanity - Unit Tests'. To add a new family, for instance: "quantization":

1. Add `STAGES` rows with `"param": "quantization"`.

   ```
   {
       "param": "quantization",
       "stage": "Quantization - Brevitas",
       "marker": "quant_brevitas",
       "shards": 2,
       "workers": 8,
       "coverage": True,
   }
   ```

2. Run `PYTHONPATH=ci python3 -m finn_ci stage-choices-json` and copy the generated list into the Jenkinsfile's `choice` block. There is a util test that catches drift, should it occur.
3. Add a row to the `STAGES` table in this README (any drift in this table is also tested).

After those three edits, a user picking `STAGES=quantization` in Jenkins gets

```
choice quantization -> rows ['Quantization - Brevitas']
```

### Adding a new BNN board

1. Add the marker `bnn_<board>` to `pyproject.toml` under `[tool.pytest.ini_options]`.
2. In [finn_ci/config.py](./finn_ci/config.py), add a `BOARDS` entry, plus a `STAGES` row that references the board in its `zipArtifacts.boards`. `tests/end2end/test_end2end_bnn_pynq.py` reads `BOARDS[board]["bnnMarker"]`, so the board's scenarios are parametrised automatically.
3. Nothing else is needed. `validate_config()` sanity-checks each `STAGES`/`BOARDS` row, and `Jenkinsfile_HW` derives `HW_SHARDS`, the HW test types, and their labels from `BOARDS`/`STAGES` through a single `PYTHONPATH=ci python3 -m finn_ci hw-config-json` call. A board whose Jenkins agent does not exist yet is also named in `BOARDS_WITHOUT_AGENT`: the build pipeline still builds its zips, and `HW_SHARDS` leaves it out until it is removed from there.

### Adding a new HW test type

A new `hwTestType` (today `bnn_build_sanity`, `bnn_build_full`, `mlo_build` or `ext_weights_build`) is a config-only change in [finn_ci/config.py](./finn_ci/config.py):

1. Add `STAGES` rows whose `zipArtifacts.hwTestType` is the new name.
2. Add an entry to `HW_TEST_TYPE_LABELS` mapping that name to the label shown in the Jenkins UI, for example `"bnn_build_robust": "BNN Robust"`. The HW stages are named `<label> - <board>`.

`hw-config-json` reads them in first-appearance order, so place shorter smoke types before longer ones. `validate_config()` rejects an `hwTestType` declared in `STAGES` without a matching label.

### Adding a board test outside the BNN matrix

Any build test can hand its bitfile to the HW pipeline. Call `stage_hw_deployment()` from `tests/finn_test_helpers.py` with the build's `deploy/` directory, the board, a model title, and a reference input and output. It writes `hw_deployment_*/<board>/<title>/`, which the shard picks up for every board in its row's `zipArtifacts`. On the board, [test_bnn_hw_pytest.py](./test_bnn_hw_pytest.py) runs the driver on the input, compares the result to the reference, and measures throughput. The MLO tests in `tests/fpgadataflow/test_fpgadataflow_finnloop.py` and the external-weights tests in `tests/end2end/test_ext_weights.py` work this way.

Titles must be unique per board within a row, because a duplicate fails the zip aggregation. Only stage after the build's own checks have passed, so a known-bad bitfile never reaches a board.

### Running tools on LSF (optional)

Each shard runs safely as a parallel branch on whatever `finn-build` executor picks it up, so adding capacity is as simple as adding more machines and agents under that label. For this reason, integration with an LSF cluster is not required to run FINN's CI.

However, the intended long-term operational model for FINN CI is a single FINN build machine running several shards at once, delegating heavy tasks to a compute farm. `finn.util.launcher.xilinx_tool()` resolves AMD tool names through the `FINN_TOOL_DIR_OVERRIDE` shim directory, once per process. The agent still drives the FINN flow and pytest, while deployment-specific wrappers for `vivado`, `v++`, `vitis_hls` / `vitis-run`, `xelab` and `slashkit` can delegate their work. The directory override is generic and can be adapted for a variety of HPC models; `finn.util.basic.resolve_xilinx_tool()` remains a compatibility interface for generated scripts.

On a shard failure, `archive_failure_logs.sh` includes launcher `*.stdout.log` and `*.stderr.log` transcripts from the known build-directory families, including compiler, simulator, SLASH and separate C++ driver Git-log directories. It also collects the standalone XSI setup diagnostics from the XSI cache (`FINN_XSI_PATH`, by default `$FINN_HOME/xsi`), scoped by the shard start marker when supplied.

If using IBM's LSF, the pipeline cooperates with such a wrapper through one env var, `FINN_LSF_NFS_STAGING`. When it is set:

- The Jenkinsfile reaps orphaned `bsub` jobs left by an aborted build, both on this build's completion and at the next build's Validate. The site's wrapper must tag every job name `finn_ci_<jobScope>_<TOOL>_<JOB_TAG>` so the reaper can find them and `bkill` only the jobs whose submitting build is no longer running.
- `archive_failure_logs.sh` includes the LSF staging-dir logs in a failed shard's bundle, so a farm-side tool failure is visible in Jenkins without opening the cluster.

When `FINN_LSF_NFS_STAGING` is unset (the default) both behaviours are skipped.

### Sharding and timing state

Shard balancing is managed dynamically and automatically using historical data. A cold start will fall through to round-robin shard assignment. A persistent master timing file is refreshed by any build that ran fully (not aborted or interrupted), including runs with build failures.

The timing master schema is `{"schema_version": 1, "updated_at": ..., "last_update": {...}, "groups": {<name>: {"samples": [last MAX_SAMPLES observations]}}}`. Each qualifying build appends one observation per observed xdist_group/test and trims the window to the five most recent samples. The weight used by the shard assignment logic is the **max** inside the window. For instance, if a group took the following amounts of times in the previous five runs:

```
25 min, 30 min, 18 min, 40 min, 22 min
```

the weight assigned to that test would be *40 minutes*.

This guards conservatively against under-provisioning while bounding how long an outlier will affect timings. A corrupt or unreadable master timing file is logged and treated as empty, so the build degrades to deterministic round-robin sharding and the next build repopulates the master from its own observations. The master is disposable, so a once-off problem self-heals without manual cleanup.

To inspect timing state, open `reports/ci_timings_master.json` from any archived build.

### Build-to-HW zip handoff

The build pipeline stages board deployment directories per shard, then "Check Stage Results" aggregates those staged deployments into one board bitstream zip plus a `.READY` marker in the per-build directory.

```
${FINN_CI_NFS_ROOT}/artifacts/ci_runs/<jobKey>/<BUILD>/
      zips/<hwTestType>/<board>.zip
      zips/<hwTestType>/<board>.zip.READY
      BUILD_INFO.txt
      deployments/<hwTestType>/<board>/<stash>/<board>/<model>/
```

The `.READY` marker is the build-to-HW handshake. It is touched only after the aggregated zip has been renamed into place, so a half-written zip or an aborted shard never leaves a READY pointing at incomplete bytes. `FINN_CI_NFS_ROOT` is required for any build run that expects bitstream inputs (for example, Jenkinsfile_HW).

A shard stages its deployments whether or not all of its tests passed, because a test only writes a package after its own checks passed. A board whose shards had failures still gets a zip of the models that built, and only an aborted or timed-out shard stages nothing.

HW resolves each `(testType, board)` pair independently to the newest build under `ci_runs/<jobKey>/` whose `<board>.zip.READY` sibling is present. A board with no staged deployment in a build has no READY that build, so HW falls back to that board's previous READY. Fallback is measured per test type, against the newest build that published a READY zip for that test type, so a build that published none of them does not make every board look stale. It marks the HW build UNSTABLE unless `allow_fallback` is set on the HW job. There is no global READY marker, so the per-board markers are the whole handshake.

A `STAGES` row that produces these zips declares a `zipArtifacts` nested key:

```python
"zipArtifacts": {"hwTestType": "bnn_build_full", "boards": ["U55C"]}
```

`hwTestType` (today `bnn_build_sanity`, `bnn_build_full`, `mlo_build` or `ext_weights_build`) selects which HW pipeline category the zip feeds. `boards` lists the board zips the row produces. The nested shape means the pair is either present or absent.

`BUILD_INFO.txt` is simply a human-readable provenance record of the build. The HW pipeline archives each distinct source build's copy as `build_info_<N>.txt` and lists the per-board source builds in the HW build description, so a mixed run stays traceable.

### Storage and retention

Set `FINN_CI_NFS_ROOT` once on the Jenkins controller (in the job DSL) and the build pipeline derives every shared subtree from it. There are no other CI storage env vars to set. Layout under `FINN_CI_NFS_ROOT`:

```
agent_caches/<NODE>/{finn_cache,finn_home}             per-agent caches
docker_images/<jobKey>/<BUILD>/                        shared docker image
artifacts/ci_runs/<jobKey>/<BUILD>/                    build-to-HW handoff + BUILD_INFO
_ci_state/<jobKey>/                                    timing master + snapshots
```

`finn_cache` holds the container's torch, Hugging Face and uv downloads (the pipeline mounts it at `/finn_cache` with `docker/run`'s options); without `FINN_CI_NFS_ROOT` it is host-local, under `FINN_CI_LOCAL_CACHE_ROOT`. XRT's package is cached by BuildKit on each agent, so an `xrt` directory left from earlier builds can be removed. `finn_home` is the agents' `FINN_HOME`: content-keyed XSI builds, assembled board files and golden references, shared by every shard and build on the agent. Its size is logged whenever the caches are prepared; `finn resources clean --unused` in the container removes entries the current pins and tools do not use.

Per-shard scratch lives at `${WORKSPACE_TMP}/finn_ci_runs/<BUILD>/<stash>` (falling back to `${WORKSPACE}/tmp/finn_ci_runs/...` only when `WORKSPACE_TMP` is unset). The workspace itself is per-agent and configured on the DSL side: NFS-mounted via `remote_fs` on the lab build hosts, local SSD elsewhere.

The "Validate" stage rotates the image, artifact, and timing-snapshot trees via the single `rotateBuildTrees()` helper in [Jenkinsfile](./Jenkinsfile). Each rotation keeps the newest N numeric entries and the current build, and deletes older entries whose mtime exceeds M days. All three subcommands skip silently when their parent directory does not exist, and the Python side tolerates concurrent prune races.

---

## Known limitations

- **Targeting a non-default branch needs a DSL edit.** The job DSL targets "dev" by default, so testing a different branch (for example a PR branch) currently means editing the DSL and running a seed job. The intended fix is to target a PR branch without hand-editing the DSL.

---

## Reference

### Artifacts

- `reports/*.xml`, `reports/*.html` from pytest and `pytest_html_merger`.
- `reports/<stash>.timings.json` per shard.
- `reports/<stash>.shardmap.txt` and `reports/<stash>.shardmap.json` per shard.
- `reports/shard_map.txt` and `reports/shard_map.json` merged across all shards.
- `reports/ci_timings_master.json` archived timing preview from this build. Its `last_update` field records the observed group count and whether the shared master was updated.
- `reports/<stash>.empty-shard` per shard that collected zero items. Useful for distinguishing "shard had no work" from "shard crashed".
- `coverage_combined/` one merged HTML report across all rows with `coverage: true`. Per-shard pytest runs write raw `.coverage` data files (one per shard, named via `COVERAGE_FILE=<stash>.coverage`), `aggregateReports` runs `coverage combine` and `coverage html` on the union, and the merged result is archived. Skipped silently when no row opted in.
- `${FINN_CI_NFS_ROOT}/artifacts/ci_runs/<jobKey>/<BUILD_NUMBER>/zips/<hwTestType>/<board>.zip` per row with a `zipArtifacts` entry. `aggregateReports()` runs `assertZipArtifactsEmitted()` which marks the build UNSTABLE (non-fatal) when an active row declared `zipArtifacts` but no `.READY` was written.
- `${FINN_CI_NFS_ROOT}/artifacts/ci_runs/<jobKey>/<BUILD_NUMBER>/zips/<hwTestType>/<board>.zip.READY` per-board handshake marker, touched only after the zip is in place. Publishing is idempotent for same-build retries.
- `${FINN_CI_NFS_ROOT}/artifacts/ci_runs/<jobKey>/<BUILD_NUMBER>/BUILD_INFO.txt` for human traceability.

### shard_map.txt row format

Each row of `reports/shard_map.txt` is grep-friendly:

```text
nodeid=<nodeid> stage=<stage> shard=<i>/<n> stash=<stash> group=<group> weight_s=<seconds> source=<known|fallback|pinned|round_robin|single>
```

### DSL environment variables

These are the other env vars a job DSL typically sets for a build-pipeline job, on top of the CI-specific ones in "Infrastructure configuration" (`FINN_CI_NFS_ROOT` and the optional overrides). They are AMD's own variables and those `docker/run` reads, consumed by `docker/run` and the FINN flow rather than by the pipeline itself, so the meanings match a native shell that sourced `settings64.sh` and a local `docker/run` run.

| Env var                | What it sets                                                                                                                                       |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `XILINX_VIVADO`        | The Vivado release, e.g. `/tools/Xilinx/2025.2/Vivado` (`<root>/Vivado/<release>` before 2025.1). `docker/run` mounts its install root read-only and the container sources its `settings64.sh`; compiler test shards (and `ci/scripts/run.sh`) require it, checked with `finn doctor --require-tools` before their tests. |
| `XILINX_VITIS`, `XILINX_HLS` | Vitis and Vitis HLS of the same release, when Vivado's `settings64.sh` does not set them up (before 2025.1), e.g. `/tools/Xilinx/Vitis/2024.2`. `docker/run` passes them and mounts their install roots read-only, and the container sources their `settings64.sh`. |
| `XILINXD_LICENSE_FILE` | AMD's licence (`port@host` or a file, which `docker/run` mounts); `LM_LICENSE_FILE` works as well.                                                  |
| `PLATFORM_REPO_PATHS`  | Vitis platform (DSA) files, required for Vitis-based Alveo cards.                                                                                  |
| `FINN_SITE`            | The site file with the site's additions to the container: its mounts, variables, network and tool wrappers, such as a compute-farm kit's (`docker/README.md`, "Site settings"). A kit ships its own, so the job names it and nothing else. The pipeline's own additions, the agent's caches and the container's host name (the agent's: bsub fails on a generated one), are `docker/run` options (`agentDockerRunOptions` in [common.groovy](./common.groovy)), and come after the site's. Validate summarizes it without its values (`docker/run --explain-site`). |
| `VERIFICATION_EN`, `VERIFICATION_IO`, `IMAGENET_VAL_PATH` | FINN's test inputs: the benchmark suite's verification switch and golden directory, and the ImageNet validation set. `docker/run` passes them on and mounts the two directories read-only. |
| `FINN_BUILD_DIR`       | The build directory root for `Jenkinsfile_Brevitas` (the build pipeline sets one per shard).                                                       |
| `NUM_DEFAULT_WORKERS`  | Default xdist worker count for ad-hoc runs. Per-shard worker counts come from `STAGES`, not this.                                                  |

A job configured for upstream's `run-docker.sh` runs unchanged; `docker/run` reads its variables:

| Env var               | What it sets                                                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `FINN_XILINX_PATH`, `FINN_XILINX_VERSION` | The install root and release, in place of `XILINX_VIVADO`, which wins when set. `docker/run` mounts the root read-only and the container sources `settings64.sh` from `<path>/<version>/Vivado` or `<path>/Vivado/<version>`; it stops at start when neither has one. |
| `FINN_DOCKER_EXTRA`   | Deprecated, read only while `FINN_SITE` is unset (and ignored, with a note, when it is set, so a job can carry both while `run-docker.sh` branches still run): extra `docker run` arguments, split as shell words, appended in `run-docker.sh`'s order: FINN's definition, then `FINN_DOCKER_EXTRA` as given, then the pipeline's host name and caches. FINN's network and mounts give way to ones the extra names. A `-e BASH_ENV=...` in it runs after the container's own, in every bash. |

`FINN_XRT_PATH` is no longer read; `FINN_HOST_BUILD_DIR` is read, deprecated, while `FINN_BUILD_DIR` is unset.

A site that offloads the heavy Xilinx tools to a compute farm (see "Running tools on LSF") needs no pipeline changes. The kit's site file brings the wrapper and its configuration into the container, and its `[tools]` section names the shim directory, which the container puts first on `PATH`, and the filesystems the farm's hosts see, which `docker/run` checks `FINN_HOME` and the build directory against before it starts. The container gives the wrapper the release as `VIVADO_PATH`, `VITIS_PATH` and `HLS_PATH`, as `run-docker.sh` did. FINN itself reads one variable:

| Env var                  | What it sets                                                                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `FINN_TOOL_DIR_OVERRIDE` | Shim directory. `finn.util.basic.resolve_xilinx_tool()` resolves `vivado`/`v++`/`vitis_hls`/`vitis-run`/`xelab`/`slashkit` to `<dir>/<tool>` when set.        |

The wrapper's own variables are deployment-specific.


## The CI image

Compiler test shards run `docker/run` with the AMD tools, checked by `finn doctor --require-tools` (as `ci/scripts/run.sh` does), with
`FINN_RUNTIMES` defaulting to `xrt`. Software report aggregation runs without a tool
mount. The host's `finn_ci` CLI uses only the standard library; the boards keep their
own PYNQ/XRT environments.

The image is CI's own: `python3 -m finn_ci image tag` names it `finn:ci-<hash>-xrt`,
the hash covering the image inputs listed in
[finn_ci/image.py](./finn_ci/image.py) (Dockerfile, Bake file, entrypoint, lock and
resource declarations), the archives the selected runtime manifests supply,
`FINN_RUNTIMES` and `UBUNTU_TAG`; FINN's own sources are not inputs, since containers
install the mounted checkout. `image build` runs `docker buildx bake finn` under that
tag, or on an agent without Docker Buildx BuildKit's `docker build` of the same target,
tag and build args (Docker 18.09 to 22.x; Docker 23 needs Buildx for BuildKit)
(`--if-missing` reuses an image already there), and `image build` and `image load`
print the image ID, which every container runs as `FINN_IMAGE` with
`docker/run --no-build`. Without `FINN_CI_NFS_ROOT`, an agent builds the image when it
lacks it.

The image build archives `image-metadata/*` in the Jenkins workspace even in
local fallback mode. A shared publication is
`${FINN_CI_NFS_ROOT}/docker_images/<jobKey>/<BUILD>/`:

- `finn-docker-image.tar.gz` and `finn-docker-tag.txt` hold the image and its transport tag.
- `finn-image-digest.txt` records the actual Docker image ID.
- `finn-image-provenance.json` records source/dirty state, lock and resource
  declaration SHA256s, the input hash, runtimes and archive SHA256.

Publication renames a complete directory into place. Retries verify an existing
publication; they cannot replace another image or source. Consumers verify metadata
and the actual image ID. A loaded matching image ID is reused without reading the
archive; a matching tag alone is insufficient. Cache misses take a host-local lock,
recheck identity, and stream the archive into `docker load` once, verifying its
checksum on the way (one read of the archive). Loading tags the image with its
`finn:ci-...` name as well. Publication gzips with `pigz` on all cores where it is
installed, else with Python's gzip. Thus corrupt archive bytes fail when loading is
necessary, while existing verified image bytes remain usable. Missing archives,
invalid metadata or a publication of other inputs always fail the shard; there is no
local fallback once an image is published. A publication of another metadata
schema is rejected, so producers and consumers deploy together. The pipeline pins
the source checkout separately from the source-independent image.

SIGTERM unwinds publication staging and stops its Docker save process. Image
retention also removes `.finn-image-*` staging directories with no writes for
24 hours, covering hard kills and host crashes. Recent publication writes survive.
XRT's pinned package is downloaded once per agent into a BuildKit cache mount and
checked against the manifest's SHA256. A supplied runtime (slashkit, SLASH) is
selected with `FINN_RUNTIMES` and its archive placed in `docker/packages/`
beforehand; the archive is an image input, so its bytes are part of the tag. An
absent package is an error, rather than silently selecting XRT only. Unused archives
left in `docker/packages/` do not affect other runtime profiles.

Cold image loads use `/tmp/finn-docker-load.lock`, owned by its first creator.
For agents with multiple users, provision a common writable host-local lock file
and set `FINN_DOCKER_LOAD_LOCK` to that same path for all consumers of one daemon.

The dedicated Brevitas job accepts a full `BREVITAS_COMMIT`. It uses
`uv run --locked --with "brevitas @ git+...@COMMIT"` without changing the manifest
or lock. A uv-generated export excluding Brevitas retains the other base package
versions, preventing an unrelated Torch/torchvision mismatch. Candidate-only new
transitive requirements still resolve per invocation. `finn_ci.brevitas_candidate`
checks VCS identity in the parent, Python subprocesses and every xdist worker,
and records the effective distribution metadata in `brevitas-provenance/`.
These artifacts, XML/HTML and coverage are archived even on failure. Do not nest
another `uv run` inside that test command: it may restore the default environment.

A site deploying this pipeline validates its Job DSL and required status checks,
node labels, credentials, LSF wrappers, tool versions and boards. The native stage
needs `pyproject.toml`'s uv on `PATH`; the GitHub workflows install it themselves.
`.travis.yml` runs the software tests for deployments that use Travis. Licensed
tools, LSF cancellation and physical boards need the actual site; local software
checks do not stand in for them.
