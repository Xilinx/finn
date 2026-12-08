# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""docker/run: the variables it derives and the `docker run` command it starts."""
import pytest

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

pytestmark = pytest.mark.util

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "docker" / "run"


def dry_run(tmp_path, *args, env=None, cwd=None, run=RUN, command="--dry-run", warnings=None):
    """docker/run --dry-run: (variables, argv), or the error text. warnings, a list,
    collects what it says on stderr."""
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path / "home"),
        "FINN_BUILD_DIR": str(tmp_path / "build"),
        **(env or {}),
    }
    result = subprocess.run(
        [sys.executable, run, command, *args],
        env=env,
        cwd=cwd or run.parents[1],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        return result.stderr
    if warnings is not None:
        warnings += result.stderr.splitlines()
    if command != "--dry-run":
        return result.stdout
    *assignments, argv = result.stdout.strip().splitlines()
    variables = dict(line.split("=", 1) for line in assignments)
    return {k: shlex.split(v)[0] if v else "" for k, v in variables.items()}, shlex.split(argv)


def release(tmp_path, layout="new", name="2025.2"):
    """A fake AMD install: <root>/<release>/Vivado, or <root>/Vivado/<release> before 2025.1."""
    root = tmp_path / "Xilinx"
    vivado = root / name / "Vivado" if layout == "new" else root / "Vivado" / name
    vivado.mkdir(parents=True)
    (vivado / "settings64.sh").write_text("")
    return root, vivado


def volumes(argv):
    return [argv[i + 1] for i, token in enumerate(argv) if token == "--volume"]


def test_without_tools_only_the_container_is_defined(tmp_path):
    variables, argv = dry_run(tmp_path, "--", "pytest", "-x")
    assert "FINN_XILINX_ROOT" not in variables
    assert not [a for a in argv if a.startswith("XILINX_VIVADO")]
    assert variables["FINN_ROOT"] == str(REPO)
    assert variables["FINN_WORKDIR"] == str(REPO)
    assert variables["FINN_HOME"] == str(tmp_path / "home/.finn")
    assert variables["FINN_UID"] == str(os.getuid())
    assert variables["FINN_IMAGE"] == "finn:dev"
    assert argv[:6] == ["docker", "run", "--rm", "--pull", "never", "--interactive"]
    assert argv[-3:] == ["finn:dev", "pytest", "-x"]
    assert argv[argv.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert argv[argv.index("--workdir") + 1] == str(REPO)
    assert argv[argv.index("--network") + 1] == "bridge"
    assert f"{REPO}:{REPO}" in volumes(argv) and f"FINN_ROOT={REPO}" in argv
    assert (tmp_path / "home/.finn").is_dir() and (tmp_path / "build").is_dir()


@pytest.mark.parametrize("layout", ["new", "old"])
def test_a_sourced_release_mounts_its_install_root(tmp_path, layout):
    root, vivado = release(tmp_path, layout)
    variables, argv = dry_run(tmp_path, env={"XILINX_VIVADO": str(vivado)})
    assert variables["FINN_XILINX_ROOT"] == str(root)
    assert f"{root}:{root}:ro" in volumes(argv) and f"XILINX_VIVADO={vivado}" in argv
    # Unset AMD variables stay unset in the container.
    assert not [a for a in argv if a.startswith("PLATFORM_REPO_PATHS")]


def test_a_release_selected_through_a_symlink_is_mounted_at_both_paths(tmp_path):
    root, vivado = release(tmp_path)
    alias = tmp_path / "site-tools"
    alias.symlink_to(root, target_is_directory=True)
    variables, argv = dry_run(tmp_path, env={"XILINX_VIVADO": str(alias / "2025.2/Vivado")})
    assert variables["FINN_XILINX_ROOT"] == str(root)
    assert f"{alias}:{alias}:ro" in volumes(argv)


def test_a_job_for_run_docker_sh_keeps_its_build_directory_and_workers(tmp_path):
    build = tmp_path / "farm scratch"
    env = {"FINN_BUILD_DIR": "", "FINN_HOST_BUILD_DIR": str(build), "NUM_DEFAULT_WORKERS": "1"}
    warnings = []
    variables, argv = dry_run(tmp_path, "--no-tools", env=env, warnings=warnings)
    assert variables["FINN_BUILD_DIR"] == str(build) and build.is_dir()
    assert f"{build}:{build}" in volumes(argv) and "NUM_DEFAULT_WORKERS=1" in argv
    assert any("FINN_HOST_BUILD_DIR is deprecated" in w for w in warnings)
    # FINN_BUILD_DIR wins.
    variables, _ = dry_run(tmp_path, "--no-tools", env={"FINN_HOST_BUILD_DIR": str(build)})
    assert variables["FINN_BUILD_DIR"] == str(tmp_path / "build")


def test_no_tools_leaves_the_shells_tools_out(tmp_path):
    _, vivado = release(tmp_path)
    variables, argv = dry_run(tmp_path, "--no-tools", env={"XILINX_VIVADO": str(vivado)})
    assert "FINN_XILINX_ROOT" not in variables
    assert not [a for a in argv if a.startswith("XILINX_VIVADO")]


def test_licence_files_and_platforms_are_mounted_servers_are_not(tmp_path):
    _, vivado = release(tmp_path)
    licence = tmp_path / "node.lic"
    licence.write_text("")
    platforms = tmp_path / "platforms"
    platforms.mkdir()
    env = {
        "XILINX_VIVADO": str(vivado),
        "XILINXD_LICENSE_FILE": f"2100@licence-server:{licence}",
        "PLATFORM_REPO_PATHS": str(platforms),
    }
    _, argv = dry_run(tmp_path, env=env)
    mounted = volumes(argv)
    assert f"{licence}:{licence}:ro" in mounted and f"{platforms}:{platforms}:ro" in mounted
    assert not [v for v in mounted if "licence-server" in v]


def test_finns_test_inputs_cross_with_or_without_tools(tmp_path):
    goldens, imagenet = tmp_path / "goldens", tmp_path / "imagenet/val"
    goldens.mkdir()
    imagenet.mkdir(parents=True)
    env = {
        "VERIFICATION_EN": "1",
        "VERIFICATION_IO": str(goldens),
        "IMAGENET_VAL_PATH": str(imagenet),
    }
    _, argv = dry_run(tmp_path, "--no-tools", env=env)
    assert "VERIFICATION_EN=1" in argv and f"VERIFICATION_IO={goldens}" in argv
    assert f"IMAGENET_VAL_PATH={imagenet}" in argv
    assert f"{goldens}:{goldens}:ro" in volumes(argv)
    assert f"{imagenet}:{imagenet}:ro" in volumes(argv)
    # Unset, they stay unset; a path that does not exist is passed on, not mounted.
    _, argv = dry_run(tmp_path, env={"VERIFICATION_IO": str(tmp_path / "none")})
    assert not [a for a in argv if a.startswith(("VERIFICATION_EN", "IMAGENET_VAL_PATH"))]
    assert f"VERIFICATION_IO={tmp_path / 'none'}" in argv
    assert not [v for v in volumes(argv) if "none" in v]


def test_a_workspace_outside_the_checkout_is_mounted(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    variables, argv = dry_run(tmp_path, cwd=work)
    assert variables["FINN_WORKDIR"] == str(work)
    assert f"{work}:{work}" in volumes(argv)


def test_images_and_runtimes(tmp_path):
    variables, _ = dry_run(tmp_path, "--runtime", "xrt")
    assert variables["FINN_IMAGE"] == "finn:dev-xrt"
    variables, _ = dry_run(tmp_path, "--release")
    assert variables["FINN_IMAGE"] == "finn:release"
    variables, argv = dry_run(tmp_path, env={"FINN_IMAGE": "site/finn:abc"})
    assert variables["FINN_IMAGE"] == "site/finn:abc" and argv[-1] == "site/finn:abc"


def test_notebook_publishes_its_ports_and_takes_no_command(tmp_path):
    _, argv = dry_run(tmp_path, "--notebook")
    assert argv[argv.index("--publish") + 1] == "8888:8888"
    assert argv[argv.index("finn:dev") + 1 :][3:5] == ["jupyter", "lab"]
    assert "--notebook takes no command" in dry_run(tmp_path, "--notebook", "--", "bash")


def test_a_worktrees_git_directories_are_mounted(tmp_path):
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if common.returncode != 0 or Path(common.stdout.strip()).is_relative_to(REPO.resolve()):
        pytest.skip("not a worktree checkout")
    _, argv = dry_run(tmp_path)
    git_dir = common.stdout.strip()
    assert f"{git_dir}:{git_dir}" in volumes(argv)


def worktree(tmp_path, common):
    """A worktree of a repository at `common` holding docker/run: its launcher, and the
    git directories it must mount."""
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@localhost"]
    for source in (RUN, RUN.parent / "container.py", REPO / "src/finn/util/paths.py"):
        target = common / source.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
    subprocess.run([*git, "init", "--quiet"], cwd=common, check=True)
    subprocess.run([*git, "add", "."], cwd=common, check=True)
    subprocess.run([*git, "commit", "--quiet", "-m", "fixture"], cwd=common, check=True)
    checkout = tmp_path / "checkout"
    subprocess.run(
        [*git, "worktree", "add", "--quiet", "--detach", checkout], cwd=common, check=True
    )
    return checkout / "docker/run", [common / ".git", common / ".git/worktrees/checkout"]


def test_git_directories_with_spaces_are_mounted_whole(tmp_path):
    run, git_dirs = worktree(tmp_path, tmp_path / "repository with spaces")
    _, argv = dry_run(tmp_path, run=run)
    assert [v for v in volumes(argv) if "/.git" in v] == [f"{d}:{d}" for d in git_dirs]


def test_a_host_without_git_mounts_no_git_directories(tmp_path):
    run, _ = worktree(tmp_path, tmp_path / "repository")
    (tmp_path / "bin").mkdir()
    _, argv = dry_run(tmp_path, run=run, env={"PATH": str(tmp_path / "bin")})
    assert not [v for v in volumes(argv) if "/.git" in v]


# --------------------------------------------------------------------------
# A job's run-docker.sh variables: FINN_XILINX_PATH/VERSION and FINN_DOCKER_EXTRA.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["new", "old"])
def test_a_jobs_install_root_and_release_bring_the_tools_in(tmp_path, layout):
    root, _ = release(tmp_path, layout)
    job = {"FINN_XILINX_PATH": str(root), "FINN_XILINX_VERSION": "2025.2"}
    variables, argv = dry_run(tmp_path, env=job)
    assert variables["FINN_XILINX_ROOT"] == str(root)
    assert f"{root}:{root}:ro" in volumes(argv) and "FINN_XILINX_VERSION=2025.2" in argv
    # A symlinked root is mounted as the job names it, too.
    alias = tmp_path / "site-tools"
    alias.symlink_to(root, target_is_directory=True)
    variables, argv = dry_run(tmp_path, env={**job, "FINN_XILINX_PATH": str(alias)})
    assert variables["FINN_XILINX_ROOT"] == str(root)
    assert f"{alias}:{alias}:ro" in volumes(argv)


def test_xilinx_vivado_wins_and_a_missing_install_root_stops(tmp_path):
    root, vivado = release(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    variables, _ = dry_run(
        tmp_path,
        env={
            "XILINX_VIVADO": str(vivado),
            "FINN_XILINX_PATH": str(other),
            "FINN_XILINX_VERSION": "x",
        },
    )
    assert variables["FINN_XILINX_ROOT"] == str(root)
    error = dry_run(
        tmp_path, env={"FINN_XILINX_PATH": str(tmp_path / "none"), "FINN_XILINX_VERSION": "2025.2"}
    )
    assert "FINN_XILINX_PATH=" in error and "is not a directory" in error
    # Only the path, or only the release, brings no tools in.
    variables, _ = dry_run(tmp_path, env={"FINN_XILINX_PATH": str(root)})
    assert "FINN_XILINX_ROOT" not in variables


def test_the_host_name(tmp_path):
    variables, argv = dry_run(tmp_path, "--hostname", "agent7")
    assert variables["FINN_HOSTNAME"] == "agent7"
    assert argv[argv.index("--hostname") + 1] == "agent7"
    variables, argv = dry_run(tmp_path)
    assert "FINN_HOSTNAME" not in variables and "--hostname" not in argv


# The FINN job's FINN_DOCKER_EXTRA (CSE jenkins-deploy, jobs/finn.dsl), as it sets it.
JOB_EXTRA = (
    " -v /proj/xbuilds/licenses:/proj/xbuilds/licenses"
    " -e XILINXD_LICENSE_FILE=/proj/xbuilds/licenses"
    " --network=host"
    " -v /group/cdc_ir/members_noer/cse_jenkins/finn-lsf/current:/opt/finn-lsf:ro"
    " -v /group/cdc_ir:/group/cdc_ir"
    " -v /group/sw:/group/sw:ro"
    " -v /group/xirfarm:/group/xirfarm:ro"
    " -v /tool/sysadmin:/tool/sysadmin:ro"
    " -v /tools/local:/tools/local:ro"
    " -e FINN_XILINX_VERSION=2024.2"
    " -e LSF_XSITE=xir"
    " -e FINN_USE_LSF=1"
    " -e BASH_ENV=/opt/finn-lsf/enable.sh"
    " -e FINN_TOOL_DIR_OVERRIDE=/opt/finn-lsf/shim"
    " -e LSF_QUEUE=bigmem"
    " -e FINN_LSF_NFS_STAGING=/group/cdc_ir/members_noer/cse_jenkins/lsf_vivado_staging "
)


def test_the_jobs_extra_goes_to_docker_run_as_given(tmp_path):
    root, _ = release(tmp_path, "old", "2024.2")
    caches = tmp_path / "caches"
    warnings = []
    variables, argv = dry_run(
        tmp_path,
        "--hostname",
        "agent7",
        "--volume",
        f"{caches}:/finn_cache",
        "--env",
        "TORCH_HOME=/finn_cache/torch",
        "--",
        "bash",
        "run-tests.sh",
        env={
            "FINN_DOCKER_EXTRA": JOB_EXTRA,
            "FINN_XILINX_PATH": str(root),
            "FINN_XILINX_VERSION": "2024.2",
        },
        warnings=warnings,
    )
    assert warnings == [
        "docker/run: FINN_DOCKER_EXTRA is deprecated: a site file in FINN_SITE replaces it "
        '(docker/README.md, "Site settings")'
    ]
    extra = shlex.split(JOB_EXTRA)
    assert argv[:2] == ["docker", "run"] and argv[-3:] == ["finn:dev", "bash", "run-tests.sh"]
    at = argv.index("--network=host") - 4
    assert argv[at : at + len(extra)] == extra
    own, after = argv[:at], argv[at + len(extra) :]
    # docker/run's own definition first: the checkout, the install root at its own path,
    # the job's names for the release; the network is the job's (docker run would join
    # both).
    assert f"{REPO}:{REPO}" in own and f"{root}:{root}:ro" in own
    assert f"FINN_XILINX_PATH={root}" in own and "--network" not in own
    assert own[own.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    # The pipeline's host name, caches and variables after the job's, as upstream's.
    assert after[:4] == ["--hostname", "agent7", "--volume", f"{caches}:/finn_cache"]
    assert after[-5:-3] == ["--env", "TORCH_HOME=/finn_cache/torch"]


# --------------------------------------------------------------------------
# A site file (FINN_SITE): an LSF kit's settings, as the kit ships them.
# --------------------------------------------------------------------------

KIT_SITE = """\
# The kit's settings for FINN's container.
[container]
network = host
mounts =
    {site}:/opt/finn-lsf:ro
    LICENCES:ro
    GROUP
pass = LSF_QUEUE

[env]
XILINXD_LICENSE_FILE = LICENCES
LSF_XSITE = xir
FINN_USE_LSF = 1
LSF_QUEUE = bigmem

[tools]
dir = /opt/finn-lsf/shim
remote = nfs nfs4
"""


def filesystem(path):
    """The filesystem type of path, as the launch check reads it."""
    found = subprocess.run(
        ["stat", "--file-system", "--format", "%T", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return found.stdout.strip()


def kit(tmp_path, text=KIT_SITE):
    """A kit released under a version directory and selected through `current`, as
    finn-lsf-sync deploys it: (the site file through `current`, the version directory,
    the licence and group directories)."""
    version = tmp_path / "finn-lsf" / "v7"
    (version / "shim").mkdir(parents=True)
    (tmp_path / "finn-lsf" / "current").symlink_to("v7")
    licences, group = tmp_path / "licences", tmp_path / "group"
    licences.mkdir()
    group.mkdir()
    text = text.replace("LICENCES", str(licences)).replace("GROUP", str(group))
    (version / "finn-site.conf").write_text(text)
    return tmp_path / "finn-lsf/current/finn-site.conf", version, licences, group


def test_a_site_file_brings_the_kits_settings(tmp_path):
    root, _ = release(tmp_path, "old", "2024.2")
    local = KIT_SITE.replace("nfs nfs4", f"{filesystem(tmp_path)} {filesystem(REPO)}")
    site, version, licences, group = kit(tmp_path, local)
    warnings = []
    job = {
        "FINN_SITE": str(site),
        "FINN_XILINX_PATH": str(root),
        "FINN_XILINX_VERSION": "2024.2",
        "LSF_QUEUE": "medium",
        "FINN_DOCKER_EXTRA": "--network bridge -e IGNORED=1",
    }
    _, argv = dry_run(tmp_path, "--hostname", "agent7", "--", "true", env=job, warnings=warnings)
    assert warnings == [
        "docker/run: FINN_DOCKER_EXTRA is ignored: FINN_SITE names the site's settings"
    ]
    assert "IGNORED=1" not in argv
    # The site's network replaces FINN's; the kit is mounted by its version, resolved once.
    assert argv.count("--network") == 1 and argv[argv.index("--network") + 1] == "host"
    assert f"{version}:/opt/finn-lsf:ro" in volumes(argv)
    assert f"{licences}:{licences}:ro" in volumes(argv) and f"{group}:{group}" in volumes(argv)
    # The job's queue over the file's; the wrappers come with the tools.
    assert "LSF_QUEUE=medium" in argv and "LSF_QUEUE=bigmem" not in argv
    assert "FINN_TOOL_DIR_OVERRIDE=/opt/finn-lsf/shim" in argv and "LSF_XSITE=xir" in argv
    # docker/run's own arguments still come last.
    assert argv[argv.index("--hostname") + 1] == "agent7"
    assert argv.index("--hostname") > argv.index("LSF_XSITE=xir")
    # Without the tools, the variables and mounts apply, the wrappers do not.
    _, argv = dry_run(tmp_path, "--no-tools", env={"FINN_SITE": str(site)})
    assert "LSF_XSITE=xir" in argv
    assert not [a for a in argv if a.startswith("FINN_TOOL_DIR_OVERRIDE")]


def test_a_site_whose_tools_run_elsewhere_needs_shared_storage(tmp_path):
    root, _ = release(tmp_path)
    tools = {"FINN_XILINX_PATH": str(root), "FINN_XILINX_VERSION": "2025.2"}
    site, *_ = kit(tmp_path)
    error = dry_run(tmp_path, env={**tools, "FINN_SITE": str(site)})
    # Every path off the site's filesystems is named; which ones depends on where the
    # checkout and the temporary directory live (a CI checkout is on NFS already).
    paths = {
        "FINN_ROOT": REPO,
        "FINN_HOME": tmp_path / "home/.finn",
        "FINN_BUILD_DIR": tmp_path / "build",
    }
    (tmp_path / "home/.finn").mkdir(parents=True, exist_ok=True)
    (tmp_path / "build").mkdir(exist_ok=True)
    unseen = {name: path for name, path in paths.items() if filesystem(path) not in ("nfs", "nfs4")}
    if not unseen:
        pytest.skip("checkout and temporary directory are both on NFS")
    for name, path in unseen.items():
        assert f"{name}={path} is on {filesystem(path)}" in error
    assert "hosts that see only nfs, nfs4" in error
    # Without the tools nothing runs elsewhere.
    assert dry_run(tmp_path, "--no-tools", env={**tools, "FINN_SITE": str(site)})[1]
    # On filesystems the hosts see, it starts.
    shared = f"nfs {filesystem(tmp_path)} {filesystem(REPO)}"
    site, *_ = kit(tmp_path / "shared", KIT_SITE.replace("nfs nfs4", shared))
    assert dry_run(tmp_path, env={**tools, "FINN_SITE": str(site)})[1]
    # The release image's own FINN is inside it, where those hosts cannot look: named
    # by --release, or any image whose environment says so.
    error = dry_run(tmp_path, "--release", env={**tools, "FINN_SITE": str(site)})
    assert "cannot see FINN's own RTL and HLS sources inside the release image" in error
    bin_dir = tmp_path / "fake-docker"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        '#!/bin/sh\n[ "$1 $2" = "image inspect" ] && [ "$5" = site/finn:abc ] '
        '&& echo \'["PATH=/usr/bin","FINN_RELEASE=1"]\' && exit 0\nexit 1\n'
    )
    (bin_dir / "docker").chmod(0o755)
    env = {**tools, "FINN_SITE": str(site), "FINN_IMAGE": "site/finn:abc"}
    env["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    assert "inside the release image" in dry_run(tmp_path, env=env)
    assert dry_run(tmp_path, env={**env, "FINN_IMAGE": "site/finn:dev"})[1]
    # An image without an environment has no release marker.
    (bin_dir / "docker").write_text("#!/bin/sh\necho null\n")
    assert dry_run(tmp_path, env=env)[1]
    # FINN_HOME on a filesystem the hosts do not see (the memory filesystem).
    if Path("/dev/shm").is_dir() and filesystem("/dev/shm") not in shared.split():
        home = Path(tempfile.mkdtemp(dir="/dev/shm"))
        try:
            error = dry_run(tmp_path, env={**tools, "FINN_SITE": str(site), "FINN_HOME": str(home)})
            assert f"FINN_HOME={home} is on {filesystem(home)}" in error
        finally:
            shutil.rmtree(home)


@pytest.mark.parametrize(
    "change, message",
    [
        (("[tools]", "[tool]"), "unknown section [tool]"),
        (("pass = LSF_QUEUE", "passes = LSF_QUEUE"), "unknown key in [container]: passes"),
        (("LSF_XSITE = xir", "BASH_ENV = /opt/finn-lsf/enable.sh"), "[env] sets BASH_ENV"),
        (("    GROUP\n", "    /nonexistent/dir\n"), "the mount source /nonexistent/dir"),
        (("    GROUP\n", "    relative/dir\n"), "not SOURCE[:TARGET][:ro|rw]: relative/dir"),
        (("    GROUP\n", "    GROUP\n    /tmp:/opt/finn-lsf\n"), "two mounts on /opt/finn-lsf"),
        (
            ("    GROUP\n", "    GROUP\n    /tmp:/x/../opt/finn-lsf/\n"),
            "two mounts on /opt/finn-lsf",
        ),
        (
            ("LSF_XSITE = xir", "FINN_BUILD_DIR = /elsewhere"),
            "[env] sets FINN_BUILD_DIR: set it on",
        ),
        (("pass = LSF_QUEUE", "pass = LSF_QUEUE BASH_ENV"), "pass names BASH_ENV: it would"),
        (("pass = LSF_QUEUE", "pass = FINN_HOME"), "pass names FINN_HOME: set it on the host"),
    ],
)
def test_a_site_file_docker_run_cannot_use_stops_it(tmp_path, change, message):
    site, *_ = kit(tmp_path, KIT_SITE.replace(*change))
    error = dry_run(tmp_path, env={"FINN_SITE": str(site)})
    assert message in error and f"FINN_SITE={site.resolve()}" in error
    assert "No such file" in dry_run(tmp_path, env={"FINN_SITE": str(tmp_path / "none")})


def test_a_site_file_that_does_not_parse_is_named_by_line_never_quoted(tmp_path):
    site, *_ = kit(tmp_path, KIT_SITE.replace("LSF_XSITE = xir", "LIC 2100@secret-server"))
    for command in ("--dry-run", "--explain-site"):
        error = dry_run(tmp_path, env={"FINN_SITE": str(site)}, command=command)
        assert "is not NAME = VALUE" in error and "secret" not in error
    site.unlink()
    site.write_text("LIC = 2100@secret-server\n[container]\n")
    error = dry_run(tmp_path, env={"FINN_SITE": str(site)})
    assert "line 1 comes before any [section]" in error and "secret" not in error


def test_each_target_is_mounted_once(tmp_path):
    root, _ = release(tmp_path)
    site, version, licences, group = kit(tmp_path, KIT_SITE.replace("nfs nfs4", "any"))
    work = tmp_path / "project"
    work.mkdir()
    # The host also names the site's licence directory, and the working directory: the
    # site's mount wins, docker/run's own gives way.
    env = {"FINN_SITE": str(site), "XILINXD_LICENSE_FILE": str(licences)}
    _, argv = dry_run(tmp_path, "--no-tools", "-v", f"{work}:{work}", env=env, cwd=work)
    mounted = [v.split(":")[1] for v in volumes(argv)]
    assert len(mounted) == len(set(mounted))
    assert f"{licences}:{licences}:ro" in volumes(argv) and f"{work}:{work}" in volumes(argv)
    # FINN_HOME and the build directory the same: mounted once.
    _, argv = dry_run(tmp_path, env={"FINN_HOME": str(work), "FINN_BUILD_DIR": str(work)})
    assert volumes(argv).count(f"{work}:{work}") == 1
    # A requested mount on a target the site mounts stops docker/run.
    error = dry_run(tmp_path, "--no-tools", "-v", f"{work}:{group}", env=env)
    assert f"--volume {work}:{group}: {group} is already mounted" in error
    for alias in (f"{group}/", f"/{group}", f"{group}/../{group.name}"):
        error = dry_run(tmp_path, "--no-tools", "-v", f"{work}:{alias}", env=env)
        assert f"--volume {work}:{alias}: {group} is already mounted" in error


def test_a_site_file_is_read_once_through_its_link(tmp_path):
    site, version, *_ = kit(tmp_path)
    # Another version, promoted after docker/run resolved the link, cannot mix in.
    other = version.parent / "v8"
    other.mkdir()
    (other / "finn-site.conf").write_text("[env]\nLSF_XSITE = other\n")
    _, argv = dry_run(tmp_path, "--no-tools", env={"FINN_SITE": str(site)})
    assert f"{version}:/opt/finn-lsf:ro" in volumes(argv) and "LSF_XSITE=xir" in argv


def test_the_paths_docker_run_mounts_come_from_the_shell(tmp_path):
    for name in ("FINN_ROOT", "FINN_HOME", "FINN_BUILD_DIR"):
        error = dry_run(tmp_path, "--env", f"{name}=/dev/shm/elsewhere")
        assert f"--env {name}: set it in the shell instead" in error


def test_explain_site_runs_nothing_and_shows_no_values(tmp_path):
    def explain(**env):
        return dry_run(tmp_path, env=env, command="--explain-site").strip()

    site, version, *_ = kit(tmp_path)
    assert explain(FINN_SITE=str(site)) == (
        f"FINN_SITE: {version}/finn-site.conf: 3 mounts, 4 variables; "
        "tools run on hosts that see nfs, nfs4"
    )
    assert explain(FINN_SITE=str(site), FINN_DOCKER_EXTRA="-e A=1").endswith(
        "; FINN_DOCKER_EXTRA is ignored"
    )
    out = explain(FINN_DOCKER_EXTRA="-e LIC=2100@secret --network host")
    assert out == "FINN_DOCKER_EXTRA: 4 arguments, appended as given (deprecated)"
    assert explain() == "no site settings"
    out = explain(FINN_DOCKER_EXTRA="-e 'LIC=2100@secret")
    assert "does not split as shell words" in out and "secret" not in out
