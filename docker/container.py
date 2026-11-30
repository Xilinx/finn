# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""FINN's container, as docker/run starts it with plain `docker run`, and a site's
settings for it: a site file named by FINN_SITE (site_arguments), or, deprecated,
FINN_DOCKER_EXTRA, run-docker.sh's extra `docker run` arguments, passed as given.

definition() is also compose.yaml's service (with compose.tools.yaml's additions
when the AMD tools come in), for tools that start FINN's container with Compose:
tests/docker_scripts/test_definition.py compares it with `docker compose config`
wherever Compose is installed, so that a change to either shows as a failure.
"""
import configparser
import os
import posixpath
import shlex
from pathlib import Path

VARIABLE = "FINN_DOCKER_EXTRA"
SITE = "FINN_SITE"

# Host variables the container takes when they are set: AMD's when the tools come in
# (compose.tools.yaml's environment), and FINN's test inputs always (compose.yaml's).
# Those in PATHS are also mounted, read-only at their own paths (path_volumes).
TOOL_VARIABLES = (
    "XILINX_VIVADO",
    "FINN_XILINX_PATH",
    "FINN_XILINX_VERSION",
    "XILINXD_LICENSE_FILE",
    "LM_LICENSE_FILE",
    "PLATFORM_REPO_PATHS",
    "FINN_TOOL_DIR_OVERRIDE",
)
TEST_VARIABLES = ("VERIFICATION_EN", "VERIFICATION_IO", "IMAGENET_VAL_PATH")
PATHS = (
    "XILINXD_LICENSE_FILE",
    "LM_LICENSE_FILE",
    "PLATFORM_REPO_PATHS",
    "FINN_TOOL_DIR_OVERRIDE",
    "VERIFICATION_IO",
    "IMAGENET_VAL_PATH",
)


class ContainerError(Exception):
    """Site settings, or a definition, docker/run cannot start a container from."""


def split(value):
    """FINN_DOCKER_EXTRA's arguments, split as shell words."""
    try:
        return shlex.split(value)
    except ValueError as error:
        # shlex names the fault ("No closing quotation"), not the text.
        raise ContainerError(f"{VARIABLE} does not split as shell words: {error}") from None


def explain(environ):
    """One line on the site settings docker/run applies, without their values."""
    path, extra = environ.get(SITE), environ.get(VARIABLE, "")
    if path:
        path = Path(path).resolve()
        site = read_site(path)
        mounts = len(_lines(site.get("container", "mounts", fallback="")))
        tools = site.get("tools", "remote", fallback="").split()
        return (
            f"{SITE}: {path}: {mounts} mounts, "
            f"{len(site['env']) if site.has_section('env') else 0} variables; "
            + (f"tools run on hosts that see {', '.join(tools)}" if tools else "tools run here")
            + (f"; {VARIABLE} is ignored" if extra.strip() else "")
        )
    if extra.strip():
        return f"{VARIABLE}: {len(split(extra))} arguments, appended as given (deprecated)"
    return "no site settings"


# --------------------------------------------------------------------------
# The site file: INI, so that any host Python reads it.
#
#   [container]
#   network = host
#   mounts =                     # SOURCE[:TARGET][:ro|rw], one per line; {site} is
#       {site}:/opt/kit:ro       # this file's directory, symlinks resolved
#       /proj/licences:ro
#   pass = LSF_QUEUE             # host variables passed on when set, over [env]'s
#   [env]
#   NAME = value
#   [tools]                      # applies when the AMD tools come in
#   dir = /opt/kit/shim          # wrappers, first on PATH (FINN_TOOL_DIR_OVERRIDE)
#   remote = nfs nfs4            # the wrapped tools run on hosts that see only these
#                                # filesystem types: FINN_HOME and the build
#                                # directory must be on one of them
# --------------------------------------------------------------------------

_KEYS = {"container": {"network", "mounts", "pass"}, "env": None, "tools": {"dir", "remote"}}
# Variables docker/run sets itself, from the host, which a site may neither set nor pass:
# the paths it mounts and checks, the caller's name, the shell setup, and the wrapper
# directory, which [tools] dir names.
RESERVED = {
    "BASH_ENV": "it would replace the container's own; [tools] dir puts wrappers first on PATH",
    "FINN_TOOL_DIR_OVERRIDE": "[tools] dir names it",
    "FINN_ROOT": "docker/run sets it from the checkout",
    "FINN_HOME": "set it on the host, where docker/run mounts and checks it",
    "FINN_BUILD_DIR": "set it on the host, where docker/run mounts and checks it",
    "USER": "docker/run sets it from the caller",
}


def _target(path):
    """A mount target as Docker compares them (Go's path.Clean): /data/, //data and
    /x/../data are /data. (posixpath.normpath keeps exactly two leading slashes.)"""
    cleaned = posixpath.normpath(path)
    return "/" + cleaned.lstrip("/") if cleaned.startswith("/") else cleaned


def _lines(value):
    return [line.strip() for line in value.splitlines() if line.strip()]


def read_site(path):
    """The parsed site file, checked for unknown sections and keys."""
    parser = configparser.ConfigParser(
        interpolation=None,
        delimiters=("=",),
        inline_comment_prefixes=("#",),
        default_section="\0",
        strict=True,
    )
    parser.optionxform = str
    try:
        with open(path) as handle:
            parser.read_file(handle)
    except OSError as error:
        raise ContainerError(f"{SITE}={path}: {error.strerror}") from None
    except configparser.Error as error:
        raise ContainerError(f"{SITE}={path}: {_fault(error)}") from None
    for section in parser.sections():
        if section not in _KEYS:
            raise ContainerError(f"{SITE}={path}: unknown section [{section}]")
        unknown = set(parser[section]) - (_KEYS[section] or set(parser[section]))
        if unknown:
            raise ContainerError(f"{SITE}={path}: unknown key in [{section}]: {min(unknown)}")
    named = [("[env] sets", name) for name in (parser["env"] if parser.has_section("env") else ())]
    named += [("pass names", name) for name in parser.get("container", "pass", fallback="").split()]
    for how, name in named:
        if name in RESERVED:
            raise ContainerError(f"{SITE}={path}: {how} {name}: {RESERVED[name]}")
    return parser


def _fault(error):
    """What is wrong with a site file, by line and name, never quoting a line: one may
    hold a credential."""
    if isinstance(error, configparser.MissingSectionHeaderError):
        return f"line {error.lineno} comes before any [section]"
    if isinstance(error, configparser.ParsingError):
        return "line " + ", ".join(str(n) for n, _ in error.errors) + " is not NAME = VALUE"
    if isinstance(error, configparser.DuplicateSectionError):
        return f"line {error.lineno}: [{error.section}] appears twice"
    if isinstance(error, configparser.DuplicateOptionError):
        return f"line {error.lineno}: {error.option} appears twice in [{error.section}]"
    return type(error).__name__


def site_arguments(path, environ, tools):
    """The site file's `docker run` arguments, and the filesystem types its tools'
    hosts see when they run elsewhere (empty: here). tools: whether the AMD tools come
    in."""
    # Resolved once: a `current` link moved meanwhile cannot mix one version's settings
    # with another's directory.
    path = Path(path).resolve()
    site = read_site(path)
    directory = str(path.parent)
    arguments, targets = [], set()
    network = site.get("container", "network", fallback="")
    if network:
        arguments += ["--network", network]
    for line in _lines(site.get("container", "mounts", fallback="")):
        parts = line.replace("{site}", directory).split(":")
        mode = parts.pop() if parts[-1] in ("ro", "rw") else ""
        if len(parts) not in (1, 2) or not all(p.startswith("/") for p in parts):
            raise ContainerError(f"{SITE}={path}: not SOURCE[:TARGET][:ro|rw]: {line}")
        if not os.path.exists(parts[0]):
            raise ContainerError(f"{SITE}={path}: the mount source {parts[0]} does not exist")
        if _target(parts[-1]) in targets:
            raise ContainerError(f"{SITE}={path}: two mounts on {_target(parts[-1])}")
        targets.add(_target(parts[-1]))
        arguments += ["--volume", ":".join([parts[0], parts[-1]] + ([mode] if mode else []))]
    env = dict(site["env"]) if site.has_section("env") else {}
    for name in site.get("container", "pass", fallback="").split():
        if name in environ:
            env[name] = environ[name]
    remote = []
    if tools and site.has_section("tools"):
        if site.get("tools", "dir", fallback=""):
            env["FINN_TOOL_DIR_OVERRIDE"] = site["tools"]["dir"]
        remote = site.get("tools", "remote", fallback="").split()
    for name, value in env.items():
        arguments += ["--env", f"{name}={value}"]
    return arguments, remote


def path_volumes(env, names):
    """Read-only mounts for the paths the named variables hold: each absolute path in
    the colon-separated value that exists on the host (a port@host licence server
    needs none)."""
    volumes = []
    for name in names:
        if name not in PATHS:
            continue
        for path in (env.get(name) or "").split(":"):
            volume = f"{path}:{path}:ro"
            if path.startswith("/") and os.path.exists(path) and volume not in volumes:
                volumes.append(volume)
    return volumes


# --------------------------------------------------------------------------
# compose.yaml and compose.tools.yaml, as `docker compose config` renders them.
# --------------------------------------------------------------------------


def _value(env, name, default):
    """${name:-default}"""
    return env.get(name) or default


def _bind(path, read_only=False):
    volume = {"type": "bind", "source": path, "target": path, "bind": {}}
    if read_only:
        volume["read_only"] = True
    return volume


def definition(env, service="finn", tools=False):
    """The service, from docker/run's variables, as Compose would render it."""
    root = _value(env, "FINN_ROOT", env.get("PWD", ""))
    home = _value(env, "FINN_HOME", f"{env.get('HOME', '')}/.finn")
    build = _value(env, "FINN_BUILD_DIR", f"/tmp/finn_build_{_value(env, 'FINN_UID', '1000')}")
    rendered = {
        "command": None,
        "entrypoint": None,
        "environment": {
            "USER": _value(env, "USER", "finn"),
            "FINN_ROOT": root,
            "FINN_HOME": home,
            "FINN_BUILD_DIR": build,
            **{name: env.get(name) for name in TEST_VARIABLES},
        },
        "image": _value(env, "FINN_IMAGE", "finn:dev"),
        "init": False,
        "network_mode": "bridge",
        "platform": "linux/amd64",
        "user": f"{_value(env, 'FINN_UID', '1000')}:{_value(env, 'FINN_GID', '1000')}",
        "volumes": [_bind(root), _bind(home), _bind(build)],
        "working_dir": _value(env, "FINN_WORKDIR", root),
    }
    # Compose drops an empty hostname.
    if env.get("FINN_HOSTNAME"):
        rendered["hostname"] = env["FINN_HOSTNAME"]
    if tools:
        if not env.get("FINN_XILINX_ROOT"):
            raise ContainerError("FINN_XILINX_ROOT is not set")
        rendered["environment"].update({name: env.get(name) for name in TOOL_VARIABLES})
        rendered["volumes"].append(_bind(env["FINN_XILINX_ROOT"], read_only=True))
    if service == "notebook":
        jupyter, netron = _value(env, "JUPYTER_PORT", "8888"), _value(env, "NETRON_PORT", "8081")
        rendered["command"] = [
            "env",
            "NETRON_ADDRESS=0.0.0.0",
            f"NETRON_PORT={netron}",
            "jupyter",
            "lab",
            "--no-browser",
            "--ip=0.0.0.0",
            "--port",
            jupyter,
            "notebooks",
        ]
        rendered["ports"] = [
            {"mode": "ingress", "protocol": "tcp", "published": jupyter, "target": int(jupyter)},
            {
                "mode": "ingress",
                "host_ip": "127.0.0.1",
                "protocol": "tcp",
                "published": netron,
                "target": int(netron),
            },
        ]
        rendered["profiles"] = ["notebook"]
    return rendered


# --------------------------------------------------------------------------
# docker run.
# --------------------------------------------------------------------------


def _volume_flag(volume):
    spec = f"{volume['source']}:{volume['target']}"
    return spec + ":ro" if volume.get("read_only") else spec


def _port_flag(port):
    host = f"{port['host_ip']}:" if port.get("host_ip") else ""
    published = f"{port['published']}:" if port.get("published") else ""
    return f"{host}{published}{port['target']}"


def service_flags(service):
    """docker run flags for a rendered service; a key without one stops the launch
    rather than being dropped."""
    argv = []
    for key, value in service.items():
        if key in ("image", "command", "profiles") or (key == "entrypoint" and value is None):
            continue
        if key == "environment":
            for name, setting in value.items():
                # None: named without a value, and unset in docker/run's environment.
                if setting is not None:
                    argv += ["--env", f"{name}={setting}"]
        elif key == "volumes":
            for volume in value:
                argv += ["--volume", _volume_flag(volume)]
        elif key == "ports":
            for port in value:
                argv += ["--publish", _port_flag(port)]
        elif key == "init":
            if value:
                argv.append("--init")
        elif key in ("platform", "user", "hostname"):
            argv += [f"--{key}", str(value)]
        elif key == "working_dir":
            argv += ["--workdir", str(value)]
        elif key == "network_mode":
            argv += ["--network", str(value)]
        else:
            raise ContainerError(f"the service key {key!r} has no docker run flag in docker/run")
    return argv


def claimed(tokens):
    """The network flag and the mount targets in the site's arguments. docker run takes
    the last of most flags, but joins every --network and refuses two mounts on one
    target, so docker/run's own definition yields these to them."""
    network, targets = False, set()
    for i, token in enumerate(tokens):
        name, attached, value = token.partition("=")
        if name in ("--network", "--net"):
            network = True
        elif name in ("-v", "--volume") and (attached or i + 1 < len(tokens)):
            parts = (value if attached else tokens[i + 1]).split(":")
            if len(parts) > 1:
                targets.add(_target(parts[1]))
    return network, targets


def docker_run(service, tokens, volumes, variables, command, terminal, requested=()):
    """The docker run command, in run-docker.sh's order: docker/run's own definition,
    the site's arguments (the site file's, or FINN_DOCKER_EXTRA as given), then what the
    caller of docker/run adds (its host name, --volume and --env, so these win), the
    image and the command.

    docker run refuses two mounts on one target, so each target is mounted once: the
    site's first, then the definition's, then docker/run's own volumes, of which those
    the caller requested (--volume) may not take a target already mounted."""
    network, targets = claimed(tokens)
    own = {k: v for k, v in service.items() if k != "hostname"}
    if network:
        own.pop("network_mode", None)
    # The definition's own may repeat one (FINN_HOME inside the build directory's path,
    # or the same directory twice): the first stays.
    own["volumes"] = []
    for volume in service["volumes"]:
        if _target(volume["target"]) not in targets:
            targets.add(_target(volume["target"]))
            own["volumes"].append(volume)
    kept = []
    for volume in volumes:
        parts = volume.split(":")
        target = _target(parts[1] if len(parts) > 1 else parts[0])
        if target in targets:
            if volume in requested and volume not in kept:
                raise ContainerError(f"--volume {volume}: {target} is already mounted")
            continue
        targets.add(target)
        kept.append(volume)
    volumes = kept
    argv = ["docker", "run", "--rm", "--pull", "never", "--interactive"]
    if terminal:
        argv.append("--tty")
    argv += service_flags(own)
    argv += tokens
    if service.get("hostname"):
        argv += ["--hostname", service["hostname"]]
    for volume in volumes:
        argv += ["--volume", volume]
    for variable in variables:
        argv += ["--env", variable]
    argv.append(service["image"])
    argv += command or (service["command"] or [])
    return argv
