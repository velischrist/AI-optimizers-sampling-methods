"""Local, network-isolated Bash for a candidate's sanitized analysis files."""

from collections.abc import Mapping
from contextlib import contextmanager
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time


DEFAULT_IMAGE = "python:3.12.16-slim-bookworm"
FILE_LIMIT = 1024 * 1024
DIRECT_FILE_LIMIT = 64 * 1024
COMMAND_LIMIT = 8192


class SandboxError(RuntimeError):
    """A tool action could not be completed inside the sandbox."""


class SandboxUnavailable(SandboxError):
    """The required container isolation could not be established or verified."""


def _parts(path):
    if not isinstance(path, str) or not path or len(path) > 500 or "\\" in path or "\0" in path:
        raise SandboxError("Use a relative workspace file path.")
    parts = path.removeprefix("./").split("/")
    if len(parts) > 12 or any(part in ("", ".", "..") for part in parts):
        raise SandboxError("Use a relative workspace file path without parent components.")
    return parts


@contextmanager
def _parent(root, parts, *, create=False):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts[:-1]:
            if create:
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


def _regular(info):
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _docker_command():
    executable = shutil.which("docker")
    sockets = [Path.home() / ".docker/run/docker.sock", Path("/var/run/docker.sock")]
    socket = next((path for path in sockets if path.is_socket()), None)
    if not executable or socket is None:
        raise SandboxUnavailable("A local Docker daemon is required for Bash.")
    return [executable, "--host", "unix://" + str(socket)]


def _docker_env():
    return {"HOME": str(Path.home()), "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"}


def _docker_control(command):
    try:
        return subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=_docker_env(), timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SandboxUnavailable("The local Docker daemon could not complete a control command.") from error


def _bounded_attach(command, seconds, byte_limit):
    deadline = time.monotonic() + seconds
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    used = 0
    timed_out = output_truncated = False
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=_docker_env(), start_new_session=True,
    )
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                remaining = deadline - time.monotonic()
                events = selector.select(remaining) if remaining > 0 else []
                if not events:
                    timed_out = True
                    break
                for key, _ in events:
                    chunk = os.read(key.fd, min(4096, byte_limit - used + 1))
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    room = byte_limit - used
                    buffers[key.data].extend(chunk[:room])
                    used += min(len(chunk), room)
                    if len(chunk) > room:
                        output_truncated = True
                        break
                if output_truncated:
                    break
        if not (timed_out or output_truncated):
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        process.stdout.close()
        process.stderr.close()
    return {
        "exit_code": None if timed_out or output_truncated else process.returncode,
        "stdout": buffers["stdout"].decode("utf-8", errors="ignore"),
        "stderr": buffers["stderr"].decode("utf-8", errors="ignore"),
        "timed_out": timed_out,
        "output_truncated": output_truncated,
    }


class AnalysisSandbox:
    """Per-candidate Bash session with immutable input and a scratch workspace.

    Map file names to UTF-8 text in `initial_files`. They appear below
    `input/`. Shell commands run in `/workspace` and share scratch files.
    The context manager deletes the session after the candidate is done.
    """

    def __init__(self, initial_files: Mapping[str, str], *, timeout=4.0, max_output_bytes=8192, image=DEFAULT_IMAGE):
        if not 0 < timeout <= 20 or not 1 <= max_output_bytes <= 64 * 1024:
            raise ValueError("Sandbox limits must be positive and within the supported range.")
        self._initial = initial_files
        self._timeout = timeout
        self._max_output = max_output_bytes
        self._image = image
        self._temp = None
        self._docker = None
        self._image_id = None
        self._lock = threading.Lock()

    @property
    def image_id(self):
        return self._image_id

    def __enter__(self):
        if self._temp is not None:
            raise SandboxError("The sandbox session is already open.")
        self._temp = tempfile.TemporaryDirectory(prefix="gepa-analysis-")
        host = Path(self._temp.name).resolve()
        self._input = host / "evidence"
        self._scratch = host / "scratch"
        self._input.mkdir()
        self._scratch.mkdir()
        (self._scratch / "input").mkdir()
        if os.getuid() == 0:
            self._scratch.chmod(0o777)
        try:
            total = 0
            for path, text in self._initial.items():
                parts = _parts(path)
                if not isinstance(text, str):
                    raise SandboxError("Sandbox evidence must be UTF-8 text.")
                data = text.encode("utf-8")
                total += len(data)
                if total > FILE_LIMIT:
                    raise SandboxError("Sandbox evidence exceeds the byte allowance.")
                file = self._input.joinpath(*parts)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        with self._lock:
            if self._temp is not None:
                self._temp.cleanup()
                self._temp = None

    def _ensure_open(self):
        if self._temp is None:
            raise SandboxError("Use the sandbox inside its context manager.")

    def read(self, path):
        parts = _parts(path)
        with self._lock:
            self._ensure_open()
            root = self._scratch
            if parts[0] == "input":
                root, parts = self._input, parts[1:]
                if not parts:
                    raise SandboxError("Read an input file, not the input directory.")
            try:
                with _parent(root, parts) as (fd, name):
                    stream = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                    with os.fdopen(stream, "rb") as source:
                        if not _regular(os.fstat(source.fileno())):
                            raise SandboxError("Read requires a regular, unlinked workspace file.")
                        data = source.read(DIRECT_FILE_LIMIT + 1)
                if len(data) > DIRECT_FILE_LIMIT:
                    raise SandboxError("Read limit exceeded. Use Bash to print a file slice.")
                return data.decode("utf-8")
            except (OSError, UnicodeError) as error:
                raise SandboxError("Could not read a regular UTF-8 workspace file.") from error

    def write(self, path, text):
        parts = _parts(path)
        if parts[0] == "input":
            raise SandboxError("Input evidence is read-only.")
        if not isinstance(text, str) or len(text.encode("utf-8")) > DIRECT_FILE_LIMIT:
            raise SandboxError("Write requires text within the direct file byte limit.")
        with self._lock:
            self._ensure_open()
            try:
                with _parent(self._scratch, parts, create=True) as (fd, name):
                    try:
                        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    except FileNotFoundError:
                        info = None
                    if info is not None and not _regular(info):
                        raise SandboxError("Write requires a regular, unlinked workspace file.")
                    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
                    stream = os.open(name, flags, 0o644, dir_fd=fd)
                    with os.fdopen(stream, "wb") as sink:
                        if not _regular(os.fstat(sink.fileno())):
                            raise SandboxError("Write requires a regular, unlinked workspace file.")
                        sink.truncate(0)
                        sink.write(text.encode("utf-8"))
            except OSError as error:
                raise SandboxError("Could not write within the sandbox workspace.") from error

    def _image_config(self):
        if self._docker is None:
            self._docker = _docker_command()
        if self._image_id is None:
            image = _docker_control(self._docker + [
                "image", "inspect", "--format", "{{.Id}}", self._image,
            ])
            image_id = image.stdout.decode("utf-8", errors="replace").strip()
            if image.returncode or not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
                raise SandboxUnavailable("The preinstalled local Linux Python image could not be verified.")
            native = "linux/arm64" if os.uname().machine in ("arm64", "aarch64") else "linux/amd64"
            alternate = "linux/amd64" if native == "linux/arm64" else "linux/arm64"
            for refresh in (False, True):
                if refresh:
                    # Docker Desktop can temporarily answer a platform query
                    # with only the OCI index. Enumerate local platform content
                    # once, then repeat the same verification. Neither query pulls.
                    _docker_control(self._docker + ["image", "ls", "--tree", self._image])
                for platform in (native, alternate):
                    info = _docker_control(self._docker + [
                        "image", "inspect", "--platform", platform,
                        "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", self._image,
                    ])
                    fields = info.stdout.decode("utf-8", errors="replace").strip().split()
                    if (info.returncode == 0 and len(fields) == 2 and fields[1] == platform
                            and re.fullmatch(r"sha256:[a-f0-9]{64}", fields[0])):
                        # Docker Desktop launches the image index ID with an explicit
                        # platform. A platform's manifest ID alone may not be runnable.
                        self._image_id, self._platform = image_id, platform
                        return
            raise SandboxUnavailable("Local Docker did not report runnable platform metadata for the preinstalled Python image.")

    def bash(self, command):
        if not isinstance(command, str) or not command.strip() or len(command.encode("utf-8")) > COMMAND_LIMIT or "\0" in command:
            raise SandboxError("Bash requires a nonempty command within the command byte limit.")
        with self._lock:
            self._ensure_open()
            self._image_config()
            name = "gepa-analysis-" + secrets.token_hex(12)
            uid, gid = os.getuid() or 65532, os.getgid() or 65532
            try:
                created = _docker_control(self._docker + [
                    "create", "--name", name, "--pull=never", "--platform", self._platform,
                    "--network", "none", "--ipc", "none", "--read-only", "--cap-drop", "ALL",
                    "--security-opt", "no-new-privileges", "--pids-limit", "32",
                    "--memory", "192m", "--memory-swap", "192m", "--cpus", "1",
                    "--ulimit", f"fsize={FILE_LIMIT}:{FILE_LIMIT}", "--ulimit", "nofile=64:64",
                    "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
                    "--mount", f"type=bind,source={self._scratch},target=/workspace",
                    "--mount", f"type=bind,source={self._input},target=/workspace/input,readonly",
                    "--user", f"{uid}:{gid}", "--workdir", "/workspace", "--log-driver", "none",
                    "--entrypoint", "/usr/bin/env", self._image_id, "-i",
                    "HOME=/workspace", "PATH=/usr/local/bin:/usr/bin:/bin", "LC_ALL=C.UTF-8",
                    "PYTHONDONTWRITEBYTECODE=1", "/bin/bash", "--noprofile", "--norc", "-c", command,
                ])
                if created.returncode:
                    raise SandboxUnavailable("Docker could not create the isolated analysis container.")
                return _bounded_attach(self._docker + ["start", "--attach", name], self._timeout, self._max_output)
            finally:
                removed = _docker_control(self._docker + ["rm", "--force", name])
                if removed.returncode and b"No such container" not in removed.stderr:
                    raise SandboxUnavailable("Could not verify removal of the isolated analysis container.")
