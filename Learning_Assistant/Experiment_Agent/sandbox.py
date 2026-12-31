# -*- coding: utf-8 -*-
"""
Docker 沙箱执行器：编译并运行 LLM 生成的并行程序，测不同线程/进程数耗时。

安全设计（复试讲解口径）：
- 生成代码**绝不在宿主机直接编译运行**。Docker 不可用时明确降级报错，
  不做宿主机直跑的 fallback——宁可实验跑不了，不可把不可信代码放到宿主机。
- 容器限额：--network none（无网络）、--memory 512m、--cpus 2、
  --pids-limit 128（防 fork 炸弹）、--cap-drop ALL、
  --security-opt no-new-privileges、非 root 用户运行。
- 文件系统：根文件系统 --read-only；源码目录只读挂载到 /src；
  编译产物需要可写目录，用 --tmpfs /work（内存文件系统，容器删即消失，
  不落宿主机磁盘）；/tmp 同样 tmpfs 且 noexec。/work 需 exec 才能跑
  编译产物，故只对 /tmp 加 noexec，/work 加 nosuid。
- 每个线程数一个独立容器（--rm 用完即删）：隔离干净、失败可定位到
  具体配置，代价是每次重复编译（小实验可接受）。
- 超时双保险：容器内 timeout 限制程序运行时间；宿主机 subprocess
  超时后 docker kill 容器（只杀 docker 客户端杀不掉容器，必须显式 kill）。

输出协议（生成 prompt 要求代码遵守，parse_run_output 解析）：
    RESULT=<数值>     计算结果，用于跨线程数正确性校验
    TIME=<秒>         计算区耗时（omp_get_wtime / MPI_Wtime 计时）
"""
import os
import re
import subprocess
import tempfile
import uuid

DEFAULT_IMAGE = "gcc:latest"
# 镜像名只允许常规字符，防配置注入到命令（命令本身是 list 形式无 shell，
# 这里是纵深防御）。MPI 实验需含 OpenMPI 的镜像，可用 EXPERIMENT_IMAGE 覆盖，
# 如自建镜像或带 mpicc 的镜像；gcc:latest 不含 MPI，MPI 代码会编译失败。
_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:@]*$")
_OUTPUT_CAP = 20000          # stdout/stderr 截断上限，防刷屏撑爆回喂 prompt
_COMPILE_OVERHEAD = 15       # 外层超时 = 程序超时 + 编译/Docker 启动余量（秒）
_DOCKER_DOWN_PATTERNS = (
    "cannot connect to the docker daemon",
    "is the docker daemon running",
    "docker daemon is not running",
    "error during connect",
    "permission denied while trying to connect to the docker daemon",
    "unable to find image",
    "pull access denied",
    "manifest unknown",
    "no such image",
)


def experiment_image(image=None) -> str:
    """镜像名：显式参数 > 环境变量 EXPERIMENT_IMAGE > gcc:latest。"""
    img = image or os.environ.get("EXPERIMENT_IMAGE") or DEFAULT_IMAGE
    if not _IMAGE_RE.match(img):
        raise ValueError(f"非法镜像名: {img!r}")
    return img


def build_docker_command(source_dir, threads, mode="openmp", image=None,
                         run_timeout=30, container_name=None):
    """
    纯函数：生成 docker run 命令（list 形式，不经宿主机 shell）。

    source_dir: 含 main.c 的宿主机目录，只读挂载到容器 /src。
    threads:    OpenMP 线程数（OMP_NUM_THREADS）或 MPI 进程数（mpirun -np）。
    mode:       "openmp" | "mpi"。
    run_timeout: 容器内程序运行超时（秒），编译不计入。
    """
    threads = int(threads)
    if not 1 <= threads <= 64:
        raise ValueError(f"线程/进程数超出范围 1-64: {threads}")
    if mode not in ("openmp", "mpi"):
        raise ValueError(f"未知模式: {mode!r}（应为 openmp/mpi）")
    run_timeout = max(1, int(run_timeout))

    if mode == "openmp":
        compile_cmd = "gcc -O2 -fopenmp -o /work/prog /src/main.c -lm"
        run_cmd = f"OMP_NUM_THREADS={threads} timeout -k 2 {run_timeout} /work/prog"
    else:
        compile_cmd = "mpicc -O2 -o /work/prog /src/main.c -lm"
        # --oversubscribe: 进程数可超过容器 CPU 配额；非 root 运行无需
        # --allow-run-as-root。HOME=/tmp 给 OpenMPI 放临时文件。
        run_cmd = (f"HOME=/tmp timeout -k 2 {run_timeout} "
                   f"mpirun --oversubscribe -np {threads} /work/prog")
    # 标记行区分编译失败与运行失败，回喂修复时给 LLM 准确阶段信息
    inner = (f"{compile_cmd}; ec=$?; "
             f"if [ $ec -ne 0 ]; then echo __COMPILE_FAILED__; exit $ec; fi; "
             f"{run_cmd}")

    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--memory", "512m",
        "--cpus", "2",
        "--pids-limit", "128",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m,mode=1777",
        "--tmpfs", "/work:rw,exec,nosuid,size=64m,mode=1777",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "1000:1000",
        "-e", "HOME=/tmp",
        "-e", "TMPDIR=/tmp",
        "-v", f"{source_dir}:/src:ro",
        "-w", "/work",
    ]
    if container_name:
        cmd += ["--name", container_name]
    cmd += [experiment_image(image), "sh", "-c", inner]
    return cmd


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_RESULT_RE = re.compile(r"^RESULT\s*=\s*(" + _NUM + r")\s*$", re.MULTILINE)
_TIME_RE = re.compile(r"^TIME\s*=\s*(" + _NUM + r")\s*$", re.MULTILINE)


def parse_run_output(stdout: str):
    """
    解析输出协议，返回 {"result": float|None, "time": float|None}。
    多次打印时取最后一次（最终结果）。TIME 必须为正数，否则视为无效。
    """
    text = stdout or ""
    results = _RESULT_RE.findall(text)
    times = _TIME_RE.findall(text)
    result = float(results[-1]) if results else None
    time_val = float(times[-1]) if times else None
    if time_val is not None and time_val <= 0:
        time_val = None
    return {"result": result, "time": time_val}


def _truncate(text: str) -> str:
    text = text or ""
    if len(text) > _OUTPUT_CAP:
        return text[:_OUTPUT_CAP] + f"\n...[输出截断，共 {len(text)} 字符]"
    return text


def _is_docker_unavailable(stderr: str) -> bool:
    low = (stderr or "").lower()
    return any(p in low for p in _DOCKER_DOWN_PATTERNS)


def run_in_sandbox(code, threads_list=(1, 2, 4, 8), timeout=30,
                   mode="openmp", image=None):
    """
    在 Docker 沙箱中依次以 threads_list 各配置编译运行 code。

    返回 dict:
      {"ok": bool, "mode": mode,
       "runs": [{"threads", "ok", "result", "time", "stdout", "stderr",
                 "returncode", "error"}...],
       "error_type": None | "docker_unavailable" | "compile" | "run"
                     | "timeout" | "parse",
       "error": str}
    Docker 不可用时 ok=False、error_type="docker_unavailable"，
    绝不降级为宿主机直跑。任一配置失败即停（后续配置大概率同样失败，
    省时间；修复回喂只需要第一份日志）。
    """
    result = {"ok": False, "mode": mode, "runs": [],
              "error_type": None, "error": ""}
    with tempfile.TemporaryDirectory(prefix="exp_agent_") as tmp:
        src = os.path.join(tmp, "main.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        # TemporaryDirectory 默认 0700，容器内非 root 用户读不到源码；
        # 放宽为只读可达（目录 0755、文件 0644），挂载本身也是 ro。
        os.chmod(tmp, 0o755)
        os.chmod(src, 0o644)

        for threads in threads_list:
            name = f"exp-agent-{uuid.uuid4().hex[:12]}"
            cmd = build_docker_command(tmp, threads, mode=mode, image=image,
                                       run_timeout=timeout,
                                       container_name=name)
            run = {"threads": int(threads), "ok": False, "result": None,
                   "time": None, "stdout": "", "stderr": "",
                   "returncode": None, "error": ""}
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True,
                    timeout=int(timeout) + _COMPILE_OVERHEAD)
            except FileNotFoundError:
                result["error_type"] = "docker_unavailable"
                result["error"] = ("未找到 docker 命令：本机未安装 Docker 或不在 PATH 中。"
                                   "生成代码不会在宿主机直接运行，请安装并启动 Docker 后重试。")
                return result
            except subprocess.TimeoutExpired as e:
                # 杀容器本体（subprocess 超时只杀 docker 客户端）
                try:
                    subprocess.run(["docker", "kill", name],
                                   capture_output=True, text=True, timeout=10)
                except Exception:
                    pass  # 容器可能已退出；--rm 会清理
                run["stdout"] = _truncate(e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""))
                run["stderr"] = _truncate(e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""))
                run["error"] = f"{threads} 线程/进程运行超时（>{timeout}s），容器已终止"
                result["runs"].append(run)
                result["error_type"] = "timeout"
                result["error"] = run["error"]
                return result

            run["stdout"] = _truncate(proc.stdout)
            run["stderr"] = _truncate(proc.stderr)
            run["returncode"] = proc.returncode

            if proc.returncode != 0 and _is_docker_unavailable(proc.stderr):
                result["error_type"] = "docker_unavailable"
                result["error"] = ("Docker 不可用（守护进程未启动、镜像不存在或拉取失败）。"
                                   "生成代码不会在宿主机直接运行。原始错误: "
                                   + _truncate(proc.stderr.strip())[:500])
                return result

            if "__COMPILE_FAILED__" in proc.stdout:
                run["error"] = f"{threads} 线程/进程配置编译失败"
                result["runs"].append(run)
                result["error_type"] = "compile"
                result["error"] = run["error"]
                return result

            if proc.returncode == 124:  # GNU timeout 的超时退出码
                run["error"] = f"{threads} 线程/进程运行超时（>{timeout}s）"
                result["runs"].append(run)
                result["error_type"] = "timeout"
                result["error"] = run["error"]
                return result

            if proc.returncode != 0:
                run["error"] = (f"{threads} 线程/进程运行失败，退出码 {proc.returncode}")
                result["runs"].append(run)
                result["error_type"] = "run"
                result["error"] = run["error"]
                return result

            parsed = parse_run_output(proc.stdout)
            run["result"], run["time"] = parsed["result"], parsed["time"]
            if parsed["result"] is None or parsed["time"] is None:
                run["error"] = ("程序输出缺少 RESULT=<数值> 或 TIME=<秒> 协议行"
                                f"（解析到 result={parsed['result']}, time={parsed['time']}）")
                result["runs"].append(run)
                result["error_type"] = "parse"
                result["error"] = run["error"]
                return result

            run["ok"] = True
            result["runs"].append(run)

    result["ok"] = True
    return result
