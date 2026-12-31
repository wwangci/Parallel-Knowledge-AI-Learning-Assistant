# -*- coding: utf-8 -*-
"""
并行程序实验 Agent（第 19 项）：生成 -> 静态检查 -> 沙箱运行 -> 校验 -> 报告。

链路（复试讲解口径）：
1. 关键词判断 OpenMP / MPI（默认 OpenMP），LLM 按输出协议生成单文件 C 代码；
2. 静态安全检查（safety.py）拦截危险调用，不过则把理由回喂 LLM 修复；
3. Docker 沙箱（sandbox.py）以 1/2/4/8 线程（MPI 为进程）分别运行，
   生成代码绝不在宿主机直跑，Docker 不可用明确降级；
4. 正确性校验：各线程数 RESULT 须与 1 线程一致（浮点容差），
   防止"并行算错了还测加速比"；
5. 加速比 S=T1/Tp、效率 E=S/p 计算，Markdown 表格 + 结论；
6. 编译/运行/结果不一致等失败把日志回喂 LLM 修复，最多 3 轮；
   Docker 不可用是环境问题不是代码问题，不浪费修复轮次直接降级说明；
7. 成功后可选写掌握度证据（见 apply_experiment_evidence）。

触发判断 is_experiment_trigger 保守拦截：宁可漏拦走正常问答，
不可把"什么是 OpenMP / 加速比定义"这类概念提问误伤成实验运行。
"""
import inspect
import re
import sqlite3
from datetime import datetime

try:
    from Experiment_Agent.safety import check_code_safety
    from Experiment_Agent.sandbox import run_in_sandbox
except ImportError:  # 以 Learning_Assistant.Experiment_Agent 包方式导入时
    from .safety import check_code_safety
    from .sandbox import run_in_sandbox

try:
    from Common import mastery as _mastery
except ImportError:
    try:
        from ..Common import mastery as _mastery
    except ImportError:
        _mastery = None

DEFAULT_THREADS = (1, 2, 4, 8)
MAX_ROUNDS = 3
# 浮点归约顺序随线程数变化，结果有微小舍入差；相对容差 1e-5 放过舍入、
# 拦住真算错（竞态/漏算的误差通常远大于此）。
REL_TOL = 1e-5
ABS_TOL = 1e-9
_LOG_CAP = 4000  # 回喂 LLM 的日志截断上限


# ============================================================
# 触发判断（保守拦截，模式参考 quiz 的关键词拦截）
# ============================================================
# 明确的概念提问句式：无实验动作词时一律放行
_CONCEPT_QUESTION = re.compile(
    r"^(什么是|什么叫|啥是|解释|介绍一下|介绍|讲讲|说说)|"
    r"(定义|概念|原理|区别|异同|哪个好|优缺点|为什么|如何理解|怎么理解)")
# 实验动作信号：出现任一才可能触发
_ACTION = re.compile(r"实验|测|跑|运行|执行|实测|验证一下|benchmark")
_TRIGGER_PATTERNS = [
    # 写/做/来 + OpenMP/MPI/并行 + 实验
    r"(写|做|来|搞|设计|实现|生成).{0,12}(openmp|mpi|并行).{0,8}实验",
    # OpenMP/MPI/并行程序 + 实验（"并行程序实验"、"OpenMP实验"）
    r"(openmp|mpi|并行程序|并行计算|并行).{0,6}实验",
    # 测/测试/测量 + 加速比/并行效率（"测加速比"、"测一下并行效率"）
    r"(测|测试|测量|实测).{0,10}(加速比|并行效率|speedup)",
    # 跑/运行 + 并行程序/OpenMP/MPI（"跑个并行程序"）
    r"(跑|运行|执行).{0,10}(并行程序|并行代码|openmp|mpi)",
    # 写/生成 + 程序/代码 + 测加速比/看加速比（复合意图）
    r"(写|生成|实现).{0,16}(程序|代码).{0,12}(加速比|并行效率|性能)",
]


def is_experiment_trigger(text: str) -> bool:
    """保守判断是否拦截为并行程序实验请求。概念提问不拦截。"""
    t = (text or "").strip().lower()
    if not t:
        return False
    if not any(re.search(p, t) for p in _TRIGGER_PATTERNS):
        return False
    # 命中实验模式但本质是概念提问（如"什么是加速比实验"无动作词）放行；
    # 带明确动作（测/跑/写...实验）的请求即使含"为什么"也按实验处理，
    # 如"跑个并行程序看看为什么加速比上不去"。
    if _CONCEPT_QUESTION.search(t) and not re.search(
            r"(写|做|跑|运行|测|来个|来一个).{0,12}(实验|程序|加速比)", t):
        return False
    return True


def detect_mode(request: str) -> str:
    """判断 OpenMP / MPI：谁先被提到用谁，都没提默认 OpenMP。"""
    t = (request or "").lower()
    mpi_pos = min([p for p in (t.find("mpi"), t.find("消息传递")) if p >= 0],
                  default=-1)
    omp_pos = t.find("openmp")
    if mpi_pos >= 0 and (omp_pos < 0 or mpi_pos < omp_pos):
        return "mpi"
    return "openmp"


# ============================================================
# 代码生成 / 提取
# ============================================================
def extract_code(text: str):
    """从 LLM 输出提取 C 代码：优先 ```c 代码块，其次任意代码块，
    最后整段含 #include 与 main 时视为代码。提取不到返回 None。"""
    if not text:
        return None
    m = re.search(r"```(?:c|cpp|c\+\+)?\s*\n(.*?)```", text,
                  re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip()
    if "#include" in text and "main" in text:
        return text.strip()
    return None


def build_generation_prompt(request, mode, prev_code=None, feedback=None):
    """生成/修复 prompt。输出协议与安全约束在此写死，与 sandbox/safety 对齐。"""
    if mode == "mpi":
        model_rules = (
            "- 使用 MPI（#include <mpi.h>），进程数由 mpirun -np 决定，"
            "不要写死进程数；只有 rank 0 打印 RESULT/TIME；\n"
            "- 用 MPI_Wtime() 计时计算区（含必要的集合通信）；\n"
            "- 结果必须与进程数无关：固定总问题规模与随机种子，"
            "各进程分工后用 MPI_Reduce 汇总。\n")
        model_name = "MPI"
    else:
        model_rules = (
            "- 使用 OpenMP（#include <omp.h>，#pragma omp parallel for 等），"
            "线程数由环境变量 OMP_NUM_THREADS 决定，代码里不要写死 num_threads；\n"
            "- 用 omp_get_wtime() 计时计算区；\n"
            "- 结果必须与线程数无关：固定总问题规模与随机种子，"
            "归约用 reduction 子句，避免竞态。\n")
        model_name = "OpenMP"

    rules = (
        "硬性要求：\n"
        f"- 单个 C 源文件，{model_name} 并行程序，只输出一个 ```c 代码块，不要解释文字；\n"
        + model_rules +
        "- 确定性红线（违反必被正确性校验拒绝）：禁止在并行区内调用 rand()/srand()/time()；"
        "随机数据必须在并行区外用固定种子 srand(42) 串行生成；禁止多线程写同一变量，"
        "求和/计数必须用 reduction 子句或每线程私有变量最后合并；禁止依赖线程执行顺序的算法；"
        "浮点归约顺序差异可接受（有容差），但整数结果必须逐位一致；\n"
        "- 问题规模要让单线程计算约 0.5~3 秒（太小测不出加速比，太大超时）；"
        "计时前可做一次小规模预热（不计入 TIME）；\n"
        "- 程序结束时恰好打印两行（数值格式照此）：\n"
        "  RESULT=<计算结果数值>\n"
        "  TIME=<计算区耗时秒数>\n"
        "  例：printf(\"RESULT=%.10g\\n\", result); printf(\"TIME=%.6f\\n\", elapsed);\n"
        "- 禁止：文件读写（fopen 写/remove 等）、网络（socket/connect/curl）、"
        "system/popen/exec/fork、内联汇编、getenv；只用标准库与并行库计算。\n")

    if prev_code is None:
        return (f"你是并行计算课程助教。学生想做一个并行程序实验：{request}\n"
                "请生成实验程序，系统会在沙箱中以 1/2/4/8 个"
                f"{'进程' if mode == 'mpi' else '线程'}分别运行并测加速比。\n" + rules)
    return (f"你之前生成的{model_name}实验程序有问题，请修复后重新输出完整代码。\n"
            f"学生需求：{request}\n\n原代码：\n```c\n{prev_code}\n```\n\n"
            f"失败信息：\n{feedback}\n\n" + rules +
            "只改导致失败的问题，保持实验意图与输出协议不变。")


# ============================================================
# 校验与指标（纯函数）
# ============================================================
def check_correctness(runs, rel_tol=REL_TOL, abs_tol=ABS_TOL):
    """
    各配置 RESULT 与基准（最小线程数，通常 1 线程）比对。
    返回 (ok, details)：details 为不一致说明列表。
    """
    valid = [r for r in runs if r.get("result") is not None]
    if not valid:
        return False, ["没有任何配置返回 RESULT，无法校验正确性"]
    base = min(valid, key=lambda r: r["threads"])
    details = []
    for r in valid:
        if r["threads"] == base["threads"]:
            continue
        diff = abs(r["result"] - base["result"])
        tol = max(abs_tol, rel_tol * abs(base["result"]))
        if diff > tol:
            details.append(
                f"{r['threads']} 线程/进程 RESULT={r['result']:.10g} 与 "
                f"{base['threads']} 线程/进程 RESULT={base['result']:.10g} 不一致"
                f"（差 {diff:.3g}，容差 {tol:.3g}），可能存在竞态或划分错误")
    return (len(details) == 0), details


def compute_speedups(runs):
    """
    纯函数：由各配置耗时算加速比与效率。
    runs: [{"threads": int, "time": float, ...}]，返回按线程数排序的
    [{"threads", "time", "speedup", "efficiency"}]。
    基准为最小线程数（正常链路含 1 线程，S=T1/Tp、E=S/p）；
    time 缺失/非正的配置跳过。
    """
    valid = sorted(
        (r for r in runs if r.get("time") and r["time"] > 0),
        key=lambda r: r["threads"])
    if not valid:
        return []
    base = valid[0]
    out = []
    for r in valid:
        speedup = base["time"] / r["time"]
        parallel_degree = r["threads"] / base["threads"]
        out.append({
            "threads": r["threads"],
            "time": r["time"],
            "speedup": round(speedup, 4),
            "efficiency": round(speedup / parallel_degree, 4),
        })
    return out


# ============================================================
# 掌握度证据
# ============================================================
def apply_experiment_evidence(db_path, user_id, concept_ids, mode,
                              now=None):
    """
    成功实验写入掌握度账本：应用类证据。

    设计：复用 mastery.update_mastery_value 的 application 更新规则
    （首次 0.40、之后 +0.10、封顶 0.75）——跑通实验说明有应用基础，
    但不是测验强信号，不能突破封顶判"已掌握"（绿色仍需测验确认，
    与薄弱点系统口径一致）。evidence_count+1、ask_count 不变
    （实验不是提问），last_event 记 experiment:<mode> 可溯源。
    返回实际更新的概念 id 列表。
    """
    if _mastery is None:
        raise RuntimeError("mastery 模块不可用")
    now = now or datetime.now()
    conn = sqlite3.connect(db_path)
    try:
        _mastery.ensure_mastery_table(conn)
        for cid in concept_ids:
            row = conn.execute(
                "SELECT mastery, ask_count, last_seen FROM concept_mastery "
                "WHERE user_id=? AND concept_id=?", (user_id, cid)).fetchone()
            if row is None:
                value = _mastery.update_mastery_value(None, 0, None,
                                                      "application", now)
                conn.execute(
                    "INSERT INTO concept_mastery (user_id, concept_id, mastery, "
                    "evidence_count, ask_count, last_seen, last_event) "
                    "VALUES (?,?,?,1,0,?,?)",
                    (user_id, cid, value, now.isoformat(sep=" "),
                     f"experiment:{mode}"))
            else:
                # ask_count 传 0：实验不触发"重复提问扣分"，只加应用分
                value = _mastery.update_mastery_value(row[0], 0, row[2],
                                                      "application", now)
                conn.execute(
                    "UPDATE concept_mastery SET mastery=?, "
                    "evidence_count=evidence_count+1, last_seen=?, last_event=?, "
                    "updated_at=CURRENT_TIMESTAMP WHERE user_id=? AND concept_id=?",
                    (value, now.isoformat(sep=" "), f"experiment:{mode}",
                     user_id, cid))
        conn.commit()
    finally:
        conn.close()
    return list(concept_ids)


# ============================================================
# 主链路
# ============================================================
def _call_llm(llm, prompt):
    resp = llm.invoke(prompt)
    return resp.content if hasattr(resp, "content") else str(resp)


def _call_executor(executor, code, threads_list, mode, timeout):
    """兼容不同签名的执行器：按其参数决定传 mode/timeout 与否。"""
    params = inspect.signature(executor).parameters
    kwargs = {}
    if "mode" in params:
        kwargs["mode"] = mode
    if "timeout" in params:
        kwargs["timeout"] = timeout
    return executor(code, list(threads_list), **kwargs)


def _failure_feedback(stage, detail, run_result=None):
    lines = [f"失败阶段：{stage}", detail]
    if run_result:
        for r in run_result.get("runs", []):
            if not r.get("ok"):
                if r.get("stderr"):
                    lines.append(f"--- stderr（{r['threads']} 线程/进程）---\n"
                                 + r["stderr"][-_LOG_CAP:])
                if r.get("stdout"):
                    lines.append(f"--- stdout（{r['threads']} 线程/进程）---\n"
                                 + r["stdout"][-_LOG_CAP:])
    return "\n".join(lines)[:_LOG_CAP * 2]


def run_experiment_detailed(request, llm, executor=None, db_path=None,
                            user_id=None, threads_list=DEFAULT_THREADS,
                            timeout=30, max_rounds=MAX_ROUNDS):
    """
    完整实验链路，返回结构化 dict（format_result 渲染为 Markdown）。
    executor 缺省为 Docker 沙箱 run_in_sandbox；测试注入假执行器。
    db_path/user_id 任一为 None 时跳过掌握度证据写入。
    """
    executor = executor or run_in_sandbox
    mode = detect_mode(request)
    data = {"ok": False, "mode": mode, "request": request, "code": None,
            "runs": [], "speedups": [], "correct": False, "rounds": 0,
            "error_type": None, "error": "", "evidence": []}
    prev_code, feedback = None, None

    for round_no in range(1, max_rounds + 1):
        data["rounds"] = round_no
        prompt = build_generation_prompt(request, mode, prev_code, feedback)
        try:
            text = _call_llm(llm, prompt)
        except Exception as e:
            data["error_type"] = "llm"
            data["error"] = f"代码生成失败（LLM 调用异常）: {e}"
            return data
        code = extract_code(text)
        if not code:
            prev_code, feedback = prev_code, _failure_feedback(
                "代码提取", "输出中没有找到 ```c 代码块，请只输出一个完整的 C 代码块。")
            data["error_type"] = "extract"
            data["error"] = "LLM 输出中未提取到代码"
            continue
        data["code"] = code

        ok, reasons = check_code_safety(code)
        if not ok:
            prev_code = code
            feedback = _failure_feedback(
                "静态安全检查", "代码被安全检查拦截：\n" + "\n".join(reasons))
            data["error_type"] = "safety"
            data["error"] = "；".join(reasons)
            continue

        try:
            run_result = _call_executor(executor, code, threads_list,
                                        mode, timeout)
        except Exception as e:
            # 执行器自身异常是环境问题，不回喂修复
            data["error_type"] = "executor"
            data["error"] = f"沙箱执行器异常: {e}"
            return data
        data["runs"] = run_result.get("runs", [])

        if run_result.get("error_type") == "docker_unavailable":
            # 环境问题：修复代码无用，立即降级说明（绝不宿主机直跑）
            data["error_type"] = "docker_unavailable"
            data["error"] = run_result.get("error", "Docker 不可用")
            return data

        if not run_result.get("ok"):
            prev_code = code
            feedback = _failure_feedback(
                {"compile": "编译", "run": "运行", "timeout": "运行超时",
                 "parse": "输出协议"}.get(run_result.get("error_type"), "运行"),
                run_result.get("error", "运行失败"), run_result)
            data["error_type"] = run_result.get("error_type") or "run"
            data["error"] = run_result.get("error", "运行失败")
            continue

        # 完整性：每个请求的线程数都要有成功结果
        done = {r["threads"] for r in data["runs"] if r.get("ok")}
        if done != set(threads_list):
            prev_code = code
            feedback = _failure_feedback(
                "运行", f"缺少配置结果：已完成 {sorted(done)}，需要 {sorted(threads_list)}")
            data["error_type"] = "run"
            data["error"] = feedback
            continue

        correct, details = check_correctness(data["runs"])
        data["correct"] = correct
        if not correct:
            prev_code = code
            feedback = _failure_feedback("正确性校验", "\n".join(details),
                                         run_result)
            data["error_type"] = "correctness"
            data["error"] = "；".join(details)
            continue

        # 成功
        data["ok"] = True
        data["error_type"] = None
        data["error"] = ""
        data["speedups"] = compute_speedups(data["runs"])
        if db_path and user_id:
            concept_ids = [mode, "speedup"]  # openmp/mpi + 加速比
            try:
                data["evidence"] = apply_experiment_evidence(
                    db_path, user_id, concept_ids, mode)
            except Exception as e:
                # 证据写入失败不影响实验结果
                print(f"[Experiment] 掌握度证据写入失败（不影响结果）: {e}")
        return data

    return data  # 修复轮次耗尽，data 带最后一次错误与代码


def run_experiment(request, llm, executor=None, db_path=None, user_id=None,
                   threads_list=DEFAULT_THREADS, timeout=30,
                   max_rounds=MAX_ROUNDS) -> str:
    """实验入口：返回可直接回复用户的 Markdown 文本。"""
    data = run_experiment_detailed(
        request, llm, executor=executor, db_path=db_path, user_id=user_id,
        threads_list=threads_list, timeout=timeout, max_rounds=max_rounds)
    return format_result(data)


# ============================================================
# 结果格式化
# ============================================================
def format_result(data: dict) -> str:
    mode_name = "MPI" if data.get("mode") == "mpi" else "OpenMP"
    unit = "进程" if data.get("mode") == "mpi" else "线程"
    code = data.get("code")
    code_block = f"\n\n**实验代码**\n```c\n{code}\n```" if code else ""

    if not data.get("ok"):
        if data.get("error_type") == "docker_unavailable":
            return (
                f"**{mode_name} 并行实验：沙箱环境未就绪**\n\n"
                f"{data.get('error', 'Docker 不可用')}\n\n"
                "出于安全，生成的代码不会在宿主机直接编译运行。"
                "请确认 Docker 已安装并启动、镜像可拉取"
                "（默认 gcc:latest，可用环境变量 EXPERIMENT_IMAGE 指定；"
                "MPI 实验需要含 OpenMPI/mpicc 的镜像），然后再试。"
                + code_block)
        return (
            f"**{mode_name} 并行实验未成功**"
            f"（尝试 {data.get('rounds', 0)} 轮，含自动修复）\n\n"
            f"最后失败原因：{data.get('error') or '未知'}\n\n"
            "可以换个更具体的描述再试（如指定算法与问题规模），"
            "或先问我相关概念把思路理清。" + code_block)

    rows = data.get("speedups") or compute_speedups(data.get("runs", []))
    lines = [f"**{mode_name} 并行实验结果**"
             + (f"（经 {data['rounds'] - 1} 次自动修复后跑通）"
                if data.get("rounds", 1) > 1 else ""), ""]
    lines.append(f"✅ 正确性校验通过：各{unit}数 RESULT 与 1 {unit}一致"
                 "（浮点容差内）。\n")
    lines.append(f"| {unit}数 | 时间 (s) | 加速比 | 并行效率 |")
    lines.append("|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['threads']} | {r['time']:.4f} | "
                     f"{r['speedup']:.2f} | {r['efficiency']:.3f} |")

    if rows:
        best = max(rows, key=lambda r: r["speedup"])
        last = rows[-1]
        lines.append("")
        lines.append(f"**结论**：{best['threads']} {unit}时加速比最高 "
                     f"{best['speedup']:.2f}（效率 {best['efficiency']:.3f}）。")
        if last["threads"] > 1 and last["efficiency"] < 0.5:
            lines.append(
                f"{last['threads']} {unit}效率降到 {last['efficiency']:.3f}，"
                "说明串行部分、同步/通信开销或负载不均开始主导——"
                "这正是 Amdahl 定律预言的加速比上限效应；"
                "可尝试增大问题规模（提高并行比例）或减少同步点再测。")
        elif last["threads"] > 1 and last["efficiency"] >= 0.8:
            lines.append(
                f"{last['threads']} {unit}效率仍有 {last['efficiency']:.3f}，"
                "扩展性不错，说明并行比例高、开销小。")
        lines.append("注：每种配置只跑一次，耗时有测量噪声；"
                     "严谨测量应多次运行取最小/中位数。")
    if data.get("evidence"):
        lines.append("\n已把本次实验记为应用类证据，更新相关概念掌握度"
                     "（已掌握的绿色确认仍需测验）。")
    return "\n".join(lines) + code_block
