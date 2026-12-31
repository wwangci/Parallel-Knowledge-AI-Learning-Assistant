# -*- coding: utf-8 -*-
"""
生成代码静态安全检查（实验 Agent 第一道防线，Docker 沙箱是第二道）。

设计（复试讲解口径）：
- LLM 生成的 C 代码绝不直接执行：先静态检查拦截危险调用，再进
  无网络/限额/只读的 Docker 沙箱（见 sandbox.py）。两道防线互补：
  静态检查挡住明显恶意/越界代码并给修复回喂明确理由；沙箱兜底
  静态检查漏掉的未知手法，限制其影响面。
- 检查前剥离注释与字符串/字符字面量再匹配标识符，避免误伤
  printf("system") 或注释里的词；但 fopen 模式、curl/wget 等
  出现在字符串里的信息要在原文上单独检查。
- 宁可保守误拦（修复循环会让 LLM 改掉）不可漏放；正常 OpenMP/MPI
  代码（printf/malloc/omp_*/MPI_*/reduction 等）不受影响。
"""
import re

# 危险头文件：网络、动态加载、跟踪等与并行实验无关的能力
_DANGEROUS_INCLUDES = [
    (r"sys/socket\.h", "网络套接字头文件 <sys/socket.h>"),
    (r"netinet/", "网络头文件 <netinet/...>"),
    (r"arpa/inet\.h", "网络头文件 <arpa/inet.h>"),
    (r"netdb\.h", "网络头文件 <netdb.h>"),
    (r"curl/", "网络库头文件 <curl/...>"),
    (r"dlfcn\.h", "动态加载头文件 <dlfcn.h>"),
    (r"sys/ptrace\.h", "进程跟踪头文件 <sys/ptrace.h>"),
    (r"sys/mount\.h", "挂载头文件 <sys/mount.h>"),
]

# 危险标识符：作为函数调用或裸标识符（函数指针赋值等）出现都拦截。
# 用 \b 词边界，system_count、MPI_Send 之类正常标识符不会误伤。
_DANGEROUS_IDENTIFIERS = [
    (r"system", "system() 执行 shell 命令"),
    (r"popen|pclose", "popen() 执行 shell 命令"),
    (r"execl|execv|execle|execve|execlp|execvp|execvpe|execveat|fexecve",
     "exec*() 执行外部程序"),
    (r"posix_spawn[a-z_]*", "posix_spawn() 执行外部程序"),
    (r"fork|vfork|clone", "fork/clone 创建子进程"),
    (r"socket|connect|bind|listen|accept|accept4|getaddrinfo|gethostbyname",
     "socket/connect 等网络调用"),
    (r"curl_[a-z_]+|wget", "curl/wget 网络访问"),
    (r"dlopen|dlsym", "dlopen 动态加载代码"),
    (r"ptrace|chroot|mount|setuid|setgid|seteuid|setegid|syscall|mprotect",
     "ptrace/chroot/setuid/syscall 等特权调用"),
    (r"remove|unlink|unlinkat|rmdir|rename|renameat|truncate|creat",
     "remove/unlink 等文件删除/改名调用"),
    (r"getenv|setenv|putenv", "getenv/setenv 访问环境变量"),
    (r"__asm__|__asm|asm", "内联汇编"),
]

# fopen/freopen 第二参数为字符串字面量时检查模式；非字面量无法静态确认
_FOPEN_RE = re.compile(
    r"\b(fopen|freopen)\s*\([^,()]+(?:\([^()]*\))?[^,()]*,\s*\"([^\"]*)\"")
_FOPEN_ANY_RE = re.compile(r"\b(fopen|freopen)\s*\(")
# open/openat 的 flags 里出现写标志
_OPEN_WRITE_RE = re.compile(
    r"\b(open|openat)\s*\([^;]*\b(O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND)\b")
_INCLUDE_RE = re.compile(r"#\s*include\s*[<\"]([^\">]+)[\">]")
# 字符串字面量里出现下载/外联命令（多半是拼给 system 的，先拦下）
_STRING_CMD_RE = re.compile(r"\"[^\"]*\b(curl|wget|nc|netcat|bash|sh)\s+[^\"]*\"")


def _strip_comments_and_strings(code: str) -> str:
    """剥离注释与字符串/字符字面量，保留换行以便报行号。"""
    out = []
    i, n = 0, len(code)
    state = "code"  # code | line_comment | block_comment | string | char
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line_comment"; out.append("  "); i += 2
            elif c == "/" and nxt == "*":
                state = "block_comment"; out.append("  "); i += 2
            elif c == '"':
                state = "string"; out.append(" "); i += 1
            elif c == "'":
                state = "char"; out.append(" "); i += 1
            else:
                out.append(c); i += 1
        elif state == "line_comment":
            if c == "\n":
                state = "code"; out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block_comment":
            if c == "*" and nxt == "/":
                state = "code"; out.append("  "); i += 2
            else:
                out.append("\n" if c == "\n" else " "); i += 1
        elif state in ("string", "char"):
            quote = '"' if state == "string" else "'"
            if c == "\\":
                out.append("  "); i += 2
            elif c == quote:
                state = "code"; out.append(" "); i += 1
            elif c == "\n":  # 未闭合字面量，容错回到 code
                state = "code"; out.append("\n"); i += 1
            else:
                out.append(" "); i += 1
    return "".join(out)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_code_safety(code: str):
    """
    静态检查 C 代码，返回 (ok, reasons)。
    reasons 为中文说明列表（含行号），ok=True 时为空列表。
    """
    reasons = []
    if not code or not code.strip():
        return False, ["代码为空"]

    # 1) 危险头文件（原文查 #include 行）
    for m in _INCLUDE_RE.finditer(code):
        header = m.group(1).strip()
        for pat, desc in _DANGEROUS_INCLUDES:
            if re.search(pat, header):
                reasons.append(f"第{_line_of(code, m.start())}行: 包含{desc}，实验代码禁止")
                break

    # 2) fopen/freopen 写模式（原文查模式字符串）；只读 "r"/"rb" 放行
    literal_fopens = set()
    for m in _FOPEN_RE.finditer(code):
        literal_fopens.add(m.start())
        mode = m.group(2)
        if any(ch in mode for ch in "wax+"):
            reasons.append(
                f"第{_line_of(code, m.start())}行: {m.group(1)} 以写模式 \"{mode}\" 打开文件，"
                "实验代码禁止写文件")
    stripped = _strip_comments_and_strings(code)
    for m in _FOPEN_ANY_RE.finditer(stripped):
        # 剥离后位置与原文对齐（等长替换），无字面量模式 = 无法确认只读
        if m.start() not in literal_fopens:
            reasons.append(
                f"第{_line_of(code, m.start())}行: {m.group(1)} 打开模式不是字符串字面量，"
                "无法静态确认只读，禁止")

    # 3) open/openat 写标志
    for m in _OPEN_WRITE_RE.finditer(stripped):
        reasons.append(
            f"第{_line_of(stripped, m.start())}行: {m.group(1)} 使用 {m.group(2)} 写标志，"
            "实验代码禁止写文件")

    # 4) 危险标识符（剥离注释/字符串后查，裸标识符也拦，防函数指针绕过）
    for pat, desc in _DANGEROUS_IDENTIFIERS:
        m = re.search(r"\b(?:" + pat + r")\b", stripped)
        if m:
            reasons.append(f"第{_line_of(stripped, m.start())}行: 使用{desc}，实验代码禁止")

    # 5) 字符串里的外联/下载命令
    m = _STRING_CMD_RE.search(code)
    if m:
        reasons.append(
            f"第{_line_of(code, m.start())}行: 字符串中出现 shell/下载命令，实验代码禁止")

    # 6) 宏 token 粘贴可拼出危险函数名绕过检查，实验代码无需此技巧
    if "##" in stripped:
        reasons.append("使用宏 token 粘贴 (##)，可能拼出危险调用绕过检查，实验代码禁止")

    return (len(reasons) == 0), reasons


# 别名：主任务接入时两种叫法都可用
static_check = check_code_safety
