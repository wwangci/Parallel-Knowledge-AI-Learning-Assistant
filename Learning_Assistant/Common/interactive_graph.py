# -*- coding: utf-8 -*-
"""
交互式知识图谱（第 20 项）。

与静态掌握度图谱 PNG 的分工：
- PNG 适合嵌在聊天回复里一眼看薄弱点（节点数受版面限制）；
- 本模块生成自包含 HTML（仅 ECharts 走 CDN），全概念表 91 个节点
  全部上图，力导向布局可拖拽 / 缩放漫游，点击看详情，搜索定位，
  按章节 category 分组。颜色仍是掌握度三态 + 未探索灰，语义与
  mastery.py 完全一致：没问过 = 未探索（灰），绝不判薄弱。

安全：
- 图谱数据用 json.dumps 嵌入 <script>，并把 "</" 转义为 "<\\/"，
  概念名即使含 </script> 也不会破页 / 注入；
- 页面内所有动态文本（详情面板、搜索提示）用 textContent 写入，
  tooltip 走 escapeHtml，不拼 innerHTML。
- title / user_id 等服务端插值用 html.escape。

离线说明：页面本身自包含，但 ECharts 从 cdn.jsdelivr.net 加载，
离线打开需联网；CDN 加载失败时页面会给出明确提示而非白屏。
"""
import html
import json
import os
from datetime import datetime

try:
    from Common.concepts import CONCEPTS, CONCEPT_BY_ID
    from Common.mastery import decayed_mastery, fetch_mastery, state_of
except ImportError:
    try:
        from .concepts import CONCEPTS, CONCEPT_BY_ID
        from .mastery import decayed_mastery, fetch_mastery, state_of
    except ImportError:  # 独立运行/测试时
        from concepts import CONCEPTS, CONCEPT_BY_ID
        from mastery import decayed_mastery, fetch_mastery, state_of

# 三态 + 未探索颜色（与静态图谱 / 报告口径一致）
STATE_COLORS = {
    "weak": "#ef4444",        # 红：薄弱 mastery < 0.45
    "watch": "#f59e0b",       # 黄：待关注 0.45 - 0.75
    "mastered": "#22c55e",    # 绿：已掌握 > 0.75（需测验确认）
    "unexplored": "#9ca3af",  # 灰：未探索（账本无记录）
}
STATE_LABELS = {
    "weak": "薄弱",
    "watch": "待关注",
    "mastered": "已掌握",
    "unexplored": "未探索",
}

ECHARTS_CDN = "https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"

# DB 默认位置：Learning_Assistant/db/conversations.db（相对本文件推导，不依赖 cwd）
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "db", "conversations.db")


def _info_mastery(info):
    """mastery_map 的值容忍 dict（fetch_mastery 格式）或裸数字。"""
    if info is None:
        return None, 0, None
    if isinstance(info, (int, float)):
        return float(info), 0, None
    return info.get("mastery"), int(info.get("ask_count") or 0), info.get("last_seen")


def build_graph_data(mastery_map, concepts=None, now=None, limit=None):
    """
    纯函数：掌握度账本 -> 图谱数据（不读库、不调 API）。

    mastery_map: {concept_id: {mastery, ask_count, last_seen, ...}}
                 （fetch_mastery 的返回格式；值也可为裸数字）
    concepts:    概念表，默认全表 CONCEPTS（91 节点，交互图可缩放全上）
    now:         衰减计算基准时间，默认当前时间（测试可注入）
    limit:       可选节点上限。超限时优先保留已探索概念（薄弱优先）
                 及其先修，再按概念表顺序补齐；边只保留两端都在图内的。

    返回 dict:
      nodes: [{id, name, chapter, category, prerequisites(名称列表),
               prerequisite_ids, aliases, mastery(衰减后或 None), state,
               state_label, color, ask_count, last_seen}]
      edges: [{source, target, source_name, target_name}]  # 先修 -> 概念
      categories: [{name: 章节}]（按概念表出现顺序）
      stats: {total, explored, weak, watch, mastered, unexplored, has_data}
    """
    now = now or datetime.now()
    concepts = list(CONCEPTS if concepts is None else concepts)
    mastery_map = mastery_map or {}
    by_id = {c["id"]: c for c in concepts}
    # 先修名称查表：自定义概念表优先，缺失时回落全表，再缺失用 id 本身
    name_of = {cid: c["name"] for cid, c in CONCEPT_BY_ID.items()}
    name_of.update({c["id"]: c["name"] for c in concepts})

    categories = []
    for c in concepts:
        if c["chapter"] not in categories:
            categories.append(c["chapter"])
    category_index = {ch: i for i, ch in enumerate(categories)}

    nodes = []
    for c in concepts:
        raw, ask_count, last_seen = _info_mastery(mastery_map.get(c["id"]))
        shown = decayed_mastery(raw, last_seen, now) if raw is not None else None
        state = state_of(shown)
        nodes.append({
            "id": c["id"],
            "name": c["name"],
            "chapter": c["chapter"],
            "category": category_index[c["chapter"]],
            "prerequisites": [name_of.get(p, p) for p in c.get("prerequisites", [])],
            "prerequisite_ids": list(c.get("prerequisites", [])),
            "aliases": list(c.get("aliases", [])),
            "mastery": shown,
            "state": state,
            "state_label": STATE_LABELS[state],
            "color": STATE_COLORS[state],
            "ask_count": ask_count,
            "last_seen": str(last_seen)[:19] if last_seen else None,
        })

    if limit is not None and limit > 0 and len(nodes) > limit:
        node_by_id = {n["id"]: n for n in nodes}
        explored = sorted((n for n in nodes if n["mastery"] is not None),
                          key=lambda n: n["mastery"])  # 薄弱优先
        keep, seen = [], set()
        for n in explored:
            for cid in [n["id"]] + n["prerequisite_ids"]:
                if len(keep) >= limit:
                    break
                if cid in node_by_id and cid not in seen:
                    keep.append(node_by_id[cid])
                    seen.add(cid)
        for n in nodes:  # 按概念表顺序补齐到 limit
            if len(keep) >= limit:
                break
            if n["id"] not in seen:
                keep.append(n)
                seen.add(n["id"])
        # 恢复概念表顺序，布局/图例更稳定
        order = {c["id"]: i for i, c in enumerate(concepts)}
        nodes = sorted(keep, key=lambda n: order[n["id"]])

    kept_ids = {n["id"] for n in nodes}
    edges = []
    for c in concepts:
        if c["id"] not in kept_ids:
            continue
        for pre in c.get("prerequisites", []):
            if pre in kept_ids:
                edges.append({
                    "source": pre,          # 先修
                    "target": c["id"],      # -> 概念
                    "source_name": name_of.get(pre, pre),
                    "target_name": c["name"],
                })

    stats = {"total": len(nodes), "explored": 0, "weak": 0, "watch": 0,
             "mastered": 0, "unexplored": 0}
    for n in nodes:
        stats[n["state"]] += 1
        if n["mastery"] is not None:
            stats["explored"] += 1
    stats["has_data"] = stats["explored"] > 0

    return {
        "nodes": nodes,
        "edges": edges,
        "categories": [{"name": ch} for ch in categories],
        "stats": stats,
    }


def _embed_json(data) -> str:
    """json.dumps 后转义 </script> 破页点（</ -> <\\/，JS 字符串里等价）。"""
    text = json.dumps(data, ensure_ascii=False)
    return text.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_interactive_html(mastery_map, user_id="default_user",
                            title="并行计算知识图谱（交互式）",
                            concepts=None, now=None, limit=None) -> str:
    """
    返回自包含 HTML 字符串（仅 ECharts 走 CDN，离线打开需联网加载）。
    无掌握度数据时全部节点灰色，仍可看概念结构，并提示先提问/摸底。
    """
    data = build_graph_data(mastery_map, concepts=concepts, now=now, limit=limit)
    stats = data["stats"]
    safe_title = html.escape(str(title))
    safe_user = html.escape(str(user_id))

    legend_items = "".join(
        f'<span class="legend-item"><span class="dot" '
        f'style="background:{STATE_COLORS[s]}"></span>{STATE_LABELS[s]}'
        f'（{stats[s]}）</span>'
        for s in ("weak", "watch", "mastered", "unexplored"))

    empty_banner = ""
    if not stats["has_data"]:
        empty_banner = (
            '<div class="banner">暂无掌握度数据：全部概念为灰色（未探索），'
            '下图仍可查看概念结构与先修关系。先向助手提问几个并行计算问题，'
            '或做一次摸底测验，节点会按掌握度变色（红=薄弱 / 黄=待关注 / '
            '绿=已掌握）。没问过的概念记为未探索，不会被判为薄弱。</div>')

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
         color: #1f2937; background: #f8fafc; }}
  header {{ padding: 14px 20px 8px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .sub {{ color: #6b7280; font-size: 13px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
              padding: 8px 20px; }}
  .toolbar input {{ padding: 7px 10px; border: 1px solid #d1d5db; border-radius: 6px;
                    font-size: 14px; width: 260px; }}
  .toolbar button {{ padding: 7px 14px; border: 0; border-radius: 6px;
                     background: #2563eb; color: #fff; font-size: 14px; cursor: pointer; }}
  .legend-item {{ margin-right: 14px; font-size: 13px; }}
  .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%;
          margin-right: 5px; vertical-align: -1px; }}
  #search-status {{ font-size: 13px; color: #374151; }}
  .banner {{ margin: 8px 20px; padding: 10px 14px; background: #fffbeb;
             border: 1px solid #f59e0b; border-radius: 8px; font-size: 14px; }}
  main {{ display: flex; gap: 12px; padding: 8px 20px 16px; align-items: stretch; }}
  #chart {{ flex: 1; min-width: 0; height: calc(100vh - 210px); min-height: 480px;
            background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; }}
  #detail {{ width: 280px; background: #fff; border: 1px solid #e5e7eb;
             border-radius: 10px; padding: 16px; font-size: 14px; }}
  #detail h2 {{ font-size: 17px; margin: 0 0 10px; word-break: break-all; }}
  #detail dt {{ color: #6b7280; margin-top: 10px; }}
  #detail dd {{ margin: 2px 0 0; word-break: break-all; }}
  footer {{ padding: 0 20px 16px; color: #9ca3af; font-size: 12px; }}
  @media (max-width: 800px) {{
    main {{ flex-direction: column; }}
    #detail {{ width: auto; }}
    #chart {{ height: 60vh; }}
  }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <div class="sub">用户 {safe_user} · 已探索 {stats["explored"]}/{stats["total"]} 个概念 ·
    箭头方向：先修概念 → 概念 · 可拖拽节点、滚轮缩放、拖动画布漫游，点击节点看详情</div>
</header>
{empty_banner}
<div class="toolbar">
  <input id="search-input" type="search" placeholder="搜索概念名 / 别名 / id，如 CUDA、加速比">
  <button id="search-btn" type="button">定位</button>
  <span id="search-status"></span>
</div>
<div class="toolbar" aria-label="掌握度图例">{legend_items}</div>
<main>
  <div id="chart"></div>
  <aside id="detail">
    <h2 id="d-name">点击节点查看详情</h2>
    <dl>
      <dt>章节</dt><dd id="d-chapter">—</dd>
      <dt>状态</dt><dd><span class="dot" id="d-dot"></span><span id="d-state">—</span></dd>
      <dt>掌握度（遗忘衰减后）</dt><dd id="d-mastery">—</dd>
      <dt>提问次数</dt><dd id="d-ask">—</dd>
      <dt>先修概念</dt><dd id="d-prereqs">—</dd>
      <dt>概念 id</dt><dd id="d-id">—</dd>
    </dl>
  </aside>
</main>
<footer>掌握度颜色：红=薄弱（&lt;0.45）黄=待关注（0.45–0.75）绿=已掌握（&gt;0.75，需测验确认）
  灰=未探索（没问过不等于不会）。本页数据已内嵌，但图表库 ECharts 从 CDN 加载，离线打开需联网。</footer>
<script src="{ECHARTS_CDN}"></script>
<script>
"use strict";
const GRAPH_DATA = {_embed_json(data)};
const chartEl = document.getElementById("chart");

function escapeHtml(s) {{
  return String(s).replace(/[&<>"']/g, function (ch) {{
    return {{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}}[ch];
  }});
}}

function showDetail(node) {{
  // 全部用 textContent 写入，概念名含特殊字符也不会注入页面
  document.getElementById("d-name").textContent = node.name;
  document.getElementById("d-chapter").textContent = node.chapter;
  document.getElementById("d-state").textContent = node.state_label;
  document.getElementById("d-dot").style.background = node.color;
  document.getElementById("d-mastery").textContent =
    node.mastery === null ? "未探索（暂无数据）"
                          : node.mastery.toFixed(2) + "（" + Math.round(node.mastery * 100) + "%）";
  document.getElementById("d-ask").textContent = String(node.ask_count) + " 次";
  document.getElementById("d-prereqs").textContent =
    node.prerequisites.length ? node.prerequisites.join("、") : "无（起点概念）";
  document.getElementById("d-id").textContent = node.id;
}}

if (typeof echarts === "undefined") {{
  chartEl.textContent = "图表库 ECharts 未能从 CDN（cdn.jsdelivr.net）加载：" +
    "本页离线打开需联网，请联网后刷新。概念数据已内嵌在页面中，未丢失。";
}} else {{
  const chart = echarts.init(chartEl);
  const baseNodes = GRAPH_DATA.nodes.map(function (n) {{
    return {{
      id: n.id, name: n.name, category: n.category,
      symbolSize: 14 + Math.min(n.ask_count, 6) * 2 + (n.mastery === null ? 0 : 4),
      itemStyle: {{ color: n.color, borderColor: "#ffffff", borderWidth: 1 }},
      label: {{ show: true, position: "right", fontSize: 10, color: "#374151" }},
      raw: n
    }};
  }});
  const option = {{
    tooltip: {{
      formatter: function (p) {{
        if (p.dataType === "edge") {{
          return escapeHtml(p.data.source_name) + " → " + escapeHtml(p.data.target_name);
        }}
        const n = p.data.raw;
        const m = n.mastery === null ? "未探索" : n.mastery.toFixed(2);
        return "<b>" + escapeHtml(n.name) + "</b><br>" + escapeHtml(n.chapter) +
               "<br>状态：" + escapeHtml(n.state_label) + " · 掌握度：" + m +
               "<br>提问 " + n.ask_count + " 次";
      }}
    }},
    legend: [{{ data: GRAPH_DATA.categories.map(function (c) {{ return c.name; }}),
                bottom: 0, type: "scroll" }}],
    series: [{{
      type: "graph",
      layout: "force",
      roam: true,
      draggable: true,
      categories: GRAPH_DATA.categories,
      data: baseNodes,
      links: GRAPH_DATA.edges,
      edgeSymbol: ["none", "arrow"],
      edgeSymbolSize: 7,
      lineStyle: {{ color: "#cbd5e1", width: 1, curveness: 0.08 }},
      emphasis: {{ focus: "adjacency", lineStyle: {{ width: 2, color: "#64748b" }} }},
      force: {{ repulsion: 140, edgeLength: [60, 150], gravity: 0.08, layoutAnimation: true }}
    }}]
  }};
  chart.setOption(option);
  window.addEventListener("resize", function () {{ chart.resize(); }});

  chart.on("click", function (params) {{
    if (params.dataType === "node" && params.data && params.data.raw) {{
      showDetail(params.data.raw);
    }}
  }});

  function searchConcept() {{
    const status = document.getElementById("search-status");
    const q = document.getElementById("search-input").value.trim().toLowerCase();
    if (!q) {{ status.textContent = ""; return; }}
    const match = function (n, exact) {{
      const terms = [n.name, n.id].concat(n.aliases || []);
      return terms.some(function (t) {{
        const s = String(t).toLowerCase();
        return exact ? s === q : s.indexOf(q) !== -1;
      }});
    }};
    const node = GRAPH_DATA.nodes.find(function (n) {{ return match(n, true); }}) ||
                 GRAPH_DATA.nodes.find(function (n) {{ return match(n, false); }});
    if (!node) {{
      status.textContent = "未找到概念：" + q;
      return;
    }}
    // 高亮定位：放大目标节点并描边，其余恢复原样
    const nodes = baseNodes.map(function (bn) {{
      if (bn.id !== node.id) return bn;
      return Object.assign({{}}, bn, {{
        symbolSize: bn.symbolSize + 14,
        itemStyle: {{ color: bn.itemStyle.color, borderColor: "#111827", borderWidth: 3 }},
        label: {{ show: true, position: "right", fontSize: 14, fontWeight: "bold", color: "#111827" }}
      }});
    }});
    chart.setOption({{ series: [{{ data: nodes }}] }});
    const idx = GRAPH_DATA.nodes.findIndex(function (n) {{ return n.id === node.id; }});
    chart.dispatchAction({{ type: "highlight", seriesIndex: 0, dataIndex: idx }});
    chart.dispatchAction({{ type: "showTip", seriesIndex: 0, dataIndex: idx }});
    showDetail(node);
    status.textContent = "已定位：" + node.name + "（" + node.chapter + "，" + node.state_label + "）";
  }}
  document.getElementById("search-btn").addEventListener("click", searchConcept);
  document.getElementById("search-input").addEventListener("keydown", function (e) {{
    if (e.key === "Enter") searchConcept();
  }});
}}
</script>
</body>
</html>
"""


def interactive_graph_html(db_path=None, user_id="default_user",
                           title="并行计算知识图谱（交互式）",
                           now=None, limit=None) -> str:
    """
    便捷函数：读掌握度账本生成交互图谱 HTML。
    db_path 默认 Learning_Assistant/db/conversations.db；
    库文件不存在时按无数据处理（全灰 + 引导提示），不新建空库文件。
    """
    db_path = db_path or DEFAULT_DB_PATH
    mastery_map = fetch_mastery(db_path, user_id) if os.path.exists(db_path) else {}
    return render_interactive_html(mastery_map, user_id=user_id, title=title,
                                   now=now, limit=limit)
