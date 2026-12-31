import json
import re
import os
import time
import platform
from typing import List
from langchain.tools import tool
import graphviz


# ---------------------------------------------------------
# 1. 字体与样式配置
# ---------------------------------------------------------
def get_graphviz_font():
    if platform.system() == 'Windows':
        return 'Microsoft YaHei'
    elif platform.system() == 'Darwin':
        return 'PingFang SC'
    else:
        return 'Noto Sans CJK SC'


FONT_NAME = get_graphviz_font()
COLOR_SCHEME = {
    'core':         {'fillcolor': '#1D4ED8', 'fontcolor': '#FFFFFF', 'shape': 'ellipse',
                     'style': 'filled,bold', 'fontsize': '20', 'color': '#1E3A8A'},
    'sub_concept':  {'fillcolor': '#DBEAFE', 'fontcolor': '#1E3A8A', 'shape': 'box',
                     'style': 'filled,rounded', 'fontsize': '15', 'color': '#3B82F6'},
    'prerequisite': {'fillcolor': '#FEF3C7', 'fontcolor': '#92400E', 'shape': 'box',
                     'style': 'filled,rounded', 'fontsize': '15', 'color': '#F59E0B'},
    'application':  {'fillcolor': '#D1FAE5', 'fontcolor': '#065F46', 'shape': 'box',
                     'style': 'filled,rounded', 'fontsize': '15', 'color': '#10B981'},
    'default':      {'fillcolor': '#F3F4F6', 'fontcolor': '#374151', 'shape': 'box',
                     'style': 'filled,rounded', 'fontsize': '15', 'color': '#9CA3AF'},
}
# 图例：类型 -> 中文名，渲染在图角落说明颜色含义
TYPE_LABELS = {'core': '核心概念', 'sub_concept': '子概念',
               'prerequisite': '前置知识', 'application': '应用场景'}


# ---------------------------------------------------------
# 2. 核心逻辑：LLM 动态提取概念与关系
# ---------------------------------------------------------
def extract_graph_data_from_llm(query: str, context: str) -> dict:
    from Common.llm import llm_chart
    prompt = f"""
你是一个并行计算领域的知识图谱提取专家。请根据以下参考资料和用户查询，提取出构建知识图谱所需的节点和边。
【重要限制】：为了保证图谱清晰，提取的节点总数不得超过 15 个，只提取最核心的要素！
用户查询：{query}
参考资料：
{context}
请严格按以下JSON格式输出，不要包含任何其他文字或Markdown标记：
{{
  "central_concept": "核心概念名称",
  "nodes": [
    {{"id": "核心概念名称", "type": "core"}},
    {{"id": "子概念1", "type": "sub_concept"}},
    {{"id": "前置知识1", "type": "prerequisite"}},
    {{"id": "应用场景1", "type": "application"}}
  ],
  "edges": [
    {{"source": "核心概念名称", "target": "子概念1", "label": "包含"}},
    {{"source": "前置知识1", "target": "核心概念名称", "label": "前置依赖"}}
  ]
}}
要求：
1. 节点的 `type` 只能是: core(核心), sub_concept(子概念/细分), prerequisite(前置知识), application(应用场景)。
2. 必须包含 1 个 core 节点，3-10个其他类型节点。
3. 边的 `label` 要精炼（如：包含、依赖、细分、应用、对比等）。
4. 节点内容必须基于参考资料，切勿编造。
"""
    # 第 14 项：Pydantic 结构校验 + 失败把错误回喂 LLM 修复，最多重试 2 次
    from Common.graph_schema import parse_graph_json
    last_error = None
    current_prompt = prompt
    for attempt in range(3):  # 首次 + 2 次修复重试
        response = llm_chart.invoke(current_prompt)
        content = response.content if hasattr(response, "content") else str(response)
        try:
            return parse_graph_json(content, query)
        except Exception as e:
            last_error = e
            print(f"[KG] 图谱 JSON 校验失败（第 {attempt + 1} 次）: {e}")
            current_prompt = (
                prompt
                + f"\n\n你上一次的输出无法通过校验，错误是：{e}\n"
                + f"上一次输出：\n{content[:1500]}\n"
                + "请修正后重新输出严格符合格式的 JSON，不要任何其他文字。")
    print(f"[KG] 重试耗尽，降级为单节点图: {last_error}")
    return {
        "central_concept": query,
        "nodes": [{"id": query, "type": "core"}],
        "edges": []
    }


# ---------------------------------------------------------
# 3. 核心逻辑：Graphviz 渲染并保存本地
# ---------------------------------------------------------
def render_and_save_graph(data: dict, query: str) -> str:
    central_concept = data.get('central_concept', '未知主题')
    nodes = data.get('nodes', [])
    edges = data.get('edges', [])
    # 放射布局：核心概念居中，其余节点环绕，比左右分层更像知识图谱
    dot = graphviz.Digraph(
        comment=f'Knowledge Graph: {central_concept}',
        format='png',
        engine='twopi'
    )
    dot.attr(
        root=central_concept,
        bgcolor='white',
        pad='0.6',
        ranksep='2.2',
        overlap='false',
        splines='curved',
        dpi='200',
        fontname=FONT_NAME,
        label=f'« {central_concept} » 知识图谱',
        labelloc='t',
        fontsize='26',
        fontcolor='#111827'
    )
    dot.attr(
        'edge',
        color='#9CA3AF',
        arrowsize='0.9',
        fontname=FONT_NAME,
        fontsize='12',
        fontcolor='#4B5563',
        penwidth='1.6'
    )
    def wrap_label(text, width=10):
        """长节点名折行，避免单个节点过宽。"""
        if len(text) <= width:
            return text
        return '\n'.join(text[i:i+width] for i in range(0, len(text), width))
    node_ids = set()
    for node in nodes:
        node_id = node['id']
        node_type = node.get('type', 'default')
        node_ids.add(node_id)
        style = COLOR_SCHEME.get(node_type, COLOR_SCHEME['default'])
        dot.node(
            node_id,
            label=wrap_label(node_id),
            fillcolor=style['fillcolor'],
            fontcolor=style['fontcolor'],
            shape=style['shape'],
            style=style['style'],
            fontsize=style['fontsize'],
            fontname=FONT_NAME,
            penwidth='2.2' if node_type == 'core' else '1.4',
            color=style['color'],
            margin='0.18,0.10'
        )
    for edge in edges:
        source = edge.get('source')
        target = edge.get('target')
        label = edge.get('label', '')
        if source in node_ids and target in node_ids:
            dot.edge(source, target, label=label)
    # 图例子图：只列出图中实际出现的类型
    present = [t for t in TYPE_LABELS if any(n.get('type') == t for n in nodes)]
    if len(present) > 1:
        with dot.subgraph(name='cluster_legend') as legend:
            legend.attr(label='图例', fontsize='13', fontcolor='#6B7280',
                        color='#E5E7EB', style='rounded', fontname=FONT_NAME)
            for t in present:
                st = COLOR_SCHEME[t]
                legend.node(f'__legend_{t}', label=TYPE_LABELS[t], shape='box',
                            style='filled,rounded', fillcolor=st['fillcolor'],
                            fontcolor=st['fontcolor'], color=st['color'],
                            fontsize='12', fontname=FONT_NAME)
    # 确保保存目录存在
    # 保存到项目根 generated_graphs，与 fastapi 的 /graphs 静态挂载一致
    # （v1 存 Learning_Assistant/generated_graphs，前端访问不到图）
    from pathlib import Path
    save_dir = str(Path(__file__).resolve().parents[2] / "generated_graphs")
    os.makedirs(save_dir, exist_ok=True)
    # 生成安全文件名
    timestamp = int(time.time() * 1000)
    safe_query = re.sub(r'[^\w]', '_', query)[:20]
    filename = f"kg_{safe_query}_{timestamp}"
    filepath = os.path.join(save_dir, filename)
    # 渲染并保存为 PNG
    dot.render(filepath, cleanup=True)
    # 返回相对 URL (需配合 FastAPI 静态文件挂载)
    return f"/graphs/{filename}.png"


# ---------------------------------------------------------
# 4. 核心生成函数 (直接调用，不走Agent)
# ---------------------------------------------------------
def generate_knowledge_graph_core(topic: str) -> str:
    try:
        from Rag_Agent.Rag_Node import rag_search
        docs = rag_search(topic, top_k=5)
        context = "\n".join([d.page_content for d in docs])
        if not context.strip():
            return "未在知识库中检索到相关信息，无法生成图谱。"
        graph_data = extract_graph_data_from_llm(topic, context)
        image_url = render_and_save_graph(graph_data, topic)
        # 生成图谱结构摘要，供 final_agent 精准解析，防止 LLM 瞎编或输出冗余工程细节
        summary_lines = ["【图谱结构摘要】"]
        nodes_summary = [f"{n['id']}({n['type']})" for n in graph_data.get('nodes', [])]
        edges_summary = [f"{e['source']} -[{e['label']}]-> {e['target']}" for e in graph_data.get('edges', [])]
        summary_lines.append("核心节点: " + ", ".join(nodes_summary))
        summary_lines.append("主要关系: " + "; ".join(edges_summary))
        structure_summary = "\n".join(summary_lines)
        # 返回图片 Markdown + 结构摘要
        return f"![知识图谱: {topic}]({image_url})\n\n{structure_summary}"
    except Exception as e:
        return f"知识图谱生成失败: {str(e)}。请检查系统是否已安装 Graphviz。"


@tool
def generate_knowledge_graph(topic: str) -> str:
    """生成高清、专业的并行计算知识图谱。"""
    return generate_knowledge_graph_core(topic)

# ---------------------------------------------------------
# 5. 掌握度着色图谱（薄弱点三期）
# ---------------------------------------------------------
MASTERY_COLORS = {
    'weak':       {'fillcolor': '#FEE2E2', 'fontcolor': '#991B1B', 'color': '#EF4444'},
    'watch':      {'fillcolor': '#FEF3C7', 'fontcolor': '#92400E', 'color': '#F59E0B'},
    'mastered':   {'fillcolor': '#D1FAE5', 'fontcolor': '#065F46', 'color': '#10B981'},
    'unexplored': {'fillcolor': '#F3F4F6', 'fontcolor': '#6B7280', 'color': '#9CA3AF'},
}
MASTERY_LABELS = {'weak': '🔴 薄弱', 'watch': '🟡 待关注',
                  'mastered': '🟢 已掌握', 'unexplored': '⚪ 未探索'}


def render_mastery_graph(picked: list, title: str = "我的掌握度图谱") -> str:
    """
    picked: [(concept_id, shown_mastery_or_None)]，来自 mastery.select_graph_concepts。
    节点按三态着色并标注掌握度分数，边为先修关系（先修 -> 概念）。
    返回相对 URL /graphs/xxx.png，调用方拼绝对地址显示。
    """
    from Common.concepts import CONCEPT_BY_ID
    from Common.mastery import state_of
    dot = graphviz.Digraph(comment='Mastery Graph', format='png', engine='dot')
    dot.attr(rankdir='LR', bgcolor='white', pad='0.6', nodesep='0.55',
             ranksep='1.4', splines='curved', dpi='200', fontname=FONT_NAME,
             label=f'« {title} »', labelloc='t', fontsize='26',
             fontcolor='#111827')
    dot.attr('edge', color='#9CA3AF', arrowsize='0.8', fontname=FONT_NAME,
             fontsize='11', fontcolor='#4B5563', penwidth='1.4')
    picked_ids = {cid for cid, _m in picked}
    for cid, shown in picked:
        c = CONCEPT_BY_ID.get(cid, {'name': cid})
        state = state_of(shown)
        st = MASTERY_COLORS[state]
        label = c['name'] if shown is None else f"{c['name']}\\n{shown:.2f}"
        dot.node(cid, label=label, shape='box', style='filled,rounded',
                 fillcolor=st['fillcolor'], fontcolor=st['fontcolor'],
                 color=st['color'], fontsize='14', fontname=FONT_NAME,
                 penwidth='1.6' if state == 'weak' else '1.2',
                 margin='0.16,0.09')
    for cid, _m in picked:
        for pre in CONCEPT_BY_ID.get(cid, {}).get('prerequisites', []):
            if pre in picked_ids:
                dot.edge(pre, cid)
    with dot.subgraph(name='cluster_legend') as legend:
        legend.attr(label='图例', fontsize='13', fontcolor='#6B7280',
                    color='#E5E7EB', style='rounded', fontname=FONT_NAME)
        for state in ('weak', 'watch', 'mastered', 'unexplored'):
            st = MASTERY_COLORS[state]
            legend.node(f'__mlegend_{state}', label=MASTERY_LABELS[state],
                        shape='box', style='filled,rounded',
                        fillcolor=st['fillcolor'], fontcolor=st['fontcolor'],
                        color=st['color'], fontsize='12', fontname=FONT_NAME)
    from pathlib import Path
    save_dir = str(Path(__file__).resolve().parents[2] / "generated_graphs")
    os.makedirs(save_dir, exist_ok=True)
    filename = f"mastery_graph_{int(time.time() * 1000)}"
    dot.render(os.path.join(save_dir, filename), cleanup=True)
    return f"/graphs/{filename}.png"
