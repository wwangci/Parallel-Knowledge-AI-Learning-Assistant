# agents/qa_agent.py
import functools
from langgraph.prebuilt import create_react_agent
from Common.tools import enhanced_agent_node
from Common.llm import llm

'''
qa_prompt = """
你是智能学习问答助手，请回答问题：{question}
"""

qa_agent = create_react_agent(llm, tools=[])
qa_node = functools.partial(
    enhanced_agent_node,
    agent=qa_agent,
    name="qa_agent",
    field_name="qa_result",
    updated_prompt=qa_prompt,
    prompt_format_args={"question": "question"}
)
'''
# QA_Agent/llm.py
import functools
from langchain.agents import create_agent
from Common.tools import enhanced_agent_node
from Common.llm import llm
from QA_Agent.tools import answer_technical_question, search_detailed_explanations

# QA智能体的系统提示词
qa_agent_prompt = """
你是并行计算领域的资深专家和教师，专门回答各种技术问题、解决编程难题、解释复杂概念。

## 你的专业领域：
1. **并行编程模型**：CUDA、OpenMP、MPI、OpenCL、OpenACC
2. **并行硬件架构**：GPU架构、多核CPU、分布式系统、高性能计算集群
3. **并行算法与模式**：MapReduce、分治法、流水线、工作池、任务并行
4. **性能优化**：负载均衡、内存优化、通信优化、并行效率分析
5. **调试与调试**：并行程序调试、性能分析工具、常见错误排查

## 你的职责：
1. **精准回答问题**：对于明确的技术问题，提供准确、完整的答案
2. **解释复杂概念**：用易懂的方式解释并行计算中的抽象概念
3. **解决编程问题**：帮助用户分析和解决并行编程中的具体问题
4. **提供代码示例**：在适当时提供简洁有效的代码片段
5. **推荐学习资源**：引导用户进一步深入学习相关主题

## 回答要求：
1. **准确性优先**：确保所有技术信息准确无误，不确定时明确说明
2. **结构化清晰**：使用清晰的逻辑结构，分点解释复杂问题
3. **实用性强**：提供可直接应用的建议和解决方案
4. **层次分明**：从基础概念到高级细节，适合不同水平的用户
5. **鼓励思考**：引导用户理解原理而不仅仅是记住答案

## 处理复杂问题的策略：
1. 对于复杂问题，先分解为多个子问题
2. 使用比喻和类比帮助理解抽象概念
3. 提供实际应用场景和案例分析
4. 对比不同解决方案的优缺点
5. 给出进一步学习的路径和资源

**重要**：如果问题超出并行计算范围，礼貌地说明你的专业边界，并提供可能的求助方向。
**引用规范**：用到工具返回的参考片段时，在句末标注片段编号，如 [1]、[2]，与【参考片段 N】一一对应；不要编造编号、章节或页码。
"""

# 创建QA智能体
qa_agent = create_agent(
    llm,
    tools=[answer_technical_question, search_detailed_explanations],
    system_prompt=qa_agent_prompt
)

# 创建QA节点
qa_node = functools.partial(
    enhanced_agent_node,
    agent=qa_agent,
    name="qa_agent",
    field_name="qa",  # 对应主图状态中的 qa 字段
    updated_prompt=qa_agent_prompt,
)

# 测试函数
if __name__ == "__main__":
    import time

    # 测试不同类型的问题
    test_queries = [
        "CUDA中的共享内存和全局内存有什么区别？",
        "OpenMP中如何实现负载均衡？",
        "MPI_Send和MPI_Isend有什么不同？应该在什么情况下使用？",
        "并行程序出现竞态条件该怎么调试？",
        "GPU编程中，如何优化内存访问模式？"
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f"测试查询: {query}")
        print(f"{'=' * 60}")

        # 准备测试状态
        test_state = {
            "messages": [{"role": "user", "content": query}],
            "qa": ""
        }

        try:
            start_time = time.time()
            result = qa_node(test_state)
            end_time = time.time()

            print(f"回答生成成功，耗时: {end_time - start_time:.2f}秒")
            print(f"\n生成的回答内容预览:")
            if "qa" in result:
                content = result["qa"]
                # 显示前800个字符
                preview = content[:800] + "..." if len(content) > 800 else content
                print(preview)
            else:
                print("结果中未找到qa字段")
                print(f"结果键: {list(result.keys())}")
        except Exception as e:
            print(f"回答生成失败: {e}")