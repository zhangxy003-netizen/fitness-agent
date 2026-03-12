"""
Training Planning Agent: 制定个性化训练计划，基于ReAct Agent框架
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
import time

from src.utils.state_definition import AgentState
from src.tools.mcp_client import get_mcp_tools
from src.utils.logging_config import setup_logger, ERROR_ICON, SUCCESS_ICON, WAIT_ICON
from src.utils.execution_logger import get_execution_logger
from dotenv import load_dotenv

load_dotenv(override=True)
logger = setup_logger(__name__)


async def fundamental_agent(state: AgentState) -> AgentState:
    """训练规划Agent：为用户制定个性化训练计划"""
    logger.info(f"{WAIT_ICON} TrainingAgent: 开始制定训练计划")

    execution_logger = get_execution_logger()
    agent_name = "fundamental_agent"

    current_data = state.get("data", {})
    current_messages = state.get("messages", [])
    current_metadata = state.get("metadata", {})
    user_query = current_data.get("query")

    execution_logger.log_agent_start(agent_name, {
        "user_query": user_query,
        "input_data_keys": list(current_data.keys())
    })

    if not user_query:
        logger.error(f"{ERROR_ICON} TrainingAgent: 缺少用户查询")
        current_data["training_analysis_error"] = "User query is missing."
        execution_logger.log_agent_complete(agent_name, current_data, 0, False, "User query is missing")
        return {"data": current_data, "messages": current_messages, "metadata": current_metadata}

    agent_start_time = time.time()

    try:
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")

        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.3,
            max_tokens=3000
        )

        try:
            mcp_tools = await get_mcp_tools()
            agent = create_react_agent(llm, mcp_tools)

            # 从state取健身用户信息
            weight = current_data.get('weight', '未知')
            height = current_data.get('height', '未知')
            goal = current_data.get('goal', '未知')
            frequency = current_data.get('frequency', '未知')
            equipment = current_data.get('equipment', '未知')
            gender = current_data.get('gender', '未知')

            agent_input = f"""请为以下用户制定个性化训练计划。

用户信息：
- 性别：{gender}
- 体重：{weight}
- 身高：{height}
- 训练目标：{goal}
- 每周频率：{frequency}
- 可用器械：{equipment}

请从以下8个维度进行训练规划分析：
1. 目标分析：明确训练目标对应的核心原则（减脂/增肌/塑形）
2. 训练频率与分化：根据每周天数推荐分化方式
3. 动作选择：针对目标肌群的训练动作列表
4. 训练量与强度：每个动作的组数、次数和建议重量
5. 周计划安排：结合用户器械个性化调整
6. 有氧运动建议：类型、频率和时长
7. 渐进超负荷方案：4-8周内如何逐步增加强度
8. 注意事项：热身、拉伸、休息日安排和常见损伤预防

请给出专业的训练建议。"""

            input_data = {"messages": [HumanMessage(content=agent_input)]}
            start_time = time.time()
            response = await agent.ainvoke(input_data)
            execution_time = time.time() - start_time

            final_output = "No analysis generated."
            if "messages" in response and isinstance(response["messages"], list):
                ai_messages = [msg for msg in response["messages"] if isinstance(msg, AIMessage)]
                if ai_messages:
                    final_output = ai_messages[-1].content

            current_data["training_analysis"] = final_output
            current_metadata["fundamental_agent_executed"] = True

            updated_messages = current_messages + [{"role": "assistant", "content": "训练规划已完成"}]

            total_execution_time = time.time() - agent_start_time
            execution_logger.log_agent_complete(agent_name, {
                "training_analysis_length": len(final_output),
            }, total_execution_time, True)

            return {"data": current_data, "messages": updated_messages, "metadata": current_metadata}

        except Exception as e:
            logger.error(f"{ERROR_ICON} TrainingAgent: 执行出错: {e}", exc_info=True)
            current_data["training_analysis"] = f"训练规划出现错误: {str(e)}"
            execution_logger.log_agent_complete(agent_name, current_data, time.time() - agent_start_time, False, str(e))
            return {"data": current_data, "messages": current_messages, "metadata": current_metadata}

    except Exception as e:
        logger.error(f"{ERROR_ICON} TrainingAgent: 执行出错: {e}", exc_info=True)
        current_data["training_analysis_error"] = f"Error: {e}"
        execution_logger.log_agent_complete(agent_name, current_data, time.time() - agent_start_time, False, str(e))
        return {"data": current_data, "messages": current_messages, "metadata": current_metadata}