"""
Summary Agent: 汇总各Agent分析结果，生成个人健身报告
"""
import os
import time
from typing import Dict, Any
from langchain_openai import ChatOpenAI

from src.utils.state_definition import AgentState
from src.utils.logging_config import setup_logger, ERROR_ICON, SUCCESS_ICON, WAIT_ICON
from src.utils.execution_logger import get_execution_logger
from dotenv import load_dotenv

load_dotenv(override=True)
logger = setup_logger(__name__)


async def summary_agent(state: AgentState) -> Dict[str, Any]:
    """汇总训练、营养、进度三个Agent的结果，生成完整健身报告"""
    logger.info(f"{WAIT_ICON} SummaryAgent: 开始生成健身报告")

    execution_logger = get_execution_logger()
    agent_name = "summary_agent"

    current_data = state.get("data", {})
    messages = state.get("messages", [])
    user_query = current_data.get("query", "")

    execution_logger.log_agent_start(agent_name, {
        "user_query": user_query,
        "available_analyses": {
            "training": "training_analysis" in current_data,
            "nutrition": "nutrition_analysis" in current_data,
            "progress": "progress_analysis" in current_data,
        },
        "input_data_keys": list(current_data.keys())
    })

    agent_start_time = time.time()

    # 读取前3个Agent的结果
    training_analysis = current_data.get("training_analysis", "Not available")
    nutrition_analysis = current_data.get("nutrition_analysis", "Not available")
    progress_analysis = current_data.get("progress_analysis", "Not available")

    # 错误检查
    errors = []
    if "training_analysis_error" in current_data:
        errors.append(f"训练规划错误: {current_data['training_analysis_error']}")
    if "nutrition_analysis_error" in current_data:
        errors.append(f"营养分析错误: {current_data['nutrition_analysis_error']}")
    if "progress_analysis_error" in current_data:
        errors.append(f"进度追踪错误: {current_data['progress_analysis_error']}")

    # 用户信息
    gender = current_data.get("gender", "未知")
    weight = current_data.get("weight", "未知")
    height = current_data.get("height", "未知")
    goal = current_data.get("goal", "未知")
    frequency = current_data.get("frequency", "未知")

    try:
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")

        if not all([api_key, base_url, model_name]):
            logger.error(f"{ERROR_ICON} SummaryAgent: 缺少API环境变量")
            current_data["summary_error"] = "Missing OpenAI environment variables."
            execution_logger.log_agent_complete(agent_name, current_data, time.time() - agent_start_time, False, "Missing env vars")
            return {"data": current_data, "messages": messages}

        current_time_info = current_data.get("current_time_info", "未知时间")
        current_date = current_data.get("current_date", "未知日期")

        system_prompt = """你是一位专业的私人健身顾问，负责创建全面的个人健身报告。

你的任务是综合三种不同的分析结果：
1. 训练规划分析
2. 营养饮食分析
3. 进度追踪分析

报告必须包含以下部分：

# 个人健身报告

## 执行摘要
[3-5句话总结用户情况和核心建议]

## 用户概况
[整理用户基本信息、目标、当前状态]

## 训练计划
[详细的周训练安排，含每日动作、组数、次数]

## 营养方案
[每日热量目标、三大营养素分配、一日三餐示例]

## 进度规划
[4周/8周/12周里程碑，关键监测指标]

## 注意事项
[伤病预防、训练禁忌、饮食风险]

## 综合建议
[优先执行的3个行动建议]

输出必须是有效的Markdown格式，不要包含```markdown或```代码块标记，直接输出纯Markdown内容。"""

        summary_prompt_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""
请根据以下三个专项分析，为用户生成完整的个人健身报告。

用户原始需求：{user_query}

用户基本信息：
- 性别：{gender}
- 体重：{weight}
- 身高：{height}
- 目标：{goal}
- 每周频率：{frequency}

训练规划分析：
{training_analysis}

营养饮食分析：
{nutrition_analysis}

进度追踪分析：
{progress_analysis}

{"分析过程中的问题：" if errors else ""}
{". ".join(errors) if errors else ""}

请生成专业完整的Markdown格式健身报告，不要包含代码块标记。
报告末尾注明生成时间：{current_time_info}
"""}
        ]

        logger.info(f"{WAIT_ICON} SummaryAgent: 调用LLM生成报告...")

        model_config = {
            "model": model_name,
            "temperature": 0.5,
            "max_tokens": 10000,
            "api_base": base_url
        }

        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0.5,
            max_tokens=10000
        )

        llm_start_time = time.time()
        llm_message = await llm.ainvoke(summary_prompt_messages)
        final_report = llm_message.content
        llm_execution_time = time.time() - llm_start_time

        execution_logger.log_llm_interaction(
            agent_name=agent_name,
            interaction_type="summary_generation",
            input_messages=summary_prompt_messages,
            output_content=final_report,
            model_config=model_config,
            execution_time=llm_execution_time
        )

        final_report = final_report.replace("```markdown", "").replace("```", "").strip()

        logger.info(f"{SUCCESS_ICON} SummaryAgent: 报告生成完成")

        # 保存报告文件
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_query = user_query.replace(" ", "_")[:30]
        report_filename = f"fitness_report_{safe_query}_{timestamp}.md"

        reports_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, report_filename)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(final_report)

        logger.info(f"{SUCCESS_ICON} SummaryAgent: 报告已保存到 {report_path}")

        current_data["final_report"] = final_report
        current_data["report_path"] = report_path

        total_execution_time = time.time() - agent_start_time
        execution_logger.log_agent_complete(agent_name, {
            "final_report_length": len(final_report),
            "report_path": report_path,
            "llm_execution_time": llm_execution_time,
            "total_execution_time": total_execution_time
        }, total_execution_time, True)

        return {"data": current_data, "messages": messages}

    except Exception as e:
        logger.error(f"{ERROR_ICON} SummaryAgent: 报告生成出错: {e}", exc_info=True)
        current_data["summary_error"] = f"Error: {e}"

        error_report = f"""# 健身报告生成出错

**错误信息**: {e}

## 可用分析片段

- 训练规划: {"已完成" if training_analysis != "Not available" else "未完成"}
- 营养分析: {"已完成" if nutrition_analysis != "Not available" else "未完成"}
- 进度追踪: {"已完成" if progress_analysis != "Not available" else "未完成"}
"""
        current_data["final_report"] = error_report

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        report_filename = f"fitness_error_report_{timestamp}.md"
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, report_filename)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(error_report)

        current_data["report_path"] = report_path
        execution_logger.log_agent_complete(agent_name, current_data, time.time() - agent_start_time, False, str(e))
        return {"data": current_data, "messages": messages}