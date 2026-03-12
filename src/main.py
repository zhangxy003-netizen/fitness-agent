from src.utils.logging_config import setup_logger, SUCCESS_ICON, ERROR_ICON, WAIT_ICON
from src.utils.state_definition import AgentState
from src.utils.execution_logger import initialize_execution_logger, finalize_execution_logger, get_execution_logger
from src.agents.summary_agent import summary_agent
from src.agents.value_agent import value_agent
from src.agents.technical_agent import technical_agent
from src.agents.fundamental_agent import fundamental_agent
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import argparse
import asyncio
import os
import sys
import re
from datetime import datetime

logger = setup_logger(__name__)
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

load_dotenv(override=True)

logger.info(f"Environment Variables Loaded:")
logger.info(f"  OPENAI_COMPATIBLE_MODEL: {os.getenv('OPENAI_COMPATIBLE_MODEL', 'Not Set')}")
logger.info(f"  OPENAI_COMPATIBLE_BASE_URL: {os.getenv('OPENAI_COMPATIBLE_BASE_URL', 'Not Set')}")
logger.info(f"  OPENAI_COMPATIBLE_API_KEY: {'*' * 20 if os.getenv('OPENAI_COMPATIBLE_API_KEY') else 'Not Set'}")

logger = setup_logger(__name__)


async def main():
    execution_logger = initialize_execution_logger()
    logger.info(f"{SUCCESS_ICON} 执行日志系统已初始化，日志目录: {execution_logger.execution_dir}")

    try:
        # 构建LangGraph工作流
        workflow = StateGraph(AgentState)
        workflow.add_node("start_node", lambda state: state)
        workflow.add_node("fundamental_analyst", fundamental_agent)  # 训练规划
        workflow.add_node("technical_analyst", technical_agent)      # 营养分析
        workflow.add_node("value_analyst", value_agent)              # 进度追踪
        workflow.add_node("summarizer", summary_agent)

        workflow.set_entry_point("start_node")
        workflow.add_edge("start_node", "fundamental_analyst")
        workflow.add_edge("start_node", "technical_analyst")
        workflow.add_edge("start_node", "value_analyst")
        workflow.add_edge("fundamental_analyst", "summarizer")
        workflow.add_edge("technical_analyst", "summarizer")
        workflow.add_edge("value_analyst", "summarizer")
        workflow.add_edge("summarizer", END)

        app = workflow.compile()

        # 命令行参数
        parser = argparse.ArgumentParser(description="健身顾问Agent")
        parser.add_argument("--command", type=str, required=False,
            help="用户健身需求，例如：'我是男生，75kg，172cm，目标减脂，每周练4天，有哑铃'")
        args = parser.parse_args()

        if args.command:
            user_query = args.command
        else:
            print("\n╔══════════════════════════════════════════════╗")
            print("║         🏋️  私人健身顾问 Agent 系统           ║")
            print("║                                              ║")
            print("║  🏃 训练规划  │  🥗 营养方案  │  📈 进度追踪  ║")
            print("╚══════════════════════════════════════════════╝")
            print("\n💡 请用自然语言描述你的情况，例如：")
            print("  • 我是男生，75kg，172cm，目标减脂，每周能练4天，有哑铃和跑步机")
            print("  • 女生，55kg，165cm，想增肌塑形，每周3天，健身房全器械")
            print("\n" + "─" * 50 + "\n")
            user_query = input("💬 请输入你的健身需求: ")
            while not user_query.strip():
                print(f"{ERROR_ICON} 输入不能为空，请重新输入！")
                user_query = input("请输入你的健身需求: ")

        execution_logger.log_agent_start("main", {"user_query": user_query})

        # 从自然语言提取用户体征信息
        weight = None
        height = None
        goal = None
        frequency = None
        gender = None
        equipment = None

        # 提取体重（如：75kg、75公斤）
        weight_match = re.search(r'(\d+)\s*(?:kg|公斤|斤)', user_query)
        if weight_match:
            weight = weight_match.group(0)

        # 提取身高（如：172cm、172厘米）
        height_match = re.search(r'(\d+)\s*(?:cm|厘米)', user_query)
        if height_match:
            height = height_match.group(0)

        # 提取训练频率（如：每周4天、每周练4次）
        freq_match = re.search(r'每周[练训]?(\d+)[天次]', user_query)
        if freq_match:
            frequency = f"每周{freq_match.group(1)}天"

        # 提取性别
        if '男' in user_query:
            gender = '男'
        elif '女' in user_query:
            gender = '女'

        # 提取目标
        if '减脂' in user_query or '减肥' in user_query:
            goal = '减脂'
        elif '增肌' in user_query:
            goal = '增肌'
        elif '塑形' in user_query:
            goal = '塑形'
        elif '增重' in user_query:
            goal = '增重'
        else:
            goal = '综合健身'

        # 提取器械
        equipment_keywords = ['哑铃', '杠铃', '跑步机', '健身房', '弹力带', '壶铃', '无器械', '徒手']
        found_equipment = [kw for kw in equipment_keywords if kw in user_query]
        equipment = '、'.join(found_equipment) if found_equipment else '通用器械'

        logger.info(f"提取用户信息 - 性别:{gender} 体重:{weight} 身高:{height} 目标:{goal} 频率:{frequency} 器械:{equipment}")

        # 获取当前时间
        current_datetime = datetime.now()
        current_date_cn = current_datetime.strftime("%Y年%m月%d日")
        current_date_en = current_datetime.strftime("%Y-%m-%d")
        current_weekday_cn = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"][current_datetime.weekday()]
        current_time = current_datetime.strftime("%H:%M:%S")
        current_time_info = f"{current_date_cn} ({current_date_en}) {current_weekday_cn} {current_time}"

        # 准备初始状态
        initial_data = {
            "query": user_query,
            "gender": gender or "未知",
            "weight": weight or "未知",
            "height": height or "未知",
            "goal": goal or "综合健身",
            "frequency": frequency or "未知",
            "equipment": equipment,
            "current_date": current_date_en,
            "current_date_cn": current_date_cn,
            "current_time": current_time,
            "current_weekday_cn": current_weekday_cn,
            "current_time_info": current_time_info,
            "analysis_timestamp": current_datetime.isoformat()
        }

        initial_state = AgentState(
            messages=[],
            data=initial_data,
            metadata={}
        )

        print(f"\n{WAIT_ICON} 开始为你生成个人健身方案...")
        print(f"{WAIT_ICON} 性别:{gender} 体重:{weight} 身高:{height} 目标:{goal} 频率:{frequency}")
        print(f"\n{WAIT_ICON} 正在制定训练计划...")
        print(f"{WAIT_ICON} 正在制定营养方案...")
        print(f"{WAIT_ICON} 正在分析进度规划...")
        print(f"{WAIT_ICON} 这可能需要几分钟，请耐心等待...\n")

        final_state = await app.ainvoke(initial_state)
        print(f"{SUCCESS_ICON} 健身方案生成完成！")

        if final_state and final_state.get("data") and "final_report" in final_state["data"]:
            print("\n--- 个人健身报告 ---\n")
            print(final_state["data"]["final_report"])
            if "report_path" in final_state["data"]:
                print(f"\n{SUCCESS_ICON} 报告已保存到: {final_state['data']['report_path']}")
                logger.info(f"Report saved to: {final_state['data']['report_path']}")
                execution_logger.log_final_report(
                    final_state["data"]["final_report"],
                    final_state["data"]["report_path"]
                )
        else:
            print(f"\n{ERROR_ICON} 错误: 无法生成报告")
            print("调试信息:", final_state)

        finalize_execution_logger(success=True)
        print(f"{SUCCESS_ICON} 执行日志已保存到: {execution_logger.execution_dir}")

    except Exception as e:
        print(f"\n{ERROR_ICON} 工作流执行出错: {e}")
        logger.error(f"Error during workflow execution: {e}", exc_info=True)
        finalize_execution_logger(success=False, error=str(e))
        print(f"{ERROR_ICON} 错误日志已保存到: {get_execution_logger().execution_dir}")


if __name__ == "__main__":
    asyncio.run(main())