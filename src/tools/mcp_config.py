"""
MCP服务器配置模块 - 包含连接健身MCP服务器的配置信息
"""

# 服务器配置，用于初始化MCP客户端
SERVER_CONFIGS = {
    "fitness_mcp": {
        "command": "python3",
        "args": [
            "/root/autodl-tmp/fitness-mcp-server/server.py"
        ],
        "transport": "stdio",
    }
}