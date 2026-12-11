"""框架适配器。每个适配器只做一件事：把框架里的工具调用转换成 ToolCall，交给守卫判断。

- openai_tools ：任何 OpenAI 风格的 function calling 循环（只依赖 openai 的消息格式，不强制装 openai 包）
- agentdojo    ：AgentDojo 评测框架（需要 pip install ".[agentdojo]"），不在这里自动导入
"""
