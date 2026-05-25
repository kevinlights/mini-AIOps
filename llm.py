# %%
# ============================================================================
# LLM Client - 通过 OpenAI 兼容接口连接本地 Ollama 服务
# LLM Client - Connect to local Ollama service via OpenAI-compatible API
# ============================================================================
#
# 【知识点】为什么用 OpenAI SDK 连接 Ollama？
# Ollama 提供了 OpenAI 兼容的 HTTP 接口（/v1/chat/completions），
# 这意味着任何使用 OpenAI SDK 的代码，只需修改 base_url 和 api_key，
# 就能无缝切换到本地 Ollama 模型，无需修改业务逻辑。
#
# 这种"接口兼容"的设计模式在企业中非常常见：
# - 开发/测试用本地模型（低成本、数据不出域）
# - 生产用云端模型（高可用、更强能力）
# - 切换只需改配置，代码零修改
# ============================================================================

from openai import OpenAI


# ============================================================================
# Ollama 服务配置
# ============================================================================
# 【知识点】Ollama 的 OpenAI 兼容端点
# Ollama 默认监听 http://localhost:11434
# 当启用 OLLAMA_HOST 或默认配置时，它会同时提供：
#   - 原生 API:  POST /api/chat, /api/generate
#   - 兼容 API:  POST /v1/chat/completions (OpenAI 格式)
#
# 使用兼容 API 的好处：
# 1. 生态复用: 直接使用 OpenAI 的 SDK、LangChain 等工具链
# 2. 代码可移植: 切换模型只需改 base_url
# 3. 标准化: 遵循行业事实标准，降低学习成本
#
# api_key="ollama": Ollama 不需要真实 API Key，但 OpenAI SDK 要求非空，
# 所以填任意字符串即可
# ============================================================================
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "ministral-3:8b"


class OllamaLLM:
    """Ollama LLM client using OpenAI-compatible API"""

    def __init__(self, base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL):
        """Initialize the Ollama LLM client

        【知识点】OpenAI SDK 的初始化
        OpenAI SDK 的核心参数：
        - base_url: API 端点地址，默认是 OpenAI 官方地址
          这里改为 Ollama 的兼容端点
        - api_key: 认证密钥，Ollama 不需要，但 SDK 要求非空

        这种"配置驱动"的设计让同一套代码可以连接不同的 LLM 后端。
        """
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="ollama")

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str | None:
        """Send a chat completion request and return the assistant's reply

        【知识点】Chat Completion API 的核心参数
        - messages: 对话历史列表，每条消息包含 role 和 content
          - system: 系统指令，定义 AI 的角色和行为规则（"你是一个运维专家"）
          - user: 用户输入，即本次需要 AI 处理的内容
          - assistant: AI 的历史回复（多轮对话时使用）
        - temperature: 控制输出的随机性
          - 0.0: 确定性输出（每次结果相同），适合事实性分析
          - 1.0: 高随机性（更有创意），适合头脑风暴
          - 0.3: 略有变化但基本稳定，适合运维分析场景
        - model: 使用的模型名称，对应 Ollama 中已下载的模型

        【知识点】为什么用 system + user 双 prompt？
        - system prompt: 设定角色和输出格式（"你是运维专家，请按以下格式输出..."）
          这确保 LLM 的输出风格一致、格式规范
        - user prompt: 传入具体的待分析数据
          这包含实际的监控指标、日志、异常信息
        两者分离让"分析框架"和"分析内容"解耦，便于复用
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content

    def check_connection(self) -> bool:
        """Check if Ollama service is reachable and model is available

        【知识点】服务健康检查
        在调用 LLM 之前先检查服务可用性，这是生产环境的基本实践：
        - 避免在服务不可用时执行长时间操作后才发现失败
        - 提供清晰的错误信息，而非让用户面对超时异常
        """
        try:
            self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
            return True
        except Exception as e:
            print(f" [LLM] Connection check failed: {e}")
            return False


# %%
# ============================================================================
# 独立测试：验证 LLM 客户端是否正常工作
# ============================================================================
if __name__ == "__main__":
    llm = OllamaLLM()

    print("Checking Ollama connection...")
    if llm.check_connection():
        print("Ollama connection OK!")
    else:
        print("Ollama connection FAILED! Please ensure Ollama is running.")
        exit(1)

    print("\nSending test prompt...")
    result = llm.chat(
        system_prompt="You are a Kubernetes operations expert. Reply in concise English.",
        user_prompt="What are the top 3 causes of CPU spikes in K8s pods?",
    )
    print(f"\nLLM Response:\n{result}")

# %%
