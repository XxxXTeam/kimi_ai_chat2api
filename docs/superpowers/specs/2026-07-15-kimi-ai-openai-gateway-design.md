# kimi-ai.chat OpenAI 网关设计规格

- 日期：2026-07-15
- 状态：已获用户确认，待实现计划
- 范围：将 `https://kimi-ai.chat/chat/` 的公开聊天演示协议适配为 OpenAI-compatible HTTP API

## 1. 背景与边界

当前仓库是一个空的 Python 3.13 项目，没有现成服务框架或业务代码。目标是提供一个可本地或服务器运行的 FastAPI 网关，使支持 OpenAI Chat Completions 的客户端能够通过网关访问指定聊天页面的后端协议。

抓包确认的上游流程如下：

1. `GET https://kimi-ai.chat/chat/` 返回页面和 `KAC_CONFIG` JavaScript 配置。
2. 页面配置包含动态 `ajaxUrl`、nonce、流式开关和消息限制。
3. 流式请求发送到 `POST /wp-admin/admin-ajax.php?action=kac_chat_stream`。
4. 请求 JSON 形如 `{ "nonce": "...", "messages": [...], "image": "" }`。
5. 响应为 `text/event-stream`，增量事件形如 `data: {"content":"..."}`，最后是 `data: [DONE]`。

HAR 文件中还包含其他上游账号相关授权信息和个人资料响应。该信息不属于网关实现所需凭据，不得写入代码、测试、日志或提交；HAR 文件也不应提交到 Git 或公开分享。

### 安全与合规边界

- 只使用公开页面实际暴露的 HTTP 协议，不绕过验证码、反爬、访问控制或站点限流。
- 不使用 Playwright 或其他浏览器自动化来伪装客户端。
- 不创建会话池，不轮换 IP，不做批量目标访问。
- 单会话低并发访问，默认 `UPSTREAM_MAX_CONCURRENT=1`。
- 上游是独立的非官方演示站，不声称其等同于 Moonshot/Kimi 官方服务。README 中应明确提醒不要发送敏感数据。

## 2. 总体架构

### 2.1 FastAPI HTTP 层

提供以下端点：

- `GET /v1/models`
- `POST /v1/chat/completions`
- `GET /healthz`

支持两种网关认证头：

- `Authorization: Bearer <API key>`
- `X-API-Key: <API key>`

API key 由环境变量配置，使用常量时间比较，日志中不得输出原始 key。

### 2.2 上游会话管理器

使用持久化 `httpx.AsyncClient` 保存 Cookie jar，并维护：

- 当前 nonce；
- nonce 获取时间；
- 页面解析出的 ajax URL；
- 单会话并发 semaphore；
- 刷新锁。

虽然抓包未发现必须持久化的 Cookie，但仍保留 Cookie jar，以兼容服务端后续设置 Cookie。这里的“自动获取 CK”实现为自动维护 HTTP 会话并自动刷新页面 nonce，而不是提取或复用用户的第三方授权 Cookie。

刷新规则：

1. 首次请求、nonce 缺失或超过 `UPSTREAM_REFRESH_SECONDS` 时，先 GET 页面。
2. 从 `KAC_CONFIG` 中解析 `ajaxUrl` 和 nonce；可选 ajax URL 配置优先级高于页面值。
3. 上游返回 `401/403`、nonce 错误或明确的会话错误时清空 nonce，在刷新锁内重新 GET 页面。
4. 使用新 nonce 重试原请求最多一次，仍失败则返回网关错误，不无限重试。
5. 上游限额或阻断错误转换为 `429`，安全地读取 `Retry-After`。
6. 客户端断开流连接时取消上游请求，释放 semaphore。

### 2.3 转换器

转换器独立于 HTTP 层，负责：

- OpenAI 请求校验；
- OpenAI 消息转换为上游消息数组；
- 图片 data URL 提取；
- 上游 SSE 解析；
- OpenAI 非流式响应组装；
- OpenAI 流式 chunk 组装；
- 上游错误到 OpenAI 错误的映射。

## 3. OpenAI 接口契约

### 3.1 `POST /v1/chat/completions`

接受以下兼容字段：

- `model`
- `messages`
- `stream`
- `temperature`
- `top_p`
- `max_tokens`
- `stop`
- `user`
- 消息中的 `image_url`

`temperature`、`top_p`、`max_tokens` 和 `stop` 在上游没有对应字段时仍接受，但不伪造其效果；实现必须在文档中说明这些字段可能被忽略。

当前上游协议只真正支持文本消息和最多一个图片 data URL。`tools`、`tool_choice`、音频、视频、多文件输入和其他无法映射的字段返回 `400`，错误 code 为 `unsupported_parameter`；不通过提示词模拟工具调用。

上游不暴露可选择的模型标识。网关使用 `DEFAULT_MODEL` 作为默认模型别名，并可通过 `MODEL_ALIASES` 接受一组兼容别名；模型字段不会改变上游实际模型。

非流式响应结构：

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1760000000,
  "model": "kimi-ai-chat",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": null
}
```

上游不提供 token 统计，默认不伪造 `usage`。

流式响应发送 OpenAI SSE chunk，并以 `data: [DONE]` 结束。增量内容来自上游 `content` 字段，首个 chunk 设置 assistant role，结束 chunk 设置 `finish_reason=stop`。

### 3.2 `GET /v1/models`

返回配置的模型别名：

```json
{
  "object": "list",
  "data": [
    {
      "id": "kimi-ai-chat",
      "object": "model",
      "created": 1760000000,
      "owned_by": "kimi-ai.chat"
    }
  ]
}
```

### 3.3 `GET /healthz`

返回网关自身状态和上游会话状态摘要，但不得返回 nonce、Cookie 或 API key。该端点只做进程与配置存活检查，不主动请求上游；网关已正确加载配置时始终返回 `200`，响应中的 `upstream` 字段为 `uninitialized`、`ready` 或 `error`。上游错误不会让 liveness 检查失效，实际聊天请求仍会返回对应的 `502/503`。

## 4. 配置设计

通过 `pydantic-settings` 从 `.env`、环境变量和默认值加载：

```dotenv
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

API_KEYS=change-me
DEFAULT_MODEL=kimi-ai-chat
MODEL_ALIASES=kimi-ai-chat

UPSTREAM_PAGE_URL=https://kimi-ai.chat/chat/
UPSTREAM_AJAX_URL=
UPSTREAM_TIMEOUT_SECONDS=60
UPSTREAM_REFRESH_SECONDS=900
UPSTREAM_MAX_CONCURRENT=1
UPSTREAM_MAX_MESSAGE_LENGTH=4000
UPSTREAM_MAX_CONVERSATION=30

ENABLE_IMAGES=true
TRUST_PROXY_HEADERS=false
CORS_ORIGINS=
```

必须提交 `.env.example`，真实 `.env` 必须加入 `.gitignore`。配置行为：

- `API_KEYS` 为逗号分隔的多个网关 key；启动时必须至少配置一个非空、非占位 key，否则拒绝启动。
- `UPSTREAM_AJAX_URL` 为空时从页面动态解析。
- `UPSTREAM_REFRESH_SECONDS` 控制 nonce 主动刷新周期。
- `UPSTREAM_MAX_CONCURRENT=1` 限制匿名演示站并发。
- `CORS_ORIGINS` 为空时不放宽跨域。
- `TRUST_PROXY_HEADERS=false` 时不信任未经配置的代理转发头。

## 5. 数据转换

### 文本

保留 `system`、`user`、`assistant` 角色以及文本 content，转成上游页面已验证的消息数组。消息数量和总长度按上游页面配置限制，超过限制返回 `400`，不静默截断历史上下文。

### 图片

支持 OpenAI 多模态消息中的 `image_url` data URL。当前上游前端实际发送一个图片字段，因此：

- 默认只接受一张图片；
- 仅允许配置启用的图片类型；
- 非 data URL 或远程 URL 不直接由网关抓取；
- 超出限制返回 `400`；
- 不在日志中记录 data URL。

### SSE

解析上游事件时：

- 忽略注释行和空事件；
- 解析 `data:` JSON；
- 累积 `content` 字段；
- 识别 `[DONE]`；
- 解析 JSON 错误事件并中止；
- 处理 UTF-8 跨 chunk 边界；
- 上游异常断流时：如果尚未发送 HTTP 响应，返回对应网关错误；如果流已经开始，则发送一个 SSE JSON error 事件后关闭连接，不伪造正常的 `[DONE]`。

## 6. 错误处理

统一错误格式：

```json
{
  "error": {
    "message": "描述信息",
    "type": "invalid_request_error",
    "param": "messages",
    "code": "unsupported_parameter"
  }
}
```

状态码映射：

- 缺失或格式错误 API key：`401`
- 无效 API key：`401`
- 请求体或消息格式错误：`400`
- tools 等不支持字段：`400`
- 上游限额：`429`
- 上游暂不可用或 nonce 刷新失败：`502`
- 网关内部错误：`500`
- 上游连接超时：`504`

日志只记录请求 ID、状态、耗时、上游状态码和错误类型，不记录 API key、Cookie、nonce、Authorization、用户消息正文或图片内容。

## 7. 测试与验证

自动化测试使用 pytest、pytest-asyncio 和 FastAPI 测试客户端；默认通过 mock transport 模拟上游，不依赖实时网站。

测试覆盖：

1. 配置：多 key、默认值、非法值、模型别名。
2. 认证：Bearer、X-API-Key、缺失、错误、多 key、常量时间比较。
3. 页面解析：KAC_CONFIG、ajax URL、nonce、页面结构异常、刷新并发去重。
4. 请求转换：文本、system/user/assistant、图片、超长消息、tools 和不支持的输入。
5. SSE：多增量、Unicode、DONE、上游错误、断流、客户端取消。
6. API：非流式和流式 chat completions、models、healthz；healthz 在配置正确时返回 200，并报告不含凭据的上游状态。
7. 重试：nonce 失效后刷新并只重试一次；限额映射为 429。
8. 日志：敏感值不进入日志。

手工验证步骤：

1. 启动 Uvicorn。
2. 使用 curl 或 OpenAI SDK 调用 `/v1/models` 和 `/v1/chat/completions`。
3. 分别测试非流式和 `stream=true`。
4. 使用一个非敏感公开问题做一次真实上游烟测。
5. 不把 HAR 中的账号授权信息写入 `.env`、测试或提交。

## 8. 非目标

首版不实现：

- 数据库和后台 API key 管理；
- 会话池或多账号轮换；
- Playwright/浏览器自动化；
- 验证码处理、反爬绕过或限流规避；
- tools/function calling 的提示词模拟；
- 官方 Kimi/Moonshot API 适配；
- 计费、配额后台和完整 token 计量；
- Docker 编排，除非后续另行提出。

## 9. 交付物

- FastAPI 网关源代码；
- `.env.example`；
- 更新后的 `README.md`，包含启动、配置、调用示例和非官方上游免责声明；
- 单元/集成测试；
- 设计规格和实现计划文档。
