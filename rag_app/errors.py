def explain_openai_error(error: Exception) -> str:
    """Return a beginner-friendly explanation for common OpenAI SDK errors."""
    error_name = error.__class__.__name__
    detail = str(error)

    if "unsupported_country_region_territory" in detail:
        return (
            "当前网络出口所在国家或地区不支持 OpenAI API。\n"
            "请换到 OpenAI API 支持的网络环境后重试，或改用兼容 OpenAI SDK 的其他模型服务商。\n"
            f"底层错误：{detail}"
        )

    if error_name == "APIConnectionError":
        return (
            "无法连接到模型服务 API。\n"
            "请检查网络、代理或 VPN 设置，然后重试。\n"
            f"底层错误：{detail}"
        )

    if error_name in {"AuthenticationError", "PermissionDeniedError"}:
        return (
            "模型服务 API key 无效或没有权限。\n"
            "请检查 `.env` 里的 DEEPSEEK_API_KEY，必要时重新生成 key。\n"
            f"底层错误：{detail}"
        )

    if error_name == "NotFoundError":
        return (
            "模型不可用或模型名写错。\n"
            "请检查 `.env` 里的 OPENAI_ANSWER_MODEL。初学阶段建议使用 `gpt-5-mini`。\n"
            f"底层错误：{detail}"
        )

    if error_name == "RateLimitError":
        return (
            "OpenAI API 额度或速率限制触发了。\n"
            "请稍后重试，或检查账户额度。\n"
            f"底层错误：{detail}"
        )

    return f"模型服务 API 调用失败：{detail}"
