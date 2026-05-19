"""
Phase 2–4 多模态工具占位。

后续可封装为 LangChain Tool，在 rag_chat 中注入语音/脑电摘要。
"""

async def analyze_voice_tone(audio_url: str | None) -> str:
    """Phase 2：从录音 URL 提取韵律相关自然语言摘要。"""
    raise NotImplementedError("analyze_voice_tone: Phase 2")


async def analyze_eeg_signal(eeg_payload: dict | None) -> str:
    """Phase 3：从 EEG 特征字典生成自然语言摘要。"""
    raise NotImplementedError("analyze_eeg_signal: Phase 3")