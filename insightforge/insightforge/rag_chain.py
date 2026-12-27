"""Step 5 & Step 6: RAG pipeline, prompt chaining, and multi-turn conversation memory."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
from typing import Any

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from insightforge.config import Settings
from insightforge.data_processor import BusinessSummary
from insightforge.knowledge_base import KnowledgeBase, build_knowledge_base
from insightforge.prompts import (
    BI_ANALYSIS_PROMPT,
    CONTEXTUALIZE_QUESTION_PROMPT,
    EXECUTIVE_BRIEF_PROMPT,
)
from insightforge.retriever import BusinessIntelligenceRetriever


@dataclass
class AssistantResponse:
    """Structured response returned by InsightForgeAssistant."""

    question: str
    standalone_question: str
    answer: str
    retrieved_docs: list[Document] = field(default_factory=list)
    mode: str = "openai_rag"
    session_id: str = "default"


class InsightForgeAssistant:
    """End-to-end RAG Business Intelligence Assistant with multi-turn memory."""

    def __init__(
        self,
        summary: BusinessSummary,
        settings: Settings,
        knowledge_base: KnowledgeBase | None = None,
        k: int = 4,
        force_local: bool = False,
        max_sessions: int = 128,
    ) -> None:
        self.summary = summary
        self.settings = settings
        self.force_local = force_local or (not settings.has_openai_key)
        self.max_sessions = max(1, max_sessions)
        self.knowledge_base = knowledge_base or build_knowledge_base(
            summary=summary,
            settings=settings,
            force_local=self.force_local,
        )
        self.retriever = BusinessIntelligenceRetriever(
            summary=summary,
            knowledge_base=self.knowledge_base,
            k=k,
        )
        self._sessions: OrderedDict[str, InMemoryChatMessageHistory] = OrderedDict()
        self._llm: Any = None

        if not self.force_local:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=settings.openai_model,
                temperature=settings.openai_temperature,
                api_key=settings.openai_api_key,
            )

    def get_session_history(self, session_id: str = "default") -> InMemoryChatMessageHistory:
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]
        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)
        self._sessions[session_id] = InMemoryChatMessageHistory()
        return self._sessions[session_id]

    def clear_memory(self, session_id: str = "default") -> None:
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    def _format_context(self, docs: list[Document]) -> str:
        sections = []
        for idx, doc in enumerate(docs, start=1):
            dim = doc.metadata.get("dimension", f"source_{idx}")
            sections.append(f"[Source {idx}: {dim}]\n{doc.page_content}")
        return "\n\n".join(sections)

    def _strip_overridden_filters(self, prior_text: str, new_question: str) -> str:
        """Remove filter tokens from prior context when overridden by the new follow-up."""
        df = self.summary.raw_df
        new_lower = new_question.lower()
        cleaned = prior_text

        if re.search(r"\b(?:19|20)\d{2}\b", new_lower):
            cleaned = re.sub(r"\b(?:19|20)\d{2}\b", "", cleaned)

        for col in ("Product", "Region", "Customer_Gender"):
            candidates = list(df[col].unique())
            if self.retriever._match_longest_entities(new_lower, candidates):
                for val in sorted(candidates, key=lambda c: len(str(c)), reverse=True):
                    cleaned = re.sub(
                        rf"(?<!\w){re.escape(str(val))}(?!\w)",
                        "",
                        cleaned,
                        flags=re.IGNORECASE,
                    )

        return re.sub(r"\s+", " ", cleaned).strip()

    def _contextualize_question(
        self,
        question: str,
        history: InMemoryChatMessageHistory,
    ) -> str:
        if not history.messages:
            return question
        if self._llm is None:
            prior_user_msgs = [m.content for m in history.messages if m.type == "human"]
            if prior_user_msgs and len(question.split()) <= 8:
                prior_ctx = self._strip_overridden_filters(str(prior_user_msgs[-1]), question)
                if prior_ctx:
                    return f"{question} (context: {prior_ctx})"
            return question

        chain = CONTEXTUALIZE_QUESTION_PROMPT | self._llm | StrOutputParser()
        rewritten = chain.invoke(
            {
                "chat_history": history.messages[-6:],
                "question": question,
            }
        )
        return rewritten.strip() or question

    def _synthesize_local_fallback(self, question: str, docs: list[Document]) -> str:
        primary = docs[0].page_content if docs else self.summary.to_executive_text()
        return (
            "**Local Statistical Fallback Mode** (set `OPENAI_API_KEY` for full LLM narrative synthesis)\n\n"
            f"**Query**: {question}\n\n"
            f"**Retrieved Business Data**:\n{primary}"
        )

    def ask(
        self,
        question: str,
        session_id: str = "default",
        use_memory: bool = True,
    ) -> AssistantResponse:
        """Answer a business intelligence question using chained prompts, RAG, and memory."""
        history = self.get_session_history(session_id) if use_memory else None
        standalone_q = (
            self._contextualize_question(question, history) if history is not None else question
        )
        docs = self.retriever.invoke(standalone_q)
        context_str = self._format_context(docs)

        if self._llm is not None:
            qa_chain = BI_ANALYSIS_PROMPT | self._llm | StrOutputParser()
            answer = qa_chain.invoke(
                {
                    "context": context_str,
                    "chat_history": history.messages[-8:] if history is not None else [],
                    "question": standalone_q,
                }
            )
            mode = f"openai_rag ({self.settings.openai_model})"
        else:
            answer = self._synthesize_local_fallback(standalone_q, docs)
            mode = "local_statistical_fallback"

        if history is not None:
            history.add_user_message(question)
            history.add_ai_message(answer)

        return AssistantResponse(
            question=question,
            standalone_question=standalone_q,
            answer=answer,
            retrieved_docs=docs,
            mode=mode,
            session_id=session_id,
        )

    def generate_executive_brief(self) -> str:
        """Run the executive brief prompt chain across the full knowledge base."""
        full_context = self._format_context(self.knowledge_base.documents)
        if self._llm is not None:
            chain = EXECUTIVE_BRIEF_PROMPT | self._llm | StrOutputParser()
            return chain.invoke({"context": full_context})
        return self.summary.to_executive_text()
