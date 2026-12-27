"""Step 3b: Custom LangChain BaseRetriever combining pandas statistics + vector search."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from insightforge.data_processor import BusinessSummary
from insightforge.knowledge_base import KnowledgeBase


class BusinessIntelligenceRetriever(BaseRetriever):
    """Custom LangChain retriever that pairs dynamic pandas slices with vector search.

    When a user asks about specific products, regions, years, or demographics,
    this retriever computes exact pandas aggregations on the fly and prepends
    them to the top-k semantic documents from the KnowledgeBase.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    summary: BusinessSummary
    knowledge_base: KnowledgeBase
    k: int = 4

    @staticmethod
    def _match_longest_entities(query_lower: str, candidates: list[Any]) -> list[Any]:
        """Match entity names longest-first without overlapping shorter substrings."""
        grouped: dict[str, list[Any]] = {}
        for candidate in candidates:
            grouped.setdefault(str(candidate).lower(), []).append(candidate)

        remaining = query_lower
        matched: list[Any] = []
        for token in sorted(grouped.keys(), key=len, reverse=True):
            pattern = rf"(?<!\w){re.escape(token)}(?!\w)"
            if re.search(pattern, remaining):
                matched.extend(grouped[token])
                remaining = re.sub(pattern, " ", remaining)
        return matched

    def _extract_dynamic_slice_doc(self, query: str) -> Document | None:
        q_lower = query.lower()
        df = self.summary.raw_df

        products = self._match_longest_entities(q_lower, list(df["Product"].unique()))
        regions = self._match_longest_entities(q_lower, list(df["Region"].unique()))
        genders = self._match_longest_entities(q_lower, list(df["Customer_Gender"].unique()))

        residual = q_lower
        for entity in sorted(products + regions + genders, key=lambda c: len(str(c)), reverse=True):
            residual = re.sub(rf"(?<!\w){re.escape(str(entity).lower())}(?!\w)", " ", residual)
        years = sorted({int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", residual)})

        if not (products or regions or years or genders):
            return None

        filtered = df
        filters_desc: list[str] = []
        if products:
            filtered = filtered[filtered["Product"].isin(products)]
            filters_desc.append(f"Product={products}")
        if regions:
            filtered = filtered[filtered["Region"].isin(regions)]
            filters_desc.append(f"Region={regions}")
        if years:
            filtered = filtered[filtered["Year"].isin(years)]
            filters_desc.append(f"Year={years}")
        if genders:
            filtered = filtered[filtered["Customer_Gender"].isin(genders)]
            filters_desc.append(f"Gender={genders}")

        if filtered.empty:
            return Document(
                page_content=f"Dynamic Pandas Slice ({', '.join(filters_desc)}): 0 matching transactions.",
                metadata={"category": "dynamic_slice", "dimension": "filtered_query"},
            )

        total = float(filtered["Sales"].sum())
        overall_total = float(self.summary.overall_stats["total_sales"])
        share = (total / overall_total) * 100.0 if overall_total != 0.0 else 0.0
        mean_val = float(filtered["Sales"].mean())
        median_val = float(filtered["Sales"].median())
        std_val = float(filtered["Sales"].std(ddof=1)) if len(filtered) > 1 else 0.0
        min_val = float(filtered["Sales"].min())
        max_val = float(filtered["Sales"].max())
        avg_sat = float(filtered["Customer_Satisfaction"].mean())
        avg_age = float(filtered["Customer_Age"].mean())

        content = (
            f"Exact Dynamic Pandas Statistics for Filter ({', '.join(filters_desc)}):\n"
            f"- Matching Transactions: {len(filtered):,}\n"
            f"- Total Sales: ${total:,.2f} ({share:.2f}% of total dataset revenue across all products, regions, and years)\n"
            f"- Mean Sale: ${mean_val:,.2f} | Median Sale: ${median_val:,.2f} | Std Dev: ${std_val:,.2f}\n"
            f"- Min Sale: ${min_val:,.2f} | Max Sale: ${max_val:,.2f}\n"
            f"- Average Customer Satisfaction: {avg_sat:.2f}/5.00 | Average Customer Age: {avg_age:.1f}"
        )
        return Document(
            page_content=content,
            metadata={"category": "dynamic_slice", "dimension": "filtered_query", "filters": filters_desc},
        )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        results: list[Document] = []
        seen_dimensions: set[str] = set()

        dynamic_doc = self._extract_dynamic_slice_doc(query)
        if dynamic_doc is not None:
            results.append(dynamic_doc)
            seen_dimensions.add("filtered_query")

        semantic_docs = self.knowledge_base.similarity_search(query, k=self.k)
        for doc in semantic_docs:
            dim = str(doc.metadata.get("dimension", doc.page_content[:40]))
            if dim not in seen_dimensions:
                results.append(doc)
                seen_dimensions.add(dim)

        # Always include executive overview if not already retrieved and budget allows
        if "executive_summary" not in seen_dimensions:
            for doc in self.knowledge_base.documents:
                if doc.metadata.get("dimension") == "executive_summary":
                    results.append(doc)
                    break

        return results
