"""Step 2: Structured BI Knowledge Base and Vector Store (FAISS / local TF-IDF fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from insightforge.config import Settings
from insightforge.data_processor import BusinessSummary


def build_knowledge_documents(summary: BusinessSummary) -> list[Document]:
    """Transform a BusinessSummary into structured LangChain Documents for RAG."""
    docs: list[Document] = []

    # 1. Executive & Statistical Overview
    docs.append(
        Document(
            page_content=summary.to_executive_text(),
            metadata={"category": "overview", "dimension": "executive_summary"},
        )
    )

    s = summary.overall_stats
    docs.append(
        Document(
            page_content=(
                "Detailed Statistical Measures for Sales, Age, and Satisfaction:\n"
                f"- Sales: Total=${s['total_sales']:,.2f}, Mean=${s['mean_sales']:,.2f}, "
                f"Median=${s['median_sales']:,.2f}, Std Dev=${s['std_sales']:,.2f}, "
                f"Min=${s['min_sales']:,.2f}, Q1=${s['q1_sales']:,.2f}, Q3=${s['q3_sales']:,.2f}, "
                f"IQR=${s['iqr_sales']:,.2f}, Max=${s['max_sales']:,.2f}.\n"
                f"- Customer Age: Mean={s['mean_age']:.2f}, Median={s['median_age']:.2f}, Std Dev={s['std_age']:.2f}.\n"
                f"- Customer Satisfaction: Mean={s['mean_satisfaction']:.2f}/5.0, "
                f"Median={s['median_satisfaction']:.2f}/5.0, Std Dev={s['std_satisfaction']:.2f}."
            ),
            metadata={"category": "statistics", "dimension": "statistical_measures"},
        )
    )

    # 2. Yearly & Growth Trends
    yearly_lines = ["Annual Sales Performance and Year-over-Year Growth:"]
    for _, row in summary.yearly_sales.iterrows():
        yoy = f"{row['yoy_growth_pct']:+.1f}% YoY" if not np.isnan(row["yoy_growth_pct"]) else "baseline year"
        yearly_lines.append(
            f"- {int(row['Year'])}: Total Sales=${row['total_sales']:,.2f} ({yoy}), "
            f"Transactions={int(row['transactions']):,}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}, Std=${row['std_sales']:,.2f}, "
            f"Avg Satisfaction={row['avg_satisfaction']:.2f}/5."
        )
    docs.append(
        Document(
            page_content="\n".join(yearly_lines),
            metadata={"category": "time_series", "dimension": "yearly_sales"},
        )
    )

    # 3. Quarterly Sales Performance
    q_lines = ["Quarterly Sales Performance:"]
    for _, row in summary.quarterly_sales.iterrows():
        q_lines.append(
            f"- {row['Quarter']}: Total=${row['total_sales']:,.2f}, "
            f"Transactions={int(row['transactions'])}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}."
        )
    docs.append(
        Document(
            page_content="\n".join(q_lines),
            metadata={"category": "time_series", "dimension": "quarterly_sales"},
        )
    )

    # 4. Monthly Peaks, Troughs, and Seasonality
    best_m = summary.monthly_sales.sort_values("total_sales", ascending=False).head(3)
    worst_m = summary.monthly_sales.sort_values("total_sales", ascending=True).head(3)
    m_lines = ["Monthly Sales Trends, Peak Months, and Lowest Months:"]
    m_lines.append("Top 3 Peak Months:")
    for _, row in best_m.iterrows():
        m_lines.append(
            f"  * {row['YearMonth']}: Total=${row['total_sales']:,.2f} ({int(row['transactions'])} txns, mean=${row['mean_sales']:,.2f})"
        )
    m_lines.append("Bottom 3 Months:")
    for _, row in worst_m.iterrows():
        m_lines.append(
            f"  * {row['YearMonth']}: Total=${row['total_sales']:,.2f} ({int(row['transactions'])} txns, mean=${row['mean_sales']:,.2f})"
        )
    docs.append(
        Document(
            page_content="\n".join(m_lines),
            metadata={"category": "time_series", "dimension": "monthly_trends"},
        )
    )

    # 5. Product Performance Comparison (overall + per product)
    prod_lines = ["Product Performance Comparison (Ranked by Revenue):"]
    for _, row in summary.product_summary.iterrows():
        prod_lines.append(
            f"- {row['Product']}: Total Sales=${row['total_sales']:,.2f} ({row['revenue_share_pct']:.1f}% share), "
            f"Transactions={int(row['transactions']):,}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}, Std=${row['std_sales']:,.2f}, "
            f"Avg Satisfaction={row['avg_satisfaction']:.2f}/5, Avg Customer Age={row['avg_age']:.1f}."
        )
    docs.append(
        Document(
            page_content="\n".join(prod_lines),
            metadata={"category": "product", "dimension": "product_comparison"},
        )
    )

    # 6. Regional Performance Comparison
    reg_lines = ["Regional Sales Performance (Ranked by Revenue):"]
    for _, row in summary.region_summary.iterrows():
        reg_lines.append(
            f"- {row['Region']} Region: Total Sales=${row['total_sales']:,.2f} ({row['revenue_share_pct']:.1f}% share), "
            f"Transactions={int(row['transactions']):,}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}, Std=${row['std_sales']:,.2f}, "
            f"Avg Satisfaction={row['avg_satisfaction']:.2f}/5."
        )
    docs.append(
        Document(
            page_content="\n".join(reg_lines),
            metadata={"category": "region", "dimension": "regional_comparison"},
        )
    )

    # 7. Region x Product Matrix
    rp_lines = [f"Region by Product Sales Breakdown (All Years Combined, {summary.date_min} to {summary.date_max}):"]
    for region_name, grp in summary.region_product_summary.groupby("Region"):
        parts = [
            f"{r['Product']}: ${r['total_sales']:,.2f} (n={int(r['transactions'])}, sat={r['avg_satisfaction']:.2f})"
            for _, r in grp.iterrows()
        ]
        rp_lines.append(f"- {region_name}: " + "; ".join(parts))
    docs.append(
        Document(
            page_content="\n".join(rp_lines),
            metadata={"category": "region_product", "dimension": "region_product_matrix"},
        )
    )

    # 8. Customer Segmentation by Age
    age_lines = ["Customer Segmentation by Age Group:"]
    for _, row in summary.age_segment_summary.iterrows():
        age_lines.append(
            f"- Age {row['Age_Group']}: Total Sales=${row['total_sales']:,.2f} ({row['revenue_share_pct']:.1f}% share), "
            f"Transactions={int(row['transactions']):,}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}, Std=${row['std_sales']:,.2f}, "
            f"Avg Satisfaction={row['avg_satisfaction']:.2f}/5."
        )
    docs.append(
        Document(
            page_content="\n".join(age_lines),
            metadata={"category": "demographics", "dimension": "age_segmentation"},
        )
    )

    # 9. Customer Segmentation by Gender
    gen_lines = ["Customer Segmentation by Gender:"]
    for _, row in summary.gender_summary.iterrows():
        gen_lines.append(
            f"- {row['Customer_Gender']}: Total Sales=${row['total_sales']:,.2f} ({row['revenue_share_pct']:.1f}% share), "
            f"Transactions={int(row['transactions']):,}, Mean=${row['mean_sales']:,.2f}, "
            f"Median=${row['median_sales']:,.2f}, Avg Satisfaction={row['avg_satisfaction']:.2f}/5."
        )
    docs.append(
        Document(
            page_content="\n".join(gen_lines),
            metadata={"category": "demographics", "dimension": "gender_segmentation"},
        )
    )

    # 10. Customer Satisfaction Tiers
    sat_lines = ["Customer Satisfaction Tier Segmentation:"]
    for _, row in summary.satisfaction_summary.iterrows():
        sat_lines.append(
            f"- {row['Satisfaction_Tier']}: Total Sales=${row['total_sales']:,.2f} ({row['revenue_share_pct']:.1f}% share), "
            f"Transactions={int(row['transactions']):,}, Mean Sale=${row['mean_sales']:,.2f}, "
            f"Avg Age={row['avg_age']:.1f}."
        )
    docs.append(
        Document(
            page_content="\n".join(sat_lines),
            metadata={"category": "demographics", "dimension": "satisfaction_tiers"},
        )
    )

    return docs


@dataclass
class KnowledgeBase:
    """Wrapper around FAISS (OpenAI embeddings) or local TF-IDF semantic search."""

    documents: list[Document]
    backend: str
    faiss_store: FAISS | None = None
    tfidf_vectorizer: TfidfVectorizer | None = None
    tfidf_matrix: Any = None

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        k = max(1, min(k, len(self.documents)))
        if self.faiss_store is not None:
            return self.faiss_store.similarity_search(query, k=k)
        assert self.tfidf_vectorizer is not None and self.tfidf_matrix is not None
        q_vec = self.tfidf_vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        top_idx = np.argsort(scores)[::-1][:k]
        return [self.documents[int(i)] for i in top_idx]


def build_knowledge_base(
    summary: BusinessSummary,
    settings: Settings,
    force_local: bool = False,
) -> KnowledgeBase:
    """Create a KnowledgeBase backed by FAISS + OpenAIEmbeddings or TF-IDF fallback."""
    docs = build_knowledge_documents(summary)

    if settings.has_openai_key and not force_local:
        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )
        store = FAISS.from_documents(docs, embeddings)
        return KnowledgeBase(documents=docs, backend="faiss_openai", faiss_store=store)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([d.page_content for d in docs])
    return KnowledgeBase(
        documents=docs,
        backend="tfidf_local",
        tfidf_vectorizer=vectorizer,
        tfidf_matrix=matrix,
    )
