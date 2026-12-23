"""Build the executable Capstone Jupyter Notebook: docs/InsightForge_Source_Code.ipynb."""

from pathlib import Path
import nbformat as nbf


def build_notebook(output_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# InsightForge – AI-Powered Business Intelligence Assistant (Capstone)\n\n"
            "End-to-end walkthrough covering **Part 1** (Data Preparation, Knowledge Base, "
            "Custom Pandas + Vector Retriever, Chain Prompts, RAG, and Conversation Memory) "
            "and **Part 2** (LLMOps Evaluation with `QAEvalChain`, BI Visualizations, and Streamlit UI).\n\n"
            "> **Note**: The included `data/sales_data.csv` is a clearly-labeled **synthetic** dataset "
            "generated for demonstration and reproducibility."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'docs' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from insightforge.config import load_settings\n"
            "from insightforge.data_processor import load_sales_data, compute_business_summary\n"
            "from insightforge.knowledge_base import build_knowledge_base\n"
            "from insightforge.rag_chain import InsightForgeAssistant\n"
            "from insightforge.evaluator import evaluate_assistant\n\n"
            "settings = load_settings()\n"
            "settings.provider_status()"
        ),
        nbf.v4.new_markdown_cell("## Step 1 & 3a: Data Preparation & Advanced Statistical Summary"),
        nbf.v4.new_code_cell(
            "df = load_sales_data(settings.data_path)\n"
            "summary = compute_business_summary(df)\n"
            "print(summary.to_executive_text())\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell("## Step 2: Structured Knowledge Base & Vector Store (FAISS / TF-IDF Fallback)"),
        nbf.v4.new_code_cell(
            "kb = build_knowledge_base(summary, settings)\n"
            "print(f'Knowledge Base Backend: {kb.backend} | Indexed Documents: {len(kb.documents)}')\n"
            "for d in kb.documents[:3]:\n"
            "    print('---', d.metadata['dimension'], '---')\n"
            "    print(d.page_content[:260], '...\\n')"
        ),
        nbf.v4.new_markdown_cell(
            "## Step 3b, 4, 5 & 6: Custom Retriever, Chain Prompts, RAG System & Conversation Memory"
        ),
        nbf.v4.new_code_cell(
            "assistant = InsightForgeAssistant(summary=summary, settings=settings, knowledge_base=kb)\n\n"
            "turn1 = assistant.ask('Which product generates the highest revenue and what is its average satisfaction?', session_id='nb-demo')\n"
            "print('=== TURN 1 ===')\n"
            "print(turn1.answer)\n\n"
            "# Follow-up question relying on conversation memory\n"
            "turn2 = assistant.ask('How did that top product perform specifically in the North region in 2024?', session_id='nb-demo')\n"
            "print('\\n=== TURN 2 (Memory-Aware Follow-Up) ===')\n"
            "print('Standalone Query:', turn2.standalone_question)\n"
            "print(turn2.answer)"
        ),
        nbf.v4.new_markdown_cell("## Step 7a: LLMOps Model Evaluation Using LangChain QAEvalChain"),
        nbf.v4.new_code_cell(
            "report = evaluate_assistant(assistant)\n"
            "print(f'Evaluator: {report.evaluator_mode}')\n"
            "print(f'Accuracy: {report.accuracy_pct:.1f}% ({report.correct_count}/{report.total_questions})')\n"
            "for item in report.items:\n"
            "    status = 'PASS' if item.is_correct else 'FAIL'\n"
            "    print(f'[{status}] {item.question} -> {item.grade}')"
        ),
        nbf.v4.new_markdown_cell("## Step 7b: BI Visualizations & Launching Streamlit UI"),
        nbf.v4.new_code_cell(
            "from insightforge.visualizations import (\n"
            "    plot_sales_trends,\n"
            "    plot_product_performance,\n"
            "    plot_regional_analysis,\n"
            "    plot_customer_age_segmentation,\n"
            ")\n\n"
            "fig_trends = plot_sales_trends(summary)\n"
            "fig_products = plot_product_performance(summary)\n"
            "fig_regions = plot_regional_analysis(summary)\n"
            "fig_age = plot_customer_age_segmentation(summary)\n"
            "print('Generated 4 interactive Plotly BI figures. Run `streamlit run app.py` to launch the full web UI.')"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        nbf.write(nb, fp)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "docs" / "InsightForge_Source_Code.ipynb"
    build_notebook(out)
    print(f"Built notebook: {out}")
