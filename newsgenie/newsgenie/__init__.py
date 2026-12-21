"""NewsGenie – An AI-Powered Information and News Assistant."""

from newsgenie.config import Settings, get_settings
from newsgenie.graph import NewsGenieWorkflow
from newsgenie.models import (
    Article,
    ClassificationResult,
    NewsCategory,
    ProviderTrace,
    QueryIntent,
    WebResult,
    WorkflowOutput,
)

__all__ = [
    "Article",
    "ClassificationResult",
    "NewsCategory",
    "ProviderTrace",
    "QueryIntent",
    "Settings",
    "WebResult",
    "WorkflowOutput",
    "get_settings",
]
