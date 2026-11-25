"""Conservative checks for reports that add no new facts or source evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .evidence import original_source_identity, source_identity, source_level
from .normalization import ensure_aware

if TYPE_CHECKING:
    from ..models import Article


def same_news_text(left: str, right: str) -> bool:
    """Ignore formatting whitespace, preserving numbers, punctuation, and case."""
    return " ".join(left.split()) == " ".join(right.split())


def is_repeat_report(article: Article, previous: Article) -> bool:
    if not article.analysis_eligible or not previous.analysis_eligible:
        return False
    if not article.title.strip() or not article.summary.strip():
        return False
    if article.published_at is None or previous.published_at is None:
        return False
    if ensure_aware(article.published_at) != ensure_aware(previous.published_at):
        return False
    if not same_news_text(article.title, previous.title) or not same_news_text(
        article.summary, previous.summary,
    ):
        return False
    publisher = source_identity(article)
    return bool(
        publisher
        and publisher == source_identity(previous)
        and source_level(article) == source_level(previous)
        and original_source_identity(article) == original_source_identity(previous)
        and article.content_kind == previous.content_kind
        and article.evidence_role == previous.evidence_role
    )
