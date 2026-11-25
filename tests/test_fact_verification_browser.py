from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from trade_news_analysis.db import SessionFactory
from trade_news_analysis.models import Article, EventArticle, EventSecurityImpact

from . import test_research_browser as fixtures
from .test_fact_verification import QUOTE, URL

decision_security = fixtures.decision_security
decisions_client = fixtures.decisions_client
research_browser = fixtures.research_browser


def test_fact_review_preserves_draft_and_explains_saved_reanalysis(
    research_browser: tuple[Any, dict[str, Any]], session_factory: SessionFactory,
    decision_security: tuple[int, int],
) -> None:
    page, state = research_browser
    published_at = datetime.now(UTC) - timedelta(days=1)
    with session_factory() as session:
        impact = session.get(EventSecurityImpact, decision_security[1])
        assert impact is not None
        article = Article(
            fingerprint="browser-fact-review-source", canonical_url=URL, source="SEC EDGAR",
            title="公司公告新增订单", summary=QUOTE, published_at=published_at,
            analysis_eligible=True, story_cluster_id="browser-fact-review-source",
        )
        session.add(article)
        session.flush()
        session.add(EventArticle(event_id=impact.event_id, article_id=article.id))
        session.commit()
    page.goto(f"http://research.test/research?security_id={state['security_id']}")
    form = page.locator('[data-fact-timing]').first
    form.locator('[name="first_disclosed_at"]').fill(published_at.isoformat())
    form.locator('[name="source_url"]').fill(URL)
    form.locator('[name="source_quote"]').fill(QUOTE)
    form.locator('[name="note"]').fill("已核对原文首次披露")
    form.locator('[data-original-fact-confirmed]').check()
    form.locator('button').click()
    page.wait_for_function("document.querySelector('[data-fact-timing]').dataset.saving === 'true'")
    route = state["pending"].pop()
    payload = json.loads(route.request.post_data)
    assert isinstance(payload["expected_evidence_version"], int)
    assert payload["source_quote"] == QUOTE
    route.abort()
    page.wait_for_function("!document.querySelector('[data-fact-timing]').dataset.saving")
    assert form.locator('[name="note"]').input_value() == "已核对原文首次披露"
    assert form.locator('button').is_enabled()
    state["mode"] = "success"
    form.locator('button').click()
    page.wait_for_function("!document.querySelector('[data-fact-timing]').dataset.saving")
    page.wait_for_function(
        "document.querySelector('[data-fact-timing] [role=status]')"
        ".textContent.includes('模型未配置')"
    )
    assert "尚未排队" in form.locator('[role=status]').inner_text()
    assert not state["errors"]
