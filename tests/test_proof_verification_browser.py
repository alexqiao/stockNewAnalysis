from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from . import test_proof_verification_api as proof_fixtures
from . import test_research_browser as browser_fixtures
from .test_fact_verification import QUOTE, URL
from .test_proof_verification_api import proof_url, review_payload

decisions_client = browser_fixtures.decisions_client
decision_security = browser_fixtures.decision_security
research_browser = browser_fixtures.research_browser
proof_event = proof_fixtures.proof_event


def fill_review(form: Any, note: str) -> None:
    form.locator('[name="status"]').select_option("supported")
    form.locator('[name="source_url"]').fill(URL)
    form.locator('[name="source_quote"]').fill(QUOTE)
    form.locator('[name="note"]').fill(note)
    form.locator('[type="checkbox"]').check()


def test_proof_cas_conflict_preserves_all_draft_inputs(
    research_browser: tuple[Any, dict[str, Any]], proof_event: dict[str, int],
    decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    event_id = proof_event["event_id"]
    endpoint = proof_url(event_id)
    page.goto(f"http://research.test/events/{event_id}")
    panel = page.locator(f"#event-proof-{event_id}")
    panel.locator("article details summary").first.click()
    form = panel.locator("[data-proof-review]").first
    fill_review(form, "本页面尚未提交的证据核验草稿")
    previous = decisions_client.get(endpoint).json()
    external = decisions_client.put(
        endpoint + "/" + previous["conditions"][0]["condition_id"],
        json=review_payload(previous, note="另一页面已保存的核验理由"),
    )
    assert external.status_code == 200
    state["mode"] = "success"
    with page.expect_response(lambda response: response.request.method == "PUT") as response:
        form.locator("button").click()
    assert response.value.status == 409
    expect(form.locator('[role="status"]')).to_contain_text("当前草稿已保留")
    expect(form).not_to_have_attribute("inert", "")
    expect(form.locator('[name="note"]')).to_have_value("本页面尚未提交的证据核验草稿")
    expect(form.locator('[name="source_quote"]')).to_have_value(QUOTE)
    expect(form.locator('[name="source_url"]')).to_have_value(URL)
    expect(form.locator('[name="status"]')).to_have_value("supported")
    expect(form.locator('[name="expected_revision"]')).to_have_value(str(previous["revision"]))
    latest = decisions_client.get(endpoint).json()
    assert latest["conditions"][0]["note"] == "另一页面已保存的核验理由"


def test_saving_first_condition_updates_sibling_revision_without_erasing_its_draft(
    research_browser: tuple[Any, dict[str, Any]], proof_event: dict[str, int],
    decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    event_id = proof_event["event_id"]
    page.goto(f"http://research.test/events/{event_id}")
    panel = page.locator(f"#event-proof-{event_id}")
    panel.locator("article details summary").nth(0).click()
    panel.locator("article details summary").nth(1).click()
    first, second = panel.locator("[data-proof-review]").nth(0), \
        panel.locator("[data-proof-review]").nth(1)
    fill_review(first, "第一项条件依据已核对")
    fill_review(second, "第二项条件尚未提交的草稿")
    state["mode"] = "success"
    first.locator("button").click()
    expect(first.locator('[role="status"]')).to_contain_text("证据核验已保存")
    current = decisions_client.get(proof_url(event_id)).json()
    expect(second.locator('[name="expected_revision"]')).to_have_value(str(current["revision"]))
    expect(second.locator('[name="note"]')).to_have_value("第二项条件尚未提交的草稿")
    expect(second.locator('[name="source_quote"]')).to_have_value(QUOTE)
    expect(second.locator("button")).to_be_visible()
    with page.expect_response(lambda response: response.request.method == "PUT") as response:
        second.locator("button").click()
    assert response.value.status == 200
    expect(second.locator('[role="status"]')).to_contain_text("证据核验已保存")
    latest = decisions_client.get(proof_url(event_id)).json()
    assert latest["critical_pending_count"] == 0
    assert [item["note"] for item in latest["conditions"]] == [
        "第一项条件依据已核对", "第二项条件尚未提交的草稿",
    ]
    assert len(latest["history"]) == 2
