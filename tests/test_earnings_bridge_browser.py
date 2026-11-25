from typing import Any

from fastapi.testclient import TestClient

from . import test_proof_verification_api as proof_fixtures
from . import test_research_browser as browser_fixtures
from .test_earnings_bridge import save_payload, scenario_input

decisions_client = browser_fixtures.decisions_client
decision_security = browser_fixtures.decision_security
research_browser = browser_fixtures.research_browser
proof_event = proof_fixtures.proof_event


def fill_scenario(form: Any) -> None:
    for key, value in scenario_input().items():
        if isinstance(value, dict):
            for field, entry in value.items():
                control = form.locator(f'[name="{key}.{field}"]')
                if field == "basis":
                    control.select_option(entry)
                else:
                    control.fill(str(entry))
        else:
            form.locator(f'[name="{key}"]').fill(str(value))
    form.locator('[type="checkbox"]').check()


def test_earnings_browser_saves_ranges_then_preserves_draft_on_conflict(
    research_browser: tuple[Any, dict[str, Any]], proof_event: dict[str, int],
    decisions_client: TestClient,
) -> None:
    from playwright.sync_api import expect

    page, browser_state = research_browser
    event_id, security_id = proof_event["event_id"], proof_event["security_id"]
    endpoint = f"/api/v1/research/events/{event_id}/earnings/{security_id}"
    page.goto(f"http://research.test/events/{event_id}")
    card = page.locator(f"#event-earnings-{security_id}")
    card.locator("summary", has_text="填写或复核测算输入").click()
    form = card.locator("[data-earnings-form]")
    fill_scenario(form)
    browser_state["mode"] = "success"
    form.locator("button").click()
    expect(form.locator('[role="status"]')).to_contain_text("订单情景已保存")
    expect(card.locator("[data-earnings-result]")).to_contain_text("新增 EPS")
    expect(card.locator("[data-earnings-history]")).to_contain_text("订单总额")
    first = decisions_client.get(endpoint).json()
    expect(form.locator('[name="expected_revision"]')).to_have_value(str(first["revision"]))
    change = scenario_input()
    change["contract_amount"]["high"] = 4000
    assert decisions_client.put(endpoint, json=save_payload(first, change)).status_code == 200
    form.locator('[name="contract_amount.high"]').fill("3000")
    with page.expect_response(lambda response: response.request.method == "PUT") as response:
        form.locator("button").click()
    assert response.value.status == 409
    expect(form.locator('[role="status"]')).to_contain_text("当前草稿已保留")
    expect(form.locator('[name="contract_amount.high"]')).to_have_value("3000")
    expect(form.locator('[name="expected_revision"]')).to_have_value(str(first["revision"]))
    expect(form).not_to_have_attribute("inert", "")


def test_earnings_request_failure_unfreezes_form_without_clearing_values(
    research_browser: tuple[Any, dict[str, Any]], proof_event: dict[str, int],
) -> None:
    from playwright.sync_api import expect

    page, state = research_browser
    page.goto(f"http://research.test/events/{proof_event['event_id']}")
    card = page.locator(f"#event-earnings-{proof_event['security_id']}")
    card.locator("summary", has_text="填写或复核测算输入").click()
    form = card.locator("[data-earnings-form]")
    fill_scenario(form)
    form.locator("button").click()
    expect(form).to_have_attribute("inert", "")
    state["pending"].pop().fulfill(status=503, content_type="text/html", body="Unavailable")
    expect(form.locator('[role="status"]')).to_contain_text("HTTP 503")
    expect(form.locator('[name="contract_amount.high"]')).to_have_value("2000")
    expect(form.locator("button")).to_be_enabled()
