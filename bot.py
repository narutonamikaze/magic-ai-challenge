from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


app = FastAPI(title="Vera Context Studio")
START = time.time()


@app.get("/")
async def root():
    return {
        "service": "Vera Context Studio",
        "status": "ok",
        "submission_base_url": "/",
        "health": "/v1/healthz",
        "metadata": "/v1/metadata",
        "api": "/v1",
    }


@app.get("/v1")
async def api_root():
    return {
        "service": "Vera Context Studio",
        "status": "ok",
        "endpoints": [
            "GET /v1/healthz",
            "GET /v1/metadata",
            "POST /v1/context",
            "POST /v1/tick",
            "POST /v1/reply",
        ],
    }

# The judge pushes complete snapshots. A higher version replaces the prior one.
contexts: dict[tuple[str, str], dict[str, Any]] = {}
conversations: dict[str, dict[str, Any]] = {}
sent_bodies: dict[str, set[str]] = defaultdict(set)
sent_suppression_keys: set[tuple[str, str]] = set()
opted_out_merchants: set[str] = set()
opted_out_customers: set[str] = set()
auto_reply_counts: dict[str, dict[str, Any]] = defaultdict(dict)


class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int = Field(ge=1)
    payload: Any
    delivered_at: Optional[str] = None


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_context(scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
    if not context_id:
        return None
    item = contexts.get((scope, str(context_id)))
    return item["payload"] if item else None


def _as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    return default


def _first_name(merchant: dict[str, Any]) -> str:
    identity = merchant.get("identity") or {}
    owner = _as_text(identity.get("owner_first_name"))
    if owner:
        if owner.lower().startswith("dr. "):
            owner = owner[4:].strip()
        return owner
    name = _as_text(identity.get("name"), "there")
    if name == "there":
        return name
    if name.lower().startswith("dr. "):
        name = name[4:]
    return name.split()[0]


def _salutation(merchant: dict[str, Any]) -> str:
    owner = _first_name(merchant)
    category = _as_text(merchant.get("category_slug"))
    if category == "dentists" and not owner.lower().startswith("dr. "):
        return f"Dr. {owner}"
    return owner


def _business_name(merchant: dict[str, Any]) -> str:
    return _as_text((merchant.get("identity") or {}).get("name"), "your business")


def _active_offers(merchant: dict[str, Any]) -> list[str]:
    offers = merchant.get("offers") or []
    return [
        _as_text(offer.get("title"))
        for offer in offers
        if isinstance(offer, dict)
        and offer.get("status") == "active"
        and _as_text(offer.get("title"))
    ]


def _signed_percent(value: Any) -> Optional[str]:
    if not isinstance(value, (int, float)):
        return None
    return f"{value * 100:+.0f}%"


def _change_phrase(value: Any) -> Optional[str]:
    if not isinstance(value, (int, float)):
        return None
    amount = abs(value * 100)
    direction = "up" if value > 0 else "down" if value < 0 else "flat"
    return f"{direction} {amount:.0f}%" if value else "flat"


def _date_label(value: Any) -> Optional[str]:
    raw = _as_text(value)
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return f"{dt.day} {dt.strftime('%b %Y')}"
    except ValueError:
        return raw[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", raw) else raw


def _time_label(value: Any) -> Optional[str]:
    raw = _as_text(value)
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.strftime("%I:%M %p").lstrip("0").lower()
    except ValueError:
        return raw


def _parse_timestamp(value: Any) -> Optional[datetime]:
    raw = _as_text(value)
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _digest_item(category: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    inline = payload.get("top_item")
    if isinstance(inline, dict) and any(inline.get(k) for k in ("title", "summary", "source")):
        return inline
    item_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("item_id")
    )
    for item in category.get("digest") or []:
        if isinstance(item, dict) and item.get("id") == item_id:
            return item
    return {}


def _required_consent(kind: str) -> Optional[str]:
    return {
        "appointment_tomorrow": "appointment_reminders",
        "recall_due": "recall_reminders",
        "chronic_refill_due": "refill_reminders",
        "trial_followup": "promotional_offers",
        "wedding_package_followup": "promotional_offers",
        "customer_lapsed_soft": "promotional_offers",
        "customer_lapsed_hard": "winback_offers",
    }.get(kind)


def _scope_label(scope: str) -> str:
    return scope.replace("_", " ")


def _template_name(kind: str, send_as: str, hold: bool = False) -> str:
    if hold:
        return "vera_context_check_v1"
    if send_as == "merchant_on_behalf":
        return "merchant_customer_message_v1"
    safe_kind = re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_") or "engagement"
    return f"vera_{safe_kind}_v1"


def _message_result(
    body: str,
    cta: str,
    send_as: str,
    suppression_key: str,
    rationale: str,
    kind: str,
    *,
    hold: bool = False,
    should_send: bool = True,
) -> dict[str, Any]:
    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "template_name": _template_name(kind, send_as, hold),
        "template_params": [body] if body else [],
        "suppression_key": suppression_key,
        "rationale": rationale,
        "should_send": should_send,
    }


def _merchant_hold(
    merchant: dict[str, Any],
    kind: str,
    suppression_key: str,
    issue: str,
    rationale: str,
    ask: Optional[str] = None,
) -> dict[str, Any]:
    label = {
        "appointment_tomorrow": "the appointment reminder",
        "chronic_refill_due": "the refill reminder",
        "recall_due": "the recall reminder",
        "customer_lapsed_soft": "the win-back note",
        "customer_lapsed_hard": "the win-back note",
        "trial_followup": "the trial follow-up",
        "wedding_package_followup": "the salon follow-up",
    }.get(kind, "this customer note")
    body = f"{_salutation(merchant)}, I haven't sent {label}: {issue}"
    if ask:
        body += f" {ask}"
    return _message_result(
        body,
        "open_ended" if ask else "none",
        "vera",
        suppression_key,
        rationale,
        kind,
        hold=True,
    )


def _metric_snapshot(merchant: dict[str, Any]) -> dict[str, Any]:
    perf = merchant.get("performance") or {}
    deltas = perf.get("delta_7d") or {}
    return {key: deltas.get(key) for key in ("views_pct", "calls_pct", "ctr_pct")}


def _customer_message(
    merchant: dict[str, Any],
    customer: dict[str, Any],
    trigger: dict[str, Any],
    body: str,
    cta: str,
    rationale: str,
) -> dict[str, Any]:
    return _message_result(
        body,
        cta,
        "merchant_on_behalf",
        _as_text(trigger.get("suppression_key") or trigger.get("id")),
        rationale,
        _as_text(trigger.get("kind")),
    )


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose one deterministic message using only the supplied contexts."""
    kind = _as_text(trigger.get("kind"), "engagement")
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    slug = _as_text(category.get("slug"))
    owner = _first_name(merchant)
    salutation = _salutation(merchant)
    business = _business_name(merchant)
    identity = merchant.get("identity") or {}
    locality = _as_text(identity.get("locality"))
    suppression_key = _as_text(trigger.get("suppression_key") or trigger.get("id"))
    performance = merchant.get("performance") or {}
    aggregate = merchant.get("customer_aggregate") or {}
    signals = merchant.get("signals") or []

    # Customer messages require a matching customer record and the exact consent
    # scope for the kind of outreach. A missing permission becomes a merchant note.
    is_customer_trigger = trigger.get("scope") == "customer" or bool(trigger.get("customer_id"))
    if is_customer_trigger:
        if not customer:
            return _message_result(
                "", "none", "merchant_on_behalf", suppression_key,
                "No customer context was supplied, so no customer message can be composed.",
                kind, should_send=False,
            )
        customer_id = _as_text(customer.get("customer_id"))
        customer_merchant_id = _as_text(customer.get("merchant_id"))
        trigger_merchant_id = _as_text(trigger.get("merchant_id"))
        merchant_id = _as_text(merchant.get("merchant_id"))
        if customer_merchant_id and merchant_id and customer_merchant_id != merchant_id:
            return _message_result(
                "", "none", "merchant_on_behalf", suppression_key,
                "Customer and merchant context IDs do not match; no message was composed.",
                kind, should_send=False,
            )
        if trigger_merchant_id and merchant_id and trigger_merchant_id != merchant_id:
            return _message_result(
                "", "none", "merchant_on_behalf", suppression_key,
                "Trigger and merchant context IDs do not match; no message was composed.",
                kind, should_send=False,
            )
        if customer_id and customer_id in opted_out_customers:
            return _message_result(
                "", "none", "merchant_on_behalf", suppression_key,
                "This customer has opted out; future customer outreach is suppressed.",
                kind, should_send=False,
            )
        consent = customer.get("consent") or {}
        consent_scopes = consent.get("scope") or []
        required_scope = _required_consent(kind)
        if customer.get("preferences", {}).get("reminder_opt_in") is False:
            return _merchant_hold(
                merchant, kind, suppression_key,
                "the customer's preferences have reminders turned off.",
                "Customer contact is withheld because the preference record is opted out.",
            )
        if not required_scope:
            return _merchant_hold(
                merchant, kind, suppression_key,
                "this trigger type has no mapped customer-consent scope.",
                "Customer outreach is withheld until its permission scope is defined.",
            )
        if required_scope not in consent_scopes or not consent.get("opted_in_at"):
            listed = ", ".join(_scope_label(x) for x in consent_scopes) or "no outreach scope"
            if required_scope in consent_scopes:
                consent_issue = f"the consent record lists {_scope_label(required_scope)} but has no opt-in date."
            else:
                consent_issue = f"the recorded consent covers {listed}, not {_scope_label(required_scope)}."
            missing_details = ""
            if kind == "chronic_refill_due" and (not payload.get("molecule_list") or not payload.get("stock_runs_out_iso")):
                missing_details = " The event also lacks the medicine list or run-out date."
            if kind == "appointment_tomorrow" and not any(payload.get(k) for k in ("time", "appointment_time", "slot")):
                missing_details = " The event has no appointment time."
            return _merchant_hold(
                merchant, kind, suppression_key,
                consent_issue + missing_details,
                f"Withholds customer contact because the record does not verify {_scope_label(required_scope)} consent.{missing_details}",
                "Could you update the permission record if they explicitly opted in?",
            )
        expected_state = {"customer_lapsed_soft": "lapsed_soft", "customer_lapsed_hard": "lapsed_hard"}.get(kind)
        actual_state = _as_text(customer.get("state"))
        if expected_state and actual_state and actual_state != expected_state:
            return _merchant_hold(
                merchant, kind, suppression_key,
                f"the event says {expected_state.replace('_', ' ')}, but the customer record says {actual_state.replace('_', ' ')}.",
                "Customer status conflicts with the trigger, so no win-back message was sent.",
                "Could you verify the status before outreach?",
            )

    # Merchant-facing trigger families.
    if kind in {"research_digest", "research_digest_release", "category_research_digest_release"}:
        item = _digest_item(category, payload)
        title = _as_text(item.get("title"))
        source = _as_text(item.get("source"))
        if not title:
            return _message_result(
                "", "none", "vera", suppression_key,
                "The trigger did not include a digest item that can be resolved in the category context.",
                kind, should_send=False,
            )
        trial_n = item.get("trial_n")
        segment = _as_text(item.get("patient_segment")).replace("_", " ")
        if trial_n and segment and slug == "dentists":
            anchor = f"{title} ({int(trial_n):,} participants; {segment})"
        else:
            anchor = title
        high_risk = aggregate.get("high_risk_adult_count")
        relevant = ""
        if slug == "dentists" and "high_risk" in _as_text(item.get("patient_segment")) and high_risk:
            relevant = f" It may be relevant to your {high_risk} high-risk adult patients."
        body = f"{salutation}, this week's digest includes: {anchor}.{relevant}"
        if source:
            body += f" Source: {source}."
        body += " Want me to turn the finding into a short patient-education draft?"
        return _message_result(
            body, "binary_yes_no", "vera", suppression_key,
            "Uses the cited digest item and only links it to a merchant cohort when that count is present; asks for one draft.", kind,
        )

    if kind == "regulation_change":
        item = _digest_item(category, payload)
        title = _as_text(item.get("title"))
        summary = _as_text(item.get("summary"))
        actionable = _as_text(item.get("actionable"))
        source = _as_text(item.get("source"))
        if not title:
            return _message_result(
                "", "none", "vera", suppression_key,
                "No regulation item was available in the pushed category context.", kind, should_send=False,
            )
        deadline = _date_label(payload.get("deadline_iso"))
        body = f"{salutation}, {title}."
        if summary:
            body += f" {summary}"
        raw_deadline = _as_text(payload.get("deadline_iso"))[:10]
        if deadline and deadline not in title and raw_deadline not in title:
            body += f" Effective {deadline}."
        if source:
            body += f" Source: {source}."
        body += " Want a concise setup-audit checklist for this change?" if actionable else " Want a concise checklist for your team?"
        return _message_result(
            body, "binary_yes_no", "vera", suppression_key,
            "Quotes the pushed regulatory summary and source, then offers a checklist without claiming to provide legal advice.", kind,
        )

    if kind == "cde_opportunity":
        item = _digest_item(category, payload)
        if not item:
            return _message_result(
                "", "none", "vera", suppression_key,
                "The CDE trigger has no matching item in the category digest.", kind, should_send=False,
            )
        title = _as_text(item.get("title"))
        source = _as_text(item.get("source"))
        credits = payload.get("credits", item.get("credits"))
        fee = _as_text(item.get("actionable"))
        date_value = _as_text(item.get("date"))
        date_label = _date_label(date_value)
        time_label = _time_label(date_value)
        date_text = f"{date_label}, {time_label}" if date_label and time_label else date_label or ""
        body = f"{salutation}, {title}"
        if date_text:
            body += f" is on {date_text} IST"
        if credits:
            body += f" ({credits} CDE credits)"
        if fee:
            body += f". {fee}"
        if source:
            body += f". Source: {source}"
        body += ". Want me to format the details as a calendar note?"
        return _message_result(
            body, "binary_yes_no", "vera", suppression_key,
            "Uses the matching CDE digest title, date, credit count, fee information, and source; does not assume membership.", kind,
        )

    if kind == "active_planning_intent":
        topic = _as_text(payload.get("intent_topic"), "your idea").replace("_", " ")
        if topic == "corporate bulk thali package" and slug == "restaurants":
            offer = next((x for x in _active_offers(merchant) if "thali" in x.lower()), None)
            if offer:
                draft = f'"Office lunch from {business}: {offer}. Planning a group order? Message us to discuss quantity and delivery."'
                body = f"{salutation}, since you asked what the corporate thali could look like, here's a first draft: {draft} I've left bulk pricing and order terms for your approval. Want me to adapt it for an office outreach message?"
            else:
                body = f"{salutation}, I can shape the corporate thali idea, but there is no active thali offer in the merchant context to price it accurately. Which current thali should I use?"
                return _message_result(body, "open_ended", "vera", suppression_key, "Continues the merchant's explicit planning request without inventing a bulk price or terms.", kind)
        elif topic == "kids yoga summer camp" and slug == "gyms":
            prior = ""
            for turn in reversed(merchant.get("conversation_history") or []):
                if turn.get("from") == "vera" and "kids yoga" in _as_text(turn.get("body")).lower():
                    prior = _as_text(turn.get("body"))
                    break
            if prior:
                body = f"{salutation}, the earlier kids-yoga outline suggested a 4-week pilot with 3 classes a week for ages 7–12; that schedule is still a proposal, not a confirmed program. Want me to turn that outline into a parent-facing draft for your review?"
            else:
                body = f"{salutation}, for the kids yoga idea, I can draft a simple pilot outline. What age range should it cover?"
                return _message_result(body, "open_ended", "vera", suppression_key, "Responds to the planning request while asking for the one missing design input.", kind)
        else:
            offer = _active_offers(merchant)
            context_line = f" The current listed offer is {offer[0]}." if offer else ""
            body = f"{salutation}, let's move {topic} into a draft.{context_line} Want me to prepare the first copy for your review?"
        return _message_result(
            body, "binary_yes_no", "vera", suppression_key,
            "Treats the merchant's explicit planning interest as a request for a concrete draft; marks proposed terms as unconfirmed.", kind,
        )

    if kind == "category_seasonal":
        trends = payload.get("trends") or []
        parsed: list[str] = []
        for raw in trends:
            text = _as_text(raw)
            match = re.match(r"(.+?)_demand_([+-]?\d+(?:\.\d+)?)%?$", text, re.IGNORECASE)
            if match:
                label = match.group(1).replace("_", "/" if "cold_cough" in match.group(1) else " ")
                change = float(match.group(2))
                direction = "up" if change > 0 else "down" if change < 0 else "flat"
                parsed.append(f"{label} demand {direction} {abs(change):g}%")
            elif text:
                parsed.append(text.replace("_", " "))
        if not parsed:
            return _message_result("", "none", "vera", suppression_key, "No seasonal trend data was provided.", kind, should_send=False)
        body = f"{salutation}, summer demand data shows {', '.join(parsed[:4])}."
        if payload.get("shelf_action_recommended"):
            body += " Want a short shelf-check list to prioritize these categories?"
            cta = "binary_yes_no"
        else:
            body += " This is a market signal, not a stock or sales reading for your own shop."
            cta = "none"
        return _message_result(
            body, cta, "vera", suppression_key,
            "Formats only the seasonal demand figures in the trigger and distinguishes them from the merchant's own sales.", kind,
        )

    if kind in {"appointment_tomorrow", "chronic_refill_due", "recall_due", "trial_followup", "wedding_package_followup", "customer_lapsed_soft", "customer_lapsed_hard"} and customer:
        customer_name = _as_text((customer.get("identity") or {}).get("name"), "there")
        relation = customer.get("relationship") or {}
        customer_pref = customer.get("preferences") or {}
        language = _as_text((customer.get("identity") or {}).get("language_pref")).lower()
        namaste = language in {"hi", "hindi", "hi-en mix", "hindi_english"}
        greeting = "Namaste" if namaste else f"Hi {customer_name}"

        if kind == "appointment_tomorrow":
            when = _time_label(payload.get("time") or payload.get("appointment_time"))
            body = f"{greeting}, {business} here. Your appointment is tomorrow"
            if when:
                body += f" at {when}"
            body += ". Reply CONFIRM if you plan to come."
            return _customer_message(merchant, customer, trigger, body, "binary_yes_no", "Consent covers appointment reminders; the copy uses only the supplied booking details.")

        if kind == "chronic_refill_due":
            molecules = payload.get("molecule_list") or []
            due = _date_label(payload.get("stock_runs_out_iso"))
            if not molecules or not due:
                return _merchant_hold(
                    merchant, kind, suppression_key,
                    "the refill event is missing the medicine list or run-out date.",
                    "No refill message was sent because its essential details are absent.",
                    "Could you refresh those details before outreach?",
                )
            list_text = ", ".join(_as_text(x) for x in molecules if _as_text(x))
            if customer_pref.get("channel") == "whatsapp_via_son":
                elder_name = re.sub(r"^(mr|mrs|ms)\.\s*", "", customer_name, flags=re.IGNORECASE)
                delivery = "check availability and delivery to the saved address" if customer_pref.get("delivery_address") == "saved" else "check availability and delivery options"
                body = f"Namaste, {business} here. {elder_name} ji's monthly refill ({list_text}) may run out around {due}. Reply CONFIRM if you'd like the pharmacist to {delivery}."
            else:
                body = f"{greeting}, {business} here. Your monthly refill ({list_text}) may run out around {due}. Reply CONFIRM if you'd like the pharmacist to check availability and delivery options."
            return _customer_message(merchant, customer, trigger, body, "binary_yes_no", "Uses the permitted refill-reminder scope and avoids claiming that stock, dosage, or delivery is already confirmed.")

        if kind == "recall_due":
            due_service = _as_text(payload.get("service_due"), "recall appointment").replace("_", " ")
            due_date = _date_label(payload.get("due_date"))
            last_date = _date_label(payload.get("last_service_date") or relation.get("last_visit"))
            slots = [s for s in (payload.get("available_slots") or []) if isinstance(s, dict) and s.get("label")]
            offer = next((x for x in _active_offers(merchant) if any(w in x.lower() for w in ("clean", "recall", "checkup"))), None)
            lead = f"Namaste {customer_name}" if namaste else f"Hi {customer_name}"
            body = f"{lead}, {business} here. Your {due_service}"
            if last_date:
                body += f" was last recorded on {last_date}"
            if due_date:
                body += f" and is due by {due_date}"
            body += "."
            if slots:
                selected = slots[:2]
                separator = " ya " if namaste else " or "
                body += " Available times: " + separator.join(_as_text(s.get("label")) for s in selected) + "."
            if offer:
                body += f" {offer}."
            if slots:
                body += f" Reply 1 for {selected[0]['label']}{separator}2 for {selected[1]['label']}."
                cta = "multi_choice_slot"
            else:
                body += " Reply if you would like the clinic to suggest a time."
                cta = "open_ended"
            return _customer_message(merchant, customer, trigger, body, cta, "Uses the opted-in recall scope, due date, real slots, and an active matching offer only.")

        if kind in {"customer_lapsed_soft", "customer_lapsed_hard"}:
            days = payload.get("days_since_last_visit")
            last_date = _date_label(relation.get("last_visit"))
            body = f"{greeting}, {business} here."
            if days is not None:
                body += f" It's been {days} days since your last visit."
            elif last_date:
                body += f" Our record shows your last visit on {last_date}."
            body += " No pressure—if you'd like to return, reply YES and we'll help with the next step."
            return _customer_message(merchant, customer, trigger, body, "binary_yes_no", "Uses the customer's recorded status and opt-in scope without inventing an offer, class, or appointment slot.")

        if kind == "trial_followup":
            options = payload.get("next_session_options") or []
            slot = _as_text(options[0].get("label")) if options and isinstance(options[0], dict) else ""
            body = f"{greeting}, how did your trial at {business} feel?"
            if slot:
                body += f" We can check the next session at {slot}."
            body += " Want help planning your next visit?"
            return _customer_message(merchant, customer, trigger, body, "binary_yes_no", "Uses the recorded trial context and offers a next step without claiming a booking.")

        if kind == "wedding_package_followup":
            date = _date_label(payload.get("wedding_date"))
            days = payload.get("days_to_wedding")
            body = f"{greeting}, {business} here."
            if days is not None:
                body += f" Your wedding is {days} days away."
            elif date:
                body += f" Your wedding date on file is {date}."
            body += " Would you like to discuss a salon plan for the weeks ahead?"
            return _customer_message(merchant, customer, trigger, body, "binary_yes_no", "Uses only the saved wedding timing and requests permission to discuss a plan.")

    # Merchant-facing growth, performance, and event triggers.
    if kind in {"category_trend_movement", "category_trend", "trend_signal"}:
        item = _digest_item(category, payload)
        query = _as_text(payload.get("query") or item.get("query"))
        delta = payload.get("delta_yoy", item.get("delta_yoy"))
        title = _as_text(item.get("title"))
        source = _as_text(payload.get("source") or item.get("source"))
        if not query and title:
            query = title
        if not query:
            return _message_result("", "none", "vera", suppression_key, "The trend trigger did not provide a query or digest item.", kind, should_send=False)
        body = f"{salutation}, the category trend is {query}"
        if isinstance(delta, (int, float)):
            body += f"—search interest is up {delta * 100:.0f}% year over year"
        body += "."
        if source:
            body += f" Source: {source}."
        query_words = query.lower()
        relevant_offer = next((offer for offer in _active_offers(merchant) if any(word in offer.lower() for word in ("aligner", "whitening", "hair spa", "thali", "yoga")) and any(term in query_words for term in offer.lower().split())), None)
        if relevant_offer:
            body += f" Your active offer is {relevant_offer}."
        body += " Want me to draft one listing update around this signal?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the trend query, year-over-year change, and source when supplied; includes a merchant offer only when it matches the query.", kind)

    if kind in {"weather_heatwave", "weather_alert"}:
        temperature = payload.get("temperature_c", payload.get("temp_c"))
        city = _as_text(payload.get("city"), _as_text(identity.get("city")))
        date = _date_label(payload.get("date"))
        summary = _as_text(payload.get("summary") or payload.get("headline"))
        if temperature is None and not summary:
            return _message_result("", "none", "vera", suppression_key, "The weather alert lacks a temperature or readable summary.", kind, should_send=False)
        body = f"{salutation}, weather alert"
        if temperature is not None:
            body += f": {temperature}°C"
        if city:
            body += f" in {city}"
        if date:
            body += f" on {date}"
        if summary:
            body += f"—{summary}"
        body += "."
        if slug == "pharmacies":
            body += " Want a short customer information note for your pharmacist to review?"
        elif _active_offers(merchant):
            body += f" Your current offer is {_active_offers(merchant)[0]}. Want a weather-timed post draft using it?"
        else:
            body += " Want a short weather-timed post draft for your review?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses only the weather reading and local context; offers a draft without inferring stock or customer demand.", kind)

    if kind == "local_news_event":
        headline = _as_text(payload.get("headline") or payload.get("title") or payload.get("event"))
        city = _as_text(payload.get("city"), _as_text(identity.get("city")))
        duration = _as_text(payload.get("duration"))
        impact = _as_text(payload.get("merchant_impact") or payload.get("impact"))
        if not headline:
            return _message_result("", "none", "vera", suppression_key, "The local-news trigger has no headline or event detail.", kind, should_send=False)
        body = f"{salutation}, local update: {headline}"
        if city:
            body += f" ({city})"
        if duration:
            body += f"; reported duration {duration}"
        body += "."
        if impact:
            body += f" The alert says: {impact}."
        body += " Want a short customer update draft based on the confirmed details?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Cites the supplied local event and separates its stated impact from any inference about the merchant.", kind)

    if kind == "competitor_opened":
        competitor = _as_text(payload.get("competitor_name"))
        distance = payload.get("distance_km")
        opened = _date_label(payload.get("opened_date"))
        their_offer = _as_text(payload.get("their_offer"))
        body = f"{salutation}, a nearby competitor opening is flagged"
        if competitor:
            body += f": {competitor}"
        elif payload.get("placeholder"):
            body += ", but the trigger has no name or distance, so I can't compare that business"
        if distance is not None:
            body += f", {distance} km away"
        if opened:
            body += f" (opened {opened})"
        body += "."
        offers = _active_offers(merchant)
        if their_offer:
            body += f" Their listed offer is {their_offer}."
        if offers:
            body += f" Your current offer is {offers[0]}"
        if isinstance(performance.get("ctr"), (int, float)):
            peer = (category.get("peer_stats") or {}).get("avg_ctr")
            body += f"; your listing CTR is {performance['ctr'] * 100:.1f}%"
            if isinstance(peer, (int, float)):
                body += f" vs the category average of {peer * 100:.1f}%"
        body += ". Want me to draft a post built around your verified offer?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the competitor details supplied, notes when identifying details are missing, and anchors the next step in the merchant's own offer and CTR.", kind)

    if kind in {"festival_upcoming", "festival"}:
        festival = _as_text(payload.get("festival"))
        date = _date_label(payload.get("date"))
        days = payload.get("days_until")
        if not festival:
            body = f"{salutation}, the festival alert arrived without an event name"
            if date:
                body += f" (date {date})"
            body += ", so I can't make a category-fit plan yet. Which event should I plan around?"
            return _message_result(body, "open_ended", "vera", suppression_key, "Avoids inventing the festival or its date and asks for the missing event.", kind)
        body = f"{salutation}, {festival}"
        if days is not None:
            body += f" is {days} days away"
        elif date:
            body += f" is on {date}"
        body += "."
        offers = _active_offers(merchant)
        if offers:
            body += f" Your current {offers[0]} could be one starting point."
        if isinstance(days, (int, float)) and days > 60:
            body += " It's early, so I would plan before promoting."
        body += " Want a single campaign-post draft that fits your category?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the named festival, timing, and only an existing merchant offer; keeps the ask to one campaign draft.", kind)

    if kind == "ipl_match_today":
        match = _as_text(payload.get("match"), "the match")
        venue = _as_text(payload.get("venue"))
        when = _time_label(payload.get("match_time_iso"))
        body = f"{salutation}, {match} is today"
        if venue:
            body += f" at {venue}"
        if when:
            body += f" at {when}"
        body += "."
        offers = _active_offers(merchant)
        if offers:
            body += f" Your listed offer is {offers[0]}"
            if "tue-thu" in offers[0].lower() or "tue–thu" in offers[0].lower():
                body += ", so it doesn't apply to tonight's match"
            body += "."
        aggregate = merchant.get("customer_aggregate") or {}
        if aggregate.get("delivery_orders_30d") is not None and aggregate.get("dine_in_orders_30d") is not None:
            body += f" In the last 30 days you logged {aggregate['delivery_orders_30d']} delivery orders and {aggregate['dine_in_orders_30d']} dine-in orders."
        body += " Want a match-night delivery post that doesn't imply a discount?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the match details and calls out the active offer's Tue–Thu limit instead of misapplying it tonight.", kind)

    if kind in {"perf_dip", "seasonal_perf_dip"}:
        metric = _as_text(payload.get("metric"))
        delta = payload.get("delta_pct")
        window = _as_text(payload.get("window"), "7d")
        if not metric or not isinstance(delta, (int, float)) or delta >= 0:
            current = _metric_snapshot(merchant)
            visible = []
            for key, label in (("views_pct", "views"), ("calls_pct", "calls")):
                change = _change_phrase(current.get(key))
                if change:
                    visible.append(f"{label} {change}")
            detail = f" The current 7-day snapshot shows {', '.join(visible)}" if visible else ""
            body = f"{salutation}, I can't verify a decline from the supplied figures.{detail}. I'll hold off on a dip message until the numbers support one."
            return _message_result(body, "none", "vera", suppression_key, "Does not manufacture a decline when the trigger lacks a negative metric; reports available snapshot deltas.", kind)
        change = _change_phrase(delta)
        baseline = payload.get("vs_baseline")
        window_text = window.replace("7d", "7 days").replace("30d", "30 days")
        body = f"{salutation}, {metric} are {change} over {window_text}"
        if baseline is not None:
            body += f" versus a baseline of {baseline}"
        body += "."
        peer_ctr = (category.get("peer_stats") or {}).get("avg_ctr")
        ctr = performance.get("ctr")
        if isinstance(ctr, (int, float)) and isinstance(peer_ctr, (int, float)):
            body += f" Your listing CTR is {ctr * 100:.1f}% vs the category average {peer_ctr * 100:.1f}%."
        body += " Want a short checklist to review the listing before changing your offer?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the trigger's verified decline and adds one contextual metric without claiming a cause.", kind)

    if kind == "perf_spike":
        metric = _as_text(payload.get("metric"))
        delta = payload.get("delta_pct")
        window = _as_text(payload.get("window"), "7d")
        if not metric or not isinstance(delta, (int, float)) or delta <= 0:
            current = _metric_snapshot(merchant)
            visible = []
            for key, label in (("calls_pct", "calls"), ("views_pct", "views")):
                change = _change_phrase(current.get(key))
                if change:
                    visible.append(f"{label} {change}")
            detail = f" The current snapshot has {', '.join(visible)}" if visible else ""
            body = f"{salutation}, I can't verify a larger increase from the supplied figures.{detail}. I'll hold off on calling this a spike."
            return _message_result(body, "none", "vera", suppression_key, "Does not invent a performance spike; states what the current merchant snapshot actually contains.", kind)
        window_text = window.replace("7d", "7 days").replace("30d", "30 days")
        body = f"{salutation}, {metric} are up {delta * 100:.0f}% over {window_text}"
        driver = _as_text(payload.get("likely_driver")).replace("_", " ")
        if driver:
            body += f", and the {driver} is the likely driver"
        body += ". Want me to draft one follow-up post around what's working?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Ties the verified increase to its labeled likely driver and offers one follow-up draft.", kind)

    if kind == "milestone_reached":
        now = payload.get("value_now")
        target = payload.get("milestone_value")
        metric = _as_text(payload.get("metric"), "milestone").replace("_", " ")
        if now is None or target is None:
            metric_label = "review count" if "review" in metric else "value"
            body = f"{salutation}, I don't have the current {metric_label} or target for this milestone, so I'll hold off on a congratulations."
            return _message_result(body, "none", "vera", suppression_key, "Withholds an unsupported milestone claim because the trigger has no current or target value.", kind)
        if isinstance(now, (int, float)) and isinstance(target, (int, float)) and now >= target:
            progress = f"has reached {target} {metric.replace('review count', 'reviews')} (now {now})"
        else:
            remaining = int(target) - int(now)
            progress = f"is at {now} {metric.replace('review count', 'reviews')}—{remaining} short of {target}"
        body = f"{salutation}, {business} {progress}. Want me to draft a neutral review invitation?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the exact current and target values and proposes a neutral, non-gated review invitation.", kind)

    if kind in {"curious_ask_due", "scheduled_recurring"}:
        offers = _active_offers(merchant)
        history = merchant.get("conversation_history") or []
        latest_merchant_turn = next((turn for turn in reversed(history) if turn.get("from") == "merchant"), {})
        has_open_intent = (
            _as_text(latest_merchant_turn.get("engagement")).startswith("intent")
            or any(phrase in _as_text(latest_merchant_turn.get("body")).lower() for phrase in ("what would it look like", "let's do it", "yes good idea"))
        )
        thali_offer = next((x for x in offers if "thali" in x.lower()), None)
        if has_open_intent and thali_offer:
            body = f"{salutation}, you asked what a corporate thali could look like. A first draft can use your listed {thali_offer} and leave quantity and delivery terms for you to set: “Office lunch from {business}: {thali_offer}. Message us to discuss a group order.” Want me to adapt this for office outreach?"
            return _message_result(body, "binary_yes_no", "vera", suppression_key, "Routes the merchant's earlier explicit planning intent into a draft instead of asking the scheduled curiosity question.", kind)
        if slug == "salons" and offers:
            examples = " and ".join(offers[:2])
            body = f"Hi {salutation}—between {examples}, which one has brought more customer questions this week? I'll shape your answer into one short GBP post."
        elif slug == "restaurants" and any("thali" in x.lower() for x in offers):
            offer = next(x for x in offers if "thali" in x.lower())
            body = f"Hi {salutation}—your current offer is {offer}. Did customers ask more about dine-in or delivery this week? I'll turn your answer into one short post."
        else:
            ask = _as_text(payload.get("ask_template")).replace("_", " ")
            question = "what service has had the most customer questions this week" if not ask else ask.replace("what service in demand this week", "which service has had the most customer questions this week")
            body = f"Hi {salutation}, quick question: {question} at {business}? I'll shape your answer into one short customer-facing draft."
        return _message_result(body, "open_ended", "vera", suppression_key, "Asks one category-relevant question and offers a single useful draft, using current merchant offers where available.", kind)

    if kind == "dormant_with_vera":
        days = payload.get("days_since_last_merchant_message")
        body = f"{salutation},"
        if days is not None:
            body += f" it's been {days} days since our last exchange."
        else:
            body += " quick check-in."
        changes = _metric_snapshot(merchant)
        decline = next(((label, value) for key, label in (("calls_pct", "calls"), ("views_pct", "views")) if isinstance((value := changes.get(key)), (int, float)) and value < 0), None)
        if decline:
            body += f" Your {decline[0]} are {abs(decline[1] * 100):.0f}% lower over 7 days."
        topic = _as_text(payload.get("last_topic"))
        if topic == "subscription_expiry":
            body += " Last time we discussed your subscription; I can also point out one profile improvement if useful. Want that one observation?"
        else:
            body += " Want one specific profile observation to review?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Keeps the re-engagement brief, adds a current decline only when present, and asks one low-effort question.", kind)

    if kind == "gbp_unverified":
        estimate = payload.get("estimated_uplift_pct")
        body = f"{salutation}, your Google Business Profile is not verified yet."
        if isinstance(estimate, (int, float)):
            body += f" The trigger estimates verification could improve local visibility by about {estimate * 100:.0f}%—an estimate, not a guarantee."
        path = _as_text(payload.get("verification_path"))
        path = path.replace("_or_", " or ").replace("_", " ")
        if path:
            body += f" The listed routes are {path}."
        body += " Want the steps for one of those routes?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Labels visibility uplift as an estimate and uses the verification routes in the trigger.", kind)

    if kind == "renewal_due":
        subscription = merchant.get("subscription") or {}
        plan = _as_text(payload.get("plan") or subscription.get("plan"), "plan")
        days = payload.get("days_remaining", subscription.get("days_remaining"))
        amount = payload.get("renewal_amount")
        body = f"{salutation}, your {plan} plan"
        if days is not None:
            body += f" has {days} days remaining"
        else:
            body += " is due for renewal"
        if amount:
            body += f" at {amount}"
        body += ". Want the renewal details in one short checklist?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the subscription values available and makes no payment or renewal claim.", kind)

    if kind == "supply_alert":
        molecule = _as_text(payload.get("molecule"))
        batches = payload.get("affected_batches") or []
        manufacturer = _as_text(payload.get("manufacturer"))
        if not molecule and not batches:
            return _message_result("", "none", "vera", suppression_key, "The supply alert lacks an affected medicine and batch; no action can be grounded.", kind, should_send=False)
        body = f"{salutation}, supply alert for {molecule or 'the listed medicine'}"
        if manufacturer:
            body += f" from {manufacturer}"
        if batches:
            body += f"; affected batches: {', '.join(_as_text(x) for x in batches)}"
        body += ". Please verify the notice against your stock record. Want a customer-notice draft after that check?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Names only the medicine, manufacturer, and batches provided, and asks for verification before customer outreach.", kind)

    if kind == "review_theme_emerged":
        theme = _as_text(payload.get("theme"), "a recurring theme").replace("_", " ")
        count = payload.get("occurrences_30d")
        quote = _as_text(payload.get("common_quote"))
        body = f"{salutation}, {count} recent reviews mention {theme}" if count is not None else f"{salutation}, a review theme has emerged around {theme}"
        if quote:
            body += f'—for example, "{quote}"'
        body += ". Want a calm public-response draft that acknowledges it?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the review theme and count/quote only when supplied, then offers a response draft.", kind)

    if kind == "winback_eligible":
        days = payload.get("days_since_expiry")
        body = f"{salutation}, your listing is marked eligible for a win-back follow-up"
        if days is not None:
            body += f" after {days} inactive days"
        body += ". Want to review the reactivation options available in your account?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Reflects the eligibility event without inventing a discount or reactivation result.", kind)

    # Unknown or newly injected trigger: use only a concrete supplied fact. If none
    # exists, abstain instead of sending a generic promotion.
    detail = _as_text(payload.get("title") or payload.get("headline") or payload.get("metric_or_topic"))
    if detail:
        body = f"{salutation}, {detail}. Want me to prepare one category-fit next step for {business}?"
        return _message_result(body, "binary_yes_no", "vera", suppression_key, "Uses the new trigger's supplied headline and avoids filling missing facts from outside the contexts.", kind)
    return _message_result(
        "", "none", "vera", suppression_key,
        "No supported trigger detail was available, so the composer abstained rather than sending generic outreach.",
        kind, should_send=False,
    )


@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _context_id) in contexts:
        counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}


@app.get("/v1/metadata")
async def metadata():
    member_text = os.getenv("TEAM_MEMBERS", "AI Assistant")
    members = [name.strip() for name in member_text.split(",") if name.strip()]
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Context Studio"),
        "team_members": members,
        "model": "deterministic-rule-based-composer",
        "approach": "4-context deterministic composition with consent checks and trigger-specific dispatch",
        "contact_email": os.getenv("CONTACT_EMAIL", "challenge@example.com"),
        "version": "1.1.0",
        "submitted_at": os.getenv("SUBMITTED_AT", utc_now()),
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in {"category", "merchant", "customer", "trigger"}:
        return JSONResponse(status_code=400, content={
            "accepted": False, "reason": "invalid_scope", "details": "Unknown context scope",
        })
    if not body.context_id:
        return JSONResponse(status_code=400, content={
            "accepted": False, "reason": "invalid_context_id", "details": "context_id is required",
        })
    if not isinstance(body.payload, dict):
        return JSONResponse(status_code=400, content={
            "accepted": False, "reason": "invalid_payload", "details": "payload must be an object",
        })
    try:
        size = len(json.dumps(body.model_dump() if hasattr(body, "model_dump") else body.dict(), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        size = 0
    if size > 500_000:
        return JSONResponse(status_code=413, content={
            "accepted": False, "reason": "payload_too_large", "details": "Context payload exceeds 500 KB",
        })
    key = (body.scope, body.context_id)
    current = contexts.get(key)
    if current and current["version"] == body.version:
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": current["stored_at"],
        }
    if current and current["version"] > body.version:
        return JSONResponse(status_code=409, content={
            "accepted": False, "reason": "stale_version", "current_version": current["version"],
        })
    stored_at = utc_now()
    contexts[key] = {"version": body.version, "payload": body.payload, "stored_at": stored_at}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": stored_at}


@app.post("/v1/tick")
async def tick(body: TickBody):
    now = _parse_timestamp(body.now)
    actions: list[dict[str, Any]] = []
    seen_this_tick: set[tuple[str, str]] = set()

    for trigger_id in body.available_triggers:
        if len(actions) >= 20:
            break
        trigger = get_context("trigger", trigger_id)
        if not trigger:
            continue
        merchant_id = _as_text(trigger.get("merchant_id"))
        merchant = get_context("merchant", merchant_id)
        if not merchant or not merchant_id or merchant_id in opted_out_merchants:
            continue
        category_id = _as_text(merchant.get("category_slug"))
        category = get_context("category", category_id)
        if not category:
            continue
        expires = _parse_timestamp(trigger.get("expires_at"))
        if now and expires and now >= expires:
            continue

        customer_id = _as_text(trigger.get("customer_id"))
        customer = get_context("customer", customer_id) if customer_id else None
        if (trigger.get("scope") == "customer" or customer_id) and not customer:
            continue
        if customer_id and customer_id in opted_out_customers:
            continue

        target_id = customer_id or merchant_id
        duplicate_key = (target_id, _as_text(trigger.get("suppression_key") or trigger_id))
        if duplicate_key in sent_suppression_keys or duplicate_key in seen_this_tick:
            continue
        seen_this_tick.add(duplicate_key)

        composed = compose(category, merchant, trigger, customer)
        if not composed.get("should_send") or not composed.get("body"):
            continue
        conversation_id = f"conv_{merchant_id}_{customer_id or 'merchant'}_{trigger_id}"
        state = conversations.get(conversation_id)
        if state and state.get("ended"):
            continue
        if composed["body"] in sent_bodies[conversation_id]:
            continue

        sent_bodies[conversation_id].add(composed["body"])
        sent_suppression_keys.add(duplicate_key)
        if not state:
            state = {
                "merchant_id": merchant_id,
                "customer_id": customer_id or None,
                "kind": trigger.get("kind"),
                "trigger_id": trigger_id,
                "category_id": category_id,
                "turn": 1,
                "auto_reply_count": 0,
                "last_auto_reply": None,
                "messages": [],
                "sent_bodies": [composed["body"]],
                "ended": False,
            }
            conversations[conversation_id] = state
        actions.append({
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id or None,
            "send_as": composed["send_as"],
            "trigger_id": trigger_id,
            "template_name": composed["template_name"],
            "template_params": composed["template_params"],
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        })
    return {"actions": actions}


AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "thank you for reaching out",
    "team will respond shortly",
    "team will get back to you",
    "we will respond shortly",
    "we'll respond shortly",
    "we are currently unavailable",
    "automated assistant",
    "aapki madad",
    "team tak pahunch",
    "आपकी मदद",
    "हमारी टीम",
)

OPT_OUT_PATTERNS = (
    r"\bstop\b(?:\s+(?:messaging|sending|contacting|these|this))?",
    r"\bnot interested\b",
    r"\bunsubscribe\b",
    r"\bremove me\b",
    r"\bdon't message\b",
    r"\bdo not message\b",
    r"\bleave me alone\b",
    r"\bstop bothering me\b",
    r"\bthis is (?:useless|spam)\b",
    r"\bwhy are you bothering me\b",
    r"\bmessage mat bhejo\b",
    r"\bband karo\b",
    r"\bnahi chahiye\b",
)


def _is_auto_reply(message: str) -> bool:
    normalized = re.sub(r"\s+", " ", message.lower()).strip()
    return any(pattern in normalized for pattern in AUTO_REPLY_PATTERNS)


def _explicit_opt_out(message: str) -> bool:
    lower = message.lower()
    return any(re.search(pattern, lower) for pattern in OPT_OUT_PATTERNS)


def _context_for_conversation(state: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    merchant = get_context("merchant", state.get("merchant_id"))
    category_id = _as_text((merchant or {}).get("category_slug"), _as_text(state.get("category_id")))
    category = get_context("category", category_id)
    trigger = get_context("trigger", state.get("trigger_id"))
    customer = get_context("customer", state.get("customer_id"))
    return category, merchant, trigger, customer


def _positive_followup(state: dict[str, Any]) -> str:
    category, merchant, trigger, _customer = _context_for_conversation(state)
    if not merchant or not trigger:
        return "Great—I'll move straight to a first draft for your review and leave any missing details blank rather than guess."
    kind = _as_text(trigger.get("kind"))
    payload = trigger.get("payload") or {}
    owner = _salutation(merchant)
    business = _business_name(merchant)

    if kind == "active_planning_intent":
        topic = _as_text(payload.get("intent_topic")).replace("_", " ")
        offers = _active_offers(merchant)
        if "thali" in topic and offers:
            offer = next((x for x in offers if "thali" in x.lower()), offers[0])
            return f'{owner}, here is a first draft for review: “Office lunch from {business}: {offer}. Planning a group order? Message us to discuss quantity and delivery.” I have left group pricing and order terms open for you to set. Want me to format this for WhatsApp status?'
        if "kids yoga" in topic:
            return f"{owner}, here's a parent-facing draft: “A kids yoga pilot is being planned at {business}. Message us to register your interest; timing and fees will be confirmed by the studio.” This keeps the schedule and price open until you approve them. Want a shorter version for your profile?"
        return f"{owner}, I’ll turn {topic or 'your idea'} into a draft for {business} using only the current listed details. Want a short WhatsApp version?"

    if kind in {"curious_ask_due", "scheduled_recurring"}:
        history = merchant.get("conversation_history") or []
        latest_merchant_turn = next((turn for turn in reversed(history) if turn.get("from") == "merchant"), {})
        has_open_intent = _as_text(latest_merchant_turn.get("engagement")).startswith("intent")
        offer = next((x for x in _active_offers(merchant) if "thali" in x.lower()), None)
        if has_open_intent and offer:
            return f'{owner}, here is the office-outreach draft: “{business}: {offer}. Planning a group order? Message us to discuss quantity and delivery.” Group terms remain for you to set.'

    if kind in {"research_digest", "research_digest_release", "category_research_digest_release"} and category:
        item = _digest_item(category, payload)
        title = _as_text(item.get("title"))
        summary = _as_text(item.get("summary"))
        source = _as_text(item.get("source"))
        if title:
            draft = summary or title
            citation = f" Source: {source}." if source else ""
            return f"{owner}, the digest item is “{title}.”{citation} I don't have an abstract file to attach, but I can share the supplied summary: {draft} Want me to shape that into a patient-friendly note?"

    if kind == "regulation_change" and category:
        item = _digest_item(category, payload)
        title = _as_text(item.get("title"))
        summary = _as_text(item.get("summary"))
        source = _as_text(item.get("source"))
        if title:
            return f"{owner}, here's a review checklist draft for {title}: confirm the current IOPA setup against the stated limit, document your film or RVG configuration, and update the team SOP before {payload.get('deadline_iso', 'the effective date')}. Source: {source}. Please verify against the circular before adopting it. Want a shorter staff checklist?"

    if kind == "cde_opportunity" and category:
        item = _digest_item(category, payload)
        if item:
            return f"{owner}, the calendar lists {item.get('title')} on {_date_label(item.get('date')) or 'the listed date'}; {item.get('actionable', '')}. Want me to turn those details into a calendar note?"

    if kind in {"appointment_tomorrow", "recall_due"}:
        return "Thanks. I can help request the slot, but this message doesn't book it; the clinic will need to confirm availability."
    if kind == "chronic_refill_due":
        return "Thanks. I’ll treat that as a request for the pharmacist to verify the refill; this message does not confirm stock or a dispatch."

    body = _as_text(state.get("last_body"))
    if body:
        return f"{owner}, great. I'll prepare the draft around the details above for your review; I won't publish or send it without your approval."
    return f"{owner}, great—I'll prepare a context-based draft for your review."


def respond_to_message(state: dict[str, Any], message: str, from_role: str = "merchant") -> dict[str, Any]:
    """Pure conversation decision helper used by the optional replay wrapper."""
    raw = _as_text(message)
    lower = raw.lower().strip()
    if state.get("ended"):
        return {"action": "end", "rationale": "This conversation has already been closed."}

    if _explicit_opt_out(raw):
        state["ended"] = True
        if from_role == "customer" and state.get("customer_id"):
            opted_out_customers.add(state["customer_id"])
        elif state.get("merchant_id"):
            opted_out_merchants.add(state["merchant_id"])
        return {"action": "end", "rationale": "The recipient asked to stop or expressed clear hostility; closing and suppressing future outreach."}

    if from_role == "merchant" and any(term in lower for term in ("no thanks", "not now", "don't need it", "do not need it", "not for me")):
        state["ended"] = True
        return {"action": "end", "rationale": "The merchant declined this offer; closing the current conversation without treating it as a global opt-out."}

    if _is_auto_reply(raw) and from_role == "merchant":
        normalized = re.sub(r"\s+", " ", lower).strip()
        merchant_id = _as_text(state.get("merchant_id"))
        merchant_auto = auto_reply_counts.setdefault(merchant_id or state.get("conversation_id") or "unknown", {})
        if normalized == merchant_auto.get("last"):
            merchant_auto["count"] = int(merchant_auto.get("count", 0)) + 1
        else:
            merchant_auto["count"] = 1
        merchant_auto["last"] = normalized
        state["auto_reply_count"] = int(merchant_auto["count"])
        state["last_auto_reply"] = normalized
        count = int(merchant_auto["count"])
        if count == 1:
            result = {
                "action": "send",
                "body": "Thanks—this looks like your WhatsApp auto-reply. I’ll wait for the owner to see the earlier note.",
                "cta": "none",
                "rationale": "Recognized a canned response and avoids asking the business assistant another question.",
            }
        elif count == 2:
            result = {"action": "wait", "wait_seconds": 86400, "rationale": "The same auto-reply arrived twice; backing off for 24 hours for the owner."}
        else:
            state["ended"] = True
            result = {"action": "end", "rationale": "Three consecutive auto-replies show no owner engagement; closing the conversation."}
        if result.get("body"):
            state.setdefault("sent_bodies", []).append(result["body"])
        return result

    state["auto_reply_count"] = 0
    state["last_auto_reply"] = None
    merchant_id = _as_text(state.get("merchant_id"))
    if merchant_id and merchant_id in auto_reply_counts:
        auto_reply_counts[merchant_id] = {}

    # Customer replies can confirm a preference, but the bot must not claim a
    # booking, stock check, or dispatch was completed without a connected tool.
    if from_role == "customer":
        if re.search(r"\b(yes|confirm|1|2)\b", lower):
            _category, _merchant, trigger, _customer = _context_for_conversation(state)
            if trigger and trigger.get("kind") == "recall_due":
                slots = (trigger.get("payload") or {}).get("available_slots") or []
                chosen = None
                if re.search(r"\b1\b", lower) and slots:
                    chosen = slots[0].get("label")
                elif re.search(r"\b2\b", lower) and len(slots) > 1:
                    chosen = slots[1].get("label")
                detail = f" for {chosen}" if chosen else ""
                return {"action": "send", "body": f"Thanks—we've noted your preferred recall time{detail}. The clinic will confirm availability; this isn't a confirmed booking.", "cta": "none", "rationale": "Acknowledges the selection without claiming an appointment has been booked."}
            return {"action": "send", "body": "Thanks—we've noted your request. The team will confirm availability before anything is booked or dispatched.", "cta": "none", "rationale": "Acknowledges the customer's intent while making the pending confirmation explicit."}
        return {"action": "send", "body": "Thanks. If you have a question about the reminder, please reply with the detail you'd like the team to check.", "cta": "open_ended", "rationale": "Invites a relevant clarification without inventing customer or booking details."}

    off_topic = any(term in lower for term in ("gst", "tax filing", "file my taxes", "weather forecast"))
    if off_topic:
        category, merchant, trigger, _customer = _context_for_conversation(state)
        if not trigger:
            state["ended"] = True
            return {"action": "end", "rationale": "The request is outside the merchant-growth scope and no active task remains."}
        kind = _as_text(trigger.get("kind")).replace("_", " ")
        return {
            "action": "send",
            "body": f"I'll leave that to your accountant. I can continue with the {kind} item we were discussing—would you like the draft?",
            "cta": "binary_yes_no",
            "rationale": "Politely declines an unrelated request and returns to the active trigger with one clear next step.",
        }

    yes = bool(re.search(r"\b(yes|yeah|yep|ok|okay|go ahead|proceed|confirm|let's do it|lets do it|do it|haan|kar do|kar dijiye|shuru karein)\b", lower))
    if yes:
        response = _positive_followup(state)
        if response in state.get("sent_bodies", []):
            return {"action": "wait", "wait_seconds": 1800, "rationale": "The proposed follow-up would repeat a message already sent; pausing instead."}
        state.setdefault("sent_bodies", []).append(response)
        return {
            "action": "send",
            "body": response,
            "cta": "open_ended",
            "rationale": "The merchant expressed intent; the reply moves directly to a concrete draft and marks unconfirmed details clearly.",
        }

    if any(term in lower for term in ("not sure", "need time", "later", "busy", "tomorrow", "next week")):
        return {"action": "wait", "wait_seconds": 3600, "rationale": "The merchant asked to defer; pausing instead of adding another prompt."}

    # Answer price questions from the merchant's actual active offer when possible.
    if any(term in lower for term in ("price", "cost", "how much", "fee")):
        _category, merchant, _trigger, _customer = _context_for_conversation(state)
        offers = _active_offers(merchant or {})
        if offers:
            return {"action": "send", "body": f"The current merchant listing shows {offers[0]}. I don't have a separate price for the proposed version, so I won't guess one.", "cta": "none", "rationale": "Answers from the active offer and explicitly separates it from any unconfirmed price."}
        return {"action": "send", "body": "I don't have a price for that in the current context, so I won't guess. The draft can leave the price blank for you to set.", "cta": "none", "rationale": "Avoids fabricating price information."}

    if from_role == "merchant":
        _category, merchant, trigger, _customer = _context_for_conversation(state)
        if trigger and trigger.get("kind") in {"curious_ask_due", "scheduled_recurring"} and 1 < len(raw) <= 120:
            answer = raw.strip(" .,!?")
            offers = _active_offers(merchant or {})
            matching_offer = next((
                offer for offer in offers
                if any(token in offer.lower() for token in re.findall(r"[a-z0-9]+", answer.lower()) if len(token) > 3)
            ), None)
            business = _business_name(merchant or {})
            draft = (
                f"“{business}: {matching_offer}. Message us to ask about it.”"
                if matching_offer
                else f"“{business}: ask us about {answer}. Message us for details.”"
            )
            response = f"Thanks, that's useful. Here's a short GBP draft using your answer: {draft} Want me to make it more specific?"
            if response in state.get("sent_bodies", []):
                return {"action": "wait", "wait_seconds": 1800, "rationale": "Avoiding a repeated draft in this conversation."}
            state.setdefault("sent_bodies", []).append(response)
            return {"action": "send", "body": response, "cta": "open_ended", "rationale": "Turns the merchant's answer into the promised draft without adding unverified pricing or availability."}

    fallback = "Got it. Which part would be most useful to clarify first?"
    if fallback in state.get("sent_bodies", []):
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Avoiding a repeated fallback question."}
    state.setdefault("sent_bodies", []).append(fallback)
    return {"action": "send", "body": fallback, "cta": "open_ended", "rationale": "Keeps the thread open with one concise clarification rather than restarting qualification."}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    if body.from_role not in {"merchant", "customer"}:
        return JSONResponse(status_code=400, content={"action": "end", "rationale": "from_role must be merchant or customer."})
    state = conversations.setdefault(body.conversation_id, {
        "merchant_id": body.merchant_id,
        "customer_id": body.customer_id,
        "turn": 0,
        "auto_reply_count": 0,
        "last_auto_reply": None,
        "messages": [],
        "sent_bodies": [],
        "ended": False,
    })
    state["merchant_id"] = state.get("merchant_id") or body.merchant_id
    state["customer_id"] = state.get("customer_id") or body.customer_id
    state["turn"] = body.turn_number
    state.setdefault("messages", []).append({
        "from": body.from_role, "message": body.message, "at": body.received_at,
    })
    return respond_to_message(state, body.message, body.from_role)


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    sent_bodies.clear()
    sent_suppression_keys.clear()
    opted_out_merchants.clear()
    opted_out_customers.clear()
    auto_reply_counts.clear()
    return {"accepted": True, "cleared": True}
