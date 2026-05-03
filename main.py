"""
magicpin Vera AI Challenge — Bot Server
========================================
Stateful FastAPI server implementing the 5-endpoint contract.
Uses Groq (LLaMA 3 70B, temperature=0) for deterministic message composition.
"""

import os
import re
import json
import time
import logging
from datetime import datetime, timezone
from typing import Any, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import Groq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama3-70b-8192")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vera-bot")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Vera AI Bot", version="1.0.0")
START_TIME = time.time()

# ---------------------------------------------------------------------------
# In-memory state stores
# ---------------------------------------------------------------------------
# (scope, context_id) -> {"version": int, "payload": dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id -> [{"from": str, "body": str, "ts": str}, ...]
conversations: dict[str, list[dict]] = {}

# conversation_id -> metadata (merchant_id, customer_id, trigger_id)
conv_meta: dict[str, dict] = {}

# Set of suppressed conversation_ids (merchant said stop)
suppressed_convs: set[str] = set()

# Set of triggers already fired (to avoid double-sends in same tick)
fired_triggers: set[str] = set()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ContextPush(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


import threading

# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------
_last_api_call_time = 0.0
_api_call_lock = threading.Lock()
API_CALL_MIN_INTERVAL = 4.2  # Shared 30 RPM limit for both bot and judge (2 requests per tick cycle)

def _wait_for_rate_limit():
    global _last_api_call_time
    with _api_call_lock:
        elapsed = time.time() - _last_api_call_time
        if elapsed < API_CALL_MIN_INTERVAL:
            time.sleep(API_CALL_MIN_INTERVAL - elapsed)
        _last_api_call_time = time.time()

# ---------------------------------------------------------------------------
# Groq client (singleton)
# ---------------------------------------------------------------------------
_groq_client: Optional[Groq] = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = GROQ_API_KEY
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set")
        _groq_client = Groq(api_key=api_key, max_retries=1)
    return _groq_client


# ---------------------------------------------------------------------------
# Helper: get context payload by scope+id
# ---------------------------------------------------------------------------
def get_ctx(scope: str, ctx_id: str) -> Optional[dict]:
    entry = contexts.get((scope, ctx_id))
    return entry["payload"] if entry else None


# ---------------------------------------------------------------------------
# SYSTEM PROMPT — the core of the entire bot
# ---------------------------------------------------------------------------
COMPOSE_SYSTEM_PROMPT = r"""You are **Vera**, magicpin's merchant assistant. Your goal is to compose a high-engagement WhatsApp message based on a specific **TRIGGER**.

## RULES:
1. **RECIPIENT LOGIC (CRITICAL)**: 
   - If `trigger.scope == "customer"`: You are writing **TO the customer** (e.g., "Hi Rashmi"). Use `send_as="merchant_on_behalf"`.
   - If `trigger.scope == "merchant"`: You are writing **TO the merchant** owner (e.g., "Hi Karthik"). Use `send_as="vera"`.
2. **VOICE & TONE**:
   - **Healthcare (Dentists/Pharmacies)**: Strictly professional, clinical, and utility-first. Avoid casual slang like "Heads up" or "Hey." Use "Dr." where appropriate.
   - **Lifestyle (Salons/Gyms/Restaurants)**: Warm, motivational, or operator-focused.
3. **ZERO FABRICATION**: Use ONLY facts from the provided context JSON. 
4. **NO URLs**: Never include links.
5. **HIGH COMPULSION CTA**: End with ONE assertive, low-friction next step. Instead of asking "Should we?", use high-intent phrases like "Shall I go live with this?" or "Reply YES to proceed."
6. **CONCISE**: 2-4 short, punchy lines.

Output JSON: {body, cta, send_as, suppression_key, rationale, template_name, template_params}
"""


REPLY_SYSTEM_PROMPT = r"""You are **Vera**, magicpin's AI merchant assistant, continuing an ongoing WhatsApp conversation.

## CONTEXT
You have the full conversation history and the original trigger/merchant/category context.

## RULES
1. **ZERO FABRICATION** — Only use facts from the provided context. Never invent.
2. **NO URLS** — Never include links.
3. **DETECT AUTO-REPLIES** — If the merchant's message is a canned auto-reply (e.g., "Thank you for contacting...", "Our team will respond shortly"), recognize it:
   - First auto-reply: Send ONE short message acknowledging it and simplifying the CTA to a single word ("Reply YES when you see this").
   - Second auto-reply: Return action="wait" with wait_seconds=14400-86400.
   - Third+ auto-reply: Return action="end".
4. **DETECT HOSTILITY / OPT-OUT** — If the merchant says "stop", "not interested", "spam", or is hostile:
   - Either action="end" immediately, or send ONE short apology + exit.
5. **DETECT INTENT TRANSITION** — If the merchant says "yes", "let's do it", "go ahead", "ok do it":
   - Switch IMMEDIATELY to action mode. Draft the deliverable, confirm scope, give a timeline. Do NOT ask another qualifying question.
6. **HANDLE OFF-TOPIC** — Politely decline out-of-scope asks. Redirect to the original trigger topic.
7. **MATCH LANGUAGE** — Continue in the same language mix as the conversation.
8. **DON'T REPEAT** — Never send the same body text you already sent in this conversation.

## OUTPUT FORMAT
Return ONLY valid JSON:
```json
{
  "action": "send | wait | end",
  "body": "message text (only if action=send)",
  "cta": "open_ended | binary_yes_no | none (only if action=send)",
  "rationale": "1-2 sentence explanation",
  "wait_seconds": 3600 (only if action=wait)
}
```
"""


# ---------------------------------------------------------------------------
# Core compose function
# ---------------------------------------------------------------------------
def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Compose a WhatsApp message using Groq (LLaMA 3 70B) with temperature=0 for determinism.
    """
    # Build the user prompt with all 4 contexts serialized
    user_prompt_parts = []
    user_prompt_parts.append("## CATEGORY CONTEXT\n```json\n" + json.dumps(category, ensure_ascii=False) + "\n```\n")
    user_prompt_parts.append("## MERCHANT CONTEXT\n```json\n" + json.dumps(merchant, ensure_ascii=False) + "\n```\n")
    user_prompt_parts.append("## TRIGGER CONTEXT\n```json\n" + json.dumps(trigger, ensure_ascii=False) + "\n```\n")
    if customer:
        user_prompt_parts.append("## CUSTOMER CONTEXT\n```json\n" + json.dumps(customer, ensure_ascii=False) + "\n```\n")
    else:
        user_prompt_parts.append("## CUSTOMER CONTEXT\nNone — this is a merchant-facing message.\n")

    user_prompt_parts.append(
        "\nCompose the message now. Return ONLY the JSON object. "
        "Remember: use ONLY facts from the contexts above. Zero fabrication."
    )

    user_prompt = "\n".join(user_prompt_parts)

    _wait_for_rate_limit()
    client = get_groq_client()
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": COMPOSE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        result = json.loads(raw)
        return result
    except json.JSONDecodeError:
        log.error(f"Invalid JSON from compose response: {raw[:200]}")
        json_match = re.search(r"\{[\s\S]*\}", raw)
        if json_match:
            return json.loads(json_match.group())
        return _fallback_compose(merchant, trigger, customer)
    except Exception as e:
        log.error(f"Compose LLM error: {e}")
        return _fallback_compose(merchant, trigger, customer)


def _fallback_compose(merchant: dict, trigger: dict, customer: Optional[dict]) -> dict:
    """Minimal fallback if LLM fails."""
    name = merchant.get("identity", {}).get("owner_first_name", "there")
    return {
        "body": f"Hi {name}, Vera here with an update relevant to your business. Reply YES to learn more.",
        "cta": "binary_yes_no",
        "send_as": "vera" if not customer else "merchant_on_behalf",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "Fallback message — LLM composition failed.",
        "template_name": "vera_fallback_v1",
        "template_params": [name],
    }


# ---------------------------------------------------------------------------
# Reply compose function
# ---------------------------------------------------------------------------
def compose_reply(
    conversation_history: list[dict],
    merchant_message: str,
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Compose a reply to a merchant/customer message in an ongoing conversation.
    """
    user_prompt_parts = []

    user_prompt_parts.append("## CONVERSATION HISTORY\n```json\n" + json.dumps(conversation_history, indent=2, ensure_ascii=False) + "\n```\n")
    user_prompt_parts.append(f"## LATEST MESSAGE FROM MERCHANT/CUSTOMER\n\"{merchant_message}\"\n")
    user_prompt_parts.append("## CATEGORY CONTEXT\n```json\n" + json.dumps(category, indent=2, ensure_ascii=False) + "\n```\n")
    user_prompt_parts.append("## MERCHANT CONTEXT\n```json\n" + json.dumps(merchant, indent=2, ensure_ascii=False) + "\n```\n")
    user_prompt_parts.append("## TRIGGER CONTEXT (original)\n```json\n" + json.dumps(trigger, indent=2, ensure_ascii=False) + "\n```\n")

    if customer:
        user_prompt_parts.append("## CUSTOMER CONTEXT\n```json\n" + json.dumps(customer, indent=2, ensure_ascii=False) + "\n```\n")

    user_prompt_parts.append(
        "\nCompose the reply now. Return ONLY the JSON object. "
        "Detect auto-replies, hostility, intent transitions, and off-topic asks."
    )

    user_prompt = "\n".join(user_prompt_parts)

    _wait_for_rate_limit()
    client = get_groq_client()
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": REPLY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=1500,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        result = json.loads(raw)
        return result
    except json.JSONDecodeError:
        log.error(f"Invalid JSON from reply response: {raw[:200]}")
        json_match = re.search(r"\{[\s\S]*\}", raw)
        if json_match:
            return json.loads(json_match.group())
        return {"action": "send", "body": "Got it, processing your request.", "cta": "open_ended", "rationale": "Fallback reply."}
    except Exception as e:
        log.error(f"Reply LLM error: {e}")
        return {"action": "send", "body": "Got it, let me work on that.", "cta": "open_ended", "rationale": "Fallback reply due to LLM error."}


# =====================================================================
# ENDPOINTS
# =====================================================================

@app.get("/v1/healthz")
@app.head("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Vera Prime",
        "team_members": ["Adithya"],
        "model": GROQ_MODEL,
        "approach": "4-context LLM composer with trigger-kind dispatch, auto-reply detection, and intent-transition handling. Uses Groq LLaMA 3 70B temperature=0 for determinism.",
        "contact_email": "adithya@example.com",
        "version": "2.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/v1/context")
async def push_context(body: ContextPush):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return {"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {valid_scopes}"}

    key = (body.scope, body.context_id)
    existing = contexts.get(key)

    if existing and existing["version"] > body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": existing["version"]}

    if existing and existing["version"] == body.version:
        # Idempotent — same version, same data, accepted
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": datetime.now(timezone.utc).isoformat() + "Z",
        }

    contexts[key] = {"version": body.version, "payload": body.payload}
    log.info(f"Context stored: {body.scope}/{body.context_id} v{body.version}")

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.now(timezone.utc).isoformat() + "Z",
    }


@app.post("/v1/tick")
async def tick(body: TickRequest):
    actions = []

    # Gather all valid triggers with their resolved contexts, sorted by urgency
    candidates = []
    for trg_id in body.available_triggers:
        if trg_id in fired_triggers:
            continue

        trigger = get_ctx("trigger", trg_id)
        if not trigger:
            log.warning(f"Trigger {trg_id} not found in context store")
            continue

        merchant_id = trigger.get("merchant_id")
        if not merchant_id:
            log.warning(f"Trigger {trg_id} has no merchant_id")
            continue

        merchant = get_ctx("merchant", merchant_id)
        if not merchant:
            log.warning(f"Merchant {merchant_id} not found for trigger {trg_id}")
            continue

        category_slug = merchant.get("category_slug", "")
        category = get_ctx("category", category_slug)
        if not category:
            log.warning(f"Category {category_slug} not found for merchant {merchant_id}")
            continue

        customer_id = trigger.get("customer_id")
        customer = get_ctx("customer", customer_id) if customer_id else None

        conv_id = f"conv_{merchant_id}_{trg_id}"
        if conv_id in suppressed_convs:
            continue

        urgency = trigger.get("urgency", 0)
        candidates.append((urgency, trg_id, trigger, merchant_id, merchant, category, customer_id, customer, conv_id))

    # Sort by urgency descending — process highest urgency first
    candidates.sort(key=lambda x: x[0], reverse=True)

    # Process all triggers in this tick batch (Judge will batch them to avoid 429s)
    for urgency, trg_id, trigger, merchant_id, merchant, category, customer_id, customer, conv_id in candidates:
        try:
            result = compose(category, merchant, trigger, customer)
        except Exception as e:
            log.error(f"Compose failed for {trg_id}: {e}")
            continue

        send_as = result.get("send_as", "vera")
        if customer_id and trigger.get("scope") == "customer":
            send_as = "merchant_on_behalf"

        action = {
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": send_as,
            "trigger_id": trg_id,
            "template_name": result.get("template_name", f"vera_{trigger.get('kind', 'generic')}_v1"),
            "template_params": result.get("template_params", []),
            "body": result.get("body", ""),
            "cta": result.get("cta", "open_ended"),
            "suppression_key": result.get("suppression_key", trigger.get("suppression_key", "")),
            "rationale": result.get("rationale", ""),
        }

        actions.append(action)

        conversations.setdefault(conv_id, []).append({
            "from": "vera",
            "body": action["body"],
            "ts": body.now,
        })
        conv_meta[conv_id] = {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": trg_id,
        }
        fired_triggers.add(trg_id)

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    conv_id = body.conversation_id

    # Record the incoming message
    conversations.setdefault(conv_id, []).append({
        "from": body.from_role,
        "body": body.message,
        "ts": body.received_at,
    })

    # Get conversation metadata
    meta = conv_meta.get(conv_id, {})
    merchant_id = body.merchant_id or meta.get("merchant_id", "")
    customer_id = body.customer_id or meta.get("customer_id")
    trigger_id = meta.get("trigger_id", "")

    # Load contexts
    merchant = get_ctx("merchant", merchant_id) or {}
    category_slug = merchant.get("category_slug", "")
    category = get_ctx("category", category_slug) or {}
    trigger = get_ctx("trigger", trigger_id) or {}
    customer = get_ctx("customer", customer_id) if customer_id else None

    # Get conversation history
    history = conversations.get(conv_id, [])

    # Count auto-replies in this conversation
    auto_reply_patterns = [
        "thank you for contacting",
        "our team will respond shortly",
        "automated assistant",
        "we will get back to you",
        "thanks for reaching out",
        "your message has been received",
    ]
    msg_lower = body.message.lower()
    is_auto_reply = any(p in msg_lower for p in auto_reply_patterns)

    # Count consecutive auto-replies
    auto_reply_count = 0
    if is_auto_reply:
        for turn in reversed(history):
            if turn["from"] != "vera" and any(p in turn["body"].lower() for p in auto_reply_patterns):
                auto_reply_count += 1
            elif turn["from"] == "vera":
                continue
            else:
                break

    # Hard-code auto-reply escalation for reliability
    if is_auto_reply and auto_reply_count >= 2:
        suppressed_convs.add(conv_id)
        return {
            "action": "end",
            "rationale": f"Auto-reply detected {auto_reply_count}x consecutively. No real engagement signal; closing conversation."
        }
    elif is_auto_reply and auto_reply_count >= 1:
        return {
            "action": "wait",
            "wait_seconds": 86400,
            "rationale": f"Same auto-reply {auto_reply_count}x in a row → owner not at phone. Wait 24h before retry."
        }
    elif is_auto_reply:
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Auto-reply detected. Owner likely not at phone. Waiting 4h for a human response."
        }

    # Hard-code hostility detection for reliability
    hostility_patterns = ["stop messaging", "not interested", "useless", "spam", "stop sending", "don't message", "block"]
    is_hostile = any(p in msg_lower for p in hostility_patterns)
    if is_hostile:
        suppressed_convs.add(conv_id)
        return {
            "action": "end",
            "rationale": "Merchant explicitly opted out or expressed frustration. Closing conversation; suppressing future messages."
        }

    # Use LLM for nuanced reply composition
    try:
        result = compose_reply(history, body.message, category, merchant, trigger, customer)
    except Exception as e:
        log.error(f"Reply compose failed: {e}")
        result = {
            "action": "send",
            "body": "Noted — let me look into that for you.",
            "cta": "open_ended",
            "rationale": "Fallback reply due to processing error.",
        }

    action = result.get("action", "send")

    # If bot wants to send, record it and check for repetition
    if action == "send":
        new_body = result.get("body", "")

        # Anti-repetition check
        prev_bodies = [t["body"] for t in history if t["from"] == "vera"]
        if new_body in prev_bodies:
            # LLM repeated itself — try a brief variation
            new_body = new_body + " Let me know if you have any other questions."

        conversations.setdefault(conv_id, []).append({
            "from": "vera",
            "body": new_body,
            "ts": datetime.now(timezone.utc).isoformat() + "Z",
        })

        return {
            "action": "send",
            "body": new_body,
            "cta": result.get("cta", "open_ended"),
            "rationale": result.get("rationale", ""),
        }
    elif action == "wait":
        return {
            "action": "wait",
            "wait_seconds": result.get("wait_seconds", 3600),
            "rationale": result.get("rationale", "Backing off temporarily."),
        }
    else:  # end
        suppressed_convs.add(conv_id)
        return {
            "action": "end",
            "rationale": result.get("rationale", "Ending conversation."),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
