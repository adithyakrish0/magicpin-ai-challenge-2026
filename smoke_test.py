"""Quick smoke test for the compose pipeline."""
import urllib.request
import json

BASE = "http://localhost:8080"

def push(fname, scope, cid):
    with open(fname) as f:
        payload = json.load(f)
    body = json.dumps({
        "scope": scope,
        "context_id": cid,
        "version": 1,
        "payload": payload,
        "delivered_at": "2026-04-26T09:45:00Z"
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/context",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    accepted = resp.get("accepted", False)
    print(f"  {scope}/{cid}: accepted={accepted}")

print("=== Pushing contexts ===")
push("expanded/categories/dentists.json", "category", "dentists")
push("expanded/merchants/m_001_drmeera_dentist_delhi.json", "merchant", "m_001_drmeera_dentist_delhi")
push("expanded/triggers/trg_001_research_digest_dentists.json", "trigger", "trg_001_research_digest_dentists")

print("\n=== Testing tick (LLM compose) ===")
tick_body = json.dumps({
    "now": "2026-04-26T10:35:00Z",
    "available_triggers": ["trg_001_research_digest_dentists"]
}).encode()
req = urllib.request.Request(
    BASE + "/v1/tick",
    data=tick_body,
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
actions = resp.get("actions", [])
print(f"  Actions returned: {len(actions)}")
if actions:
    a = actions[0]
    print(f"\n  BODY:\n  {a.get('body', '')}")
    print(f"\n  CTA: {a.get('cta')}")
    print(f"  SEND_AS: {a.get('send_as')}")
    print(f"  RATIONALE: {a.get('rationale', '')}")
else:
    print("  No actions returned!")
