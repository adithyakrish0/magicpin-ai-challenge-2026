# Vera Message Engine - magicpin AI Challenge

## Approach & Architecture
This is a deterministic message composition engine built with FastAPI. It maintains in-memory state for merchants, customers, and categories, ensuring idempotent context updates and fast response times. 

## Model Choice & Tradeoffs
Initially, the composition engine was built using Google's `gemini-2.5-flash` to leverage its strong JSON formatting. However, due to strict daily quota limits (20 requests/day) on the free tier, the system was bottlenecking during concurrent `/v1/tick` evaluations. 

**The Pivot:** I migrated the core LLM provider to **Groq** using `llama-3.3-70b-versatile`. 
* **Tradeoff:** While Llama requires slightly more explicit prompting to guarantee JSON compliance compared to Gemini, Groq's open-weight inference speed completely eliminated the rate-limiting bottlenecks and ensures the engine comfortably beats the 30-second maximum response timeout.

## Edge Cases Handled natively (No LLM calls required):
* Auto-reply loop detection and escalation.
* Hostile/Opt-out customer suppression.
* Intent transitions (Qualifying -> Action).
