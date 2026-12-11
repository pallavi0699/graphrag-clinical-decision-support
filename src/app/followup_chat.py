import requests
from typing import Dict, List


LM_SERVER = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "qwen2.5-14b-instruct-uncensored"


def build_disorder_context(result: Dict, case_text: str) -> Dict:
    ranked = result.get("ranked", []) or []
    top_disorder = ranked[0]["disorder"] if ranked else "Unknown disorder"

    return {
        "case_text": case_text or "",
        "disorder": top_disorder,
        "ranked": ranked,
        "drugs": result.get("drugs", []) or [],
        "treatments": result.get("treatments", []) or [],
        "reasoning": result.get("reasoning", "") or ""
    }


def _format_ranked(ranked: List[Dict]) -> str:
    if not ranked:
        return "No ranked diagnoses available."
    lines = []
    for item in ranked:
        disorder = item.get("disorder", "Unknown")
        confidence = item.get("confidence", "N/A")
        lines.append(f"- {disorder} (confidence: {confidence})")
    return "\n".join(lines)


def _format_list(items: List[str], label_if_empty: str) -> str:
    if not items:
        return label_if_empty
    return "\n".join([f"- {item}" for item in items])


def answer_followup_question(question: str, context: Dict) -> str:
    question = (question or "").strip()
    if not question:
        return "Please enter a follow-up question."

    disorder = context.get("disorder", "Unknown disorder")
    case_text = context.get("case_text", "")
    ranked = context.get("ranked", [])
    reasoning = context.get("reasoning", "")
    drugs = context.get("drugs", [])
    treatments = context.get("treatments", [])

    system_prompt = """
You are a helpful clinical decision-support assistant for a demo application.

Your job:
- Answer follow-up questions about the case and likely disorder.
- Use the provided context only.
- Be clear, structured, and concise.
- If the diagnosis ranking seems inconsistent with the reasoning, acknowledge that clearly.
- Do not invent medications or treatments that are not in the provided context.
- If the context is insufficient, say so honestly.
- Do not claim medical certainty.
- End with a brief safety note when the question is about risk, self-harm, or severity.

Important:
This is a prototype clinical support demo, not a real diagnostic authority.
"""

    user_prompt = f"""
Clinical case:
{case_text}

Top predicted disorder:
{disorder}

Top ranked diagnoses:
{_format_ranked(ranked)}

Suggested medications from graph:
{_format_list(drugs, "No medication suggestions available.")}

Suggested treatments from graph:
{_format_list(treatments, "No treatment suggestions available.")}

Existing clinical reasoning:
{reasoning if reasoning else "No reasoning available."}

User follow-up question:
{question}

Instructions for your answer:
- If the reasoning suggests a different diagnosis than the ranked top disorder, mention that discrepancy.
- Prefer the reasoning narrative when it is more clinically coherent than the ranking.
- Keep the answer practical and easy to read.
- Use bullet points when useful.
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ],
        "temperature": 0.3,
        "max_tokens": 500
    }

    try:
        response = requests.post(LM_SERVER, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return (
            "I could not generate an LLM follow-up response right now.\n\n"
            f"Error: {str(e)}"
        )