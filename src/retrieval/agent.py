import requests
from src.retrieval.evidence_matcher import EvidenceMatcher


class ClinicalAgent:
    def __init__(self, kg, uri, user, password):
        self.kg = kg
        self.matcher = EvidenceMatcher(uri, user, password)

        self.LM_SERVER = "http://localhost:1234/v1/chat/completions"
        self.MODEL = "qwen2.5-14b-instruct-uncensored"

    def generate_reasoning(self, case_text, diagnosis):
        prompt = f"""
You are a clinical reasoning assistant.

Patient case:
{case_text}

Retrieved top diagnosis:
{diagnosis}

Tasks:
1. Evaluate whether the retrieved diagnosis is supported by the case.
2. If not, say so clearly.
3. Name the more clinically coherent diagnosis if strongly suggested.
4. Explain briefly using the case facts only.
"""
        payload = {
            "model": self.MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2
        }

        try:
            r = requests.post(self.LM_SERVER, json=payload, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:
            return "Clinical reasoning unavailable."

    def run_pipeline(self, case_text):
        evidence = self.matcher.match_evidence(case_text)

        ranked = self.kg.score_disorders(
            matched_symptoms=evidence["symptoms"],
            matched_criteria=evidence["criteria"],
            case_text=case_text
        )

        if not ranked:
            return None

        best = ranked[0]["disorder"]
        drugs = self.kg.get_drugs(best)
        treatments = self.kg.get_treatments(best)
        reasoning = self.generate_reasoning(case_text, best)

        return {
            "ranked": ranked[:3],
            "drugs": drugs,
            "treatments": treatments,
            "reasoning": reasoning,
            "symptoms": evidence["symptoms"],
            "criteria": evidence["criteria"],
            "phrases": evidence["phrases"],
            "best_evidence": ranked[0].get("evidence", {})
        }