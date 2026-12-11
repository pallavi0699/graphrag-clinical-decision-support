from sentence_transformers import SentenceTransformer, util
from neo4j import GraphDatabase
import torch
import re


GENERIC_TERMS = [
    "distress",
    "impairment",
    "symptoms",
    "functioning",
    "behaviour",
    "behavior",
    "emotional disturbance",
    "clinical features",
    "distressing symptoms",
    "their consequences",
    "several months",
    "occupational or academic impairment",
    "social impairment",
]

NEGATION_PATTERNS = [
    "no ",
    "denied ",
    "denies ",
    "without ",
    "no evidence of ",
    "no history of ",
    "not attributable to ",
    "absence of ",
]

LOW_VALUE_PHRASES = {
    "in preschool",
    "since toddlerhood",
    "daniel r",
    "lukas schneider",
    "a 20-year-old university student",
    "a 5-year-old boy",
    "or neurological illness",
    "substance misuse",
}

ASD_HINTS = [
    "eye contact",
    "responded to his name",
    "responded to her name",
    "echolalia",
    "echoed dialogue",
    "lining up",
    "routines",
    "social play",
    "peer interaction",
    "imaginative play",
]

PSYCHOSIS_HINTS = [
    "hearing voices",
    "voices commenting",
    "arguing about him",
    "hidden messages",
    "surveillance",
    "blunted affect",
    "tangential",
    "withdrawal",
    "bizarre behavior",
]

MANIA_HINTS = [
    "grandiose",
    "decreased need for sleep",
    "sleeping only",
    "pressured speech",
    "flight of ideas",
    "expansive mood",
    "irritable",
]

DEPRESSION_HINTS = [
    "persistent sadness",
    "loss of interest",
    "worthlessness",
    "fatigue",
    "weight loss",
    "early morning awakening",
    "impaired concentration",
]


class EvidenceMatcher:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")

        self.symptoms = []
        self.criteria = []

        self.symptom_embeddings = None
        self.criterion_embeddings = None

        self.load_nodes()

    def load_nodes(self):
        with self.driver.session() as session:
            symptom_rows = session.run("MATCH (s:Symptom) RETURN s.name AS name")
            criterion_rows = session.run("MATCH (c:Criterion) RETURN c.text AS text")

            self.symptoms = [
                r["name"] for r in symptom_rows
                if r["name"] and not self._is_generic(r["name"])
            ]

            self.criteria = [
                r["text"] for r in criterion_rows
                if r["text"] and not self._is_generic(r["text"])
            ]

        self.symptom_embeddings = self.model.encode(
            self.symptoms,
            convert_to_tensor=True,
            show_progress_bar=False
        )

        self.criterion_embeddings = self.model.encode(
            self.criteria,
            convert_to_tensor=True,
            show_progress_bar=False
        )

    def _is_generic(self, text: str) -> bool:
        t = text.lower().strip()
        return any(term in t for term in GENERIC_TERMS)

    def _is_negated(self, text: str) -> bool:
        t = text.lower().strip()
        return any(pattern in t for pattern in NEGATION_PATTERNS)

    def _is_low_value_phrase(self, text: str) -> bool:
        t = text.lower().strip()
        if t in LOW_VALUE_PHRASES:
            return True
        if len(t) < 10:
            return True
        if len(t.split()) <= 2:
            return True
        return False

    def _split_case_into_phrases(self, case_text: str):
        text = re.sub(r"\s+", " ", case_text.strip())
        parts = re.split(r"[.;\n]", text)

        phrases = []
        for part in parts:
            chunk = part.strip()
            if len(chunk) < 8:
                continue

            subparts = re.split(r",|\band\b|\bbut\b|\bwhile\b", chunk, flags=re.IGNORECASE)
            for s in subparts:
                s = s.strip()
                if len(s) >= 8 and not self._is_low_value_phrase(s):
                    phrases.append(s)

        seen = set()
        cleaned = []
        for p in phrases:
            key = p.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(p)

        return cleaned

    def _keyword_overlap(self, phrase: str, candidate: str) -> float:
        phrase_tokens = set(re.findall(r"[a-z]+", phrase.lower()))
        cand_tokens = set(re.findall(r"[a-z]+", candidate.lower()))

        stop = {
            "the", "a", "an", "of", "and", "or", "to", "with", "in", "for",
            "is", "are", "was", "were", "by", "that", "this", "it", "on",
            "his", "her", "their", "he", "she"
        }

        phrase_tokens = {t for t in phrase_tokens if len(t) > 2 and t not in stop}
        cand_tokens = {t for t in cand_tokens if len(t) > 2 and t not in stop}

        if not phrase_tokens or not cand_tokens:
            return 0.0

        overlap = phrase_tokens.intersection(cand_tokens)
        return len(overlap) / max(1, min(len(phrase_tokens), len(cand_tokens)))

    def _boost_for_domain_hint(self, phrase: str, candidate: str) -> float:
        p = phrase.lower()
        c = candidate.lower()

        boost = 0.0

        if any(h in p for h in ASD_HINTS):
            if any(term in c for term in [
                "social", "communication", "eye contact", "echolalia",
                "restricted", "repetitive", "routine", "peer", "autism"
            ]):
                boost += 0.06
            if any(term in c for term in [
                "stuttering", "academic", "written expression", "intellectual development"
            ]):
                boost -= 0.08

        if any(h in p for h in PSYCHOSIS_HINTS):
            if any(term in c for term in [
                "hallucination", "delusion", "psychotic", "blunted affect",
                "flat affect", "withdrawal", "schizophrenia", "parano"
            ]):
                boost += 0.06
            if any(term in c for term in [
                "substance", "intoxication", "coma", "neurological", "mood episodes"
            ]):
                boost -= 0.10

        if any(h in p for h in MANIA_HINTS):
            if any(term in c for term in [
                "grandiosity", "elevated", "expansive", "pressured speech",
                "flight of ideas", "decreased need for sleep", "mania"
            ]):
                boost += 0.06

        if any(h in p for h in DEPRESSION_HINTS):
            if any(term in c for term in [
                "depressed mood", "anhedonia", "worthlessness",
                "fatigue", "appetite", "weight loss", "depressive"
            ]):
                boost += 0.06

        return boost

    def _semantic_match(self, phrases, nodes, node_embeddings, threshold=0.72, max_matches_per_phrase=2):
        matched = []
        seen = set()

        for phrase in phrases:
            if self._is_negated(phrase):
                continue
            if self._is_low_value_phrase(phrase):
                continue

            phrase_emb = self.model.encode(phrase, convert_to_tensor=True)
            similarities = util.cos_sim(phrase_emb, node_embeddings)[0]

            top_indices = similarities.argsort(descending=True)[:12]

            rescored = []
            for idx in top_indices:
                idx = int(idx)
                candidate = nodes[idx]
                base_score = float(similarities[idx])
                overlap = self._keyword_overlap(phrase, candidate)
                hint_boost = self._boost_for_domain_hint(phrase, candidate)

                final_score = base_score + (overlap * 0.20) + hint_boost

                # hard precision filters
                if overlap == 0 and base_score < (threshold + 0.03):
                    continue

                if final_score >= threshold:
                    rescored.append((candidate, final_score))

            rescored.sort(key=lambda x: x[1], reverse=True)

            for text, score in rescored[:max_matches_per_phrase]:
                key = text.lower()
                if key not in seen:
                    seen.add(key)
                    matched.append({
                        "text": text,
                        "score": round(score, 4),
                        "source_phrase": phrase
                    })

        return matched

    def match_evidence(self, case_text):
        phrases = self._split_case_into_phrases(case_text)

        matched_symptoms = self._semantic_match(
            phrases=phrases,
            nodes=self.symptoms,
            node_embeddings=self.symptom_embeddings,
            threshold=0.76,
            max_matches_per_phrase=2
        )

        matched_criteria = self._semantic_match(
            phrases=phrases,
            nodes=self.criteria,
            node_embeddings=self.criterion_embeddings,
            threshold=0.80,
            max_matches_per_phrase=1
        )

        return {
            "phrases": phrases,
            "symptoms": matched_symptoms,
            "criteria": matched_criteria
        }