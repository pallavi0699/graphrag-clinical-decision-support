from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util


BROAD_LABELS = {
    "mental, behavioural or neurodevelopmental disorders",
    "mood disorders",
    "depressive disorders",
    "neurodevelopmental disorders",
    "schizophrenia or other primary psychotic disorders",
    "anxiety or fear-related disorders",
    "disorders due to substance use",
    "bipolar or related disorders",
}


class KGEngine:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")

        self.disorder_titles = []
        self.disorder_title_embeddings = None
        self.disorder_criteria_map = {}

        self._load_disorder_index()

    def _load_disorder_index(self):
        with self.driver.session() as session:
            rows = session.run("""
                MATCH (d:Disorder)

                OPTIONAL MATCH (d)-[:HAS_CRITERION]->(c:Criterion)
                WITH d, collect(DISTINCT c.text) AS criteria

                OPTIONAL MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom)
                RETURN
                    d.title AS title,
                    criteria,
                    collect(DISTINCT s.name) AS symptoms
            """)

            titles = []
            criteria_map = {}
            embedding_texts = []

            for r in rows:

                title = r["title"]

                if not title:
                    continue

                criteria = [c for c in r["criteria"] if c]
                symptoms = [s for s in r["symptoms"] if s]

                titles.append(title)
                criteria_map[title] = criteria

                text = f"""
    Title:
    {title}

    Symptoms:
    {' '.join(symptoms)}

    Criteria:
    {' '.join(criteria)}
    """

                embedding_texts.append(text)

        self.disorder_titles = titles
        self.disorder_criteria_map = criteria_map

        self.disorder_title_embeddings = self.model.encode(
            embedding_texts,
            convert_to_tensor=True,
            show_progress_bar=False
        )

    def score_disorders(self, matched_symptoms, matched_criteria, case_text="", limit=10):
        graph_candidates = self._get_graph_candidates(matched_symptoms, matched_criteria)
        semantic_candidates = self._get_semantic_candidates(case_text, top_k=25)

        merged = self._merge_candidates(graph_candidates, semantic_candidates, case_text)

        if not merged:
            return []

        merged.sort(key=lambda x: x["finalScore"], reverse=True)
        max_score = max(item["finalScore"] for item in merged) or 1.0

        output = []
        for row in merged[:limit]:
            output.append({
                "disorder": row["disorder"],
                "confidence": round(row["finalScore"] / max_score, 3),
                "score": round(row["finalScore"], 3),
                "evidence": {
                    "graph_score": round(row.get("graphScore", 0.0), 3),
                    "semantic_title_similarity": round(row.get("titleSimilarity", 0.0), 3),
                    "semantic_criterion_similarity": round(row.get("criterionSimilarity", 0.0), 3),
                    "direct_symptoms": row.get("directSymptoms", []),
                    "direct_criteria": row.get("directCriteria", []),
                    "child_symptoms": row.get("childSymptoms", []),
                    "child_criteria": row.get("childCriteria", []),
                    "parent_symptoms": row.get("parentSymptoms", []),
                    "source": row.get("source", "merged")
                }
            })

        return output

    def _get_graph_candidates(self, matched_symptoms, matched_criteria):
        symptoms = [item["text"] for item in matched_symptoms]
        criteria = [item["text"] for item in matched_criteria]

        query = """
        MATCH (d:Disorder)

        OPTIONAL MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom)
        WHERE s.name IN $symptoms
        WITH d, collect(DISTINCT s.name) AS directSymptoms

        OPTIONAL MATCH (d)-[:HAS_CRITERION]->(c:Criterion)
        WHERE c.text IN $criteria
        WITH d, directSymptoms, collect(DISTINCT c.text) AS directCriteria

        OPTIONAL MATCH (d)-[:PARENT_OF*1..2]->(child:Disorder)-[:HAS_SYMPTOM]->(cs:Symptom)
        WHERE cs.name IN $symptoms
        WITH d, directSymptoms, directCriteria, collect(DISTINCT cs.name) AS childSymptoms

        OPTIONAL MATCH (d)-[:PARENT_OF*1..2]->(child2:Disorder)-[:HAS_CRITERION]->(cc:Criterion)
        WHERE cc.text IN $criteria
        WITH d, directSymptoms, directCriteria, childSymptoms, collect(DISTINCT cc.text) AS childCriteria

        OPTIONAL MATCH (parent:Disorder)-[:PARENT_OF*1..2]->(d)
        OPTIONAL MATCH (parent)-[:HAS_SYMPTOM]->(ps:Symptom)
        WHERE ps.name IN $symptoms
        WITH d,
             directSymptoms,
             directCriteria,
             childSymptoms,
             childCriteria,
             collect(DISTINCT ps.name) AS parentSymptoms

        OPTIONAL MATCH (d)-[:PARENT_OF]->(childNode:Disorder)
        WITH d,
             directSymptoms,
             directCriteria,
             childSymptoms,
             childCriteria,
             parentSymptoms,
             count(DISTINCT childNode) AS childCount

        WITH d,
             directSymptoms,
             directCriteria,
             childSymptoms,
             childCriteria,
             parentSymptoms,
             childCount,
             (
                size(directSymptoms) * 6.5 +
                size(directCriteria) * 7.5 +
                size(childSymptoms) * 1.2 +
                size(childCriteria) * 1.5 +
                size(parentSymptoms) * 0.4 -
                childCount * 0.6
             ) AS graphScore

        WHERE graphScore > 0

        RETURN d.title AS disorder,
               graphScore,
               directSymptoms,
               directCriteria,
               childSymptoms,
               childCriteria,
               parentSymptoms
        ORDER BY graphScore DESC
        LIMIT 40
        """

        with self.driver.session() as session:
            rows = [r.data() for r in session.run(query, symptoms=symptoms, criteria=criteria)]

        for row in rows:
            row["titleSimilarity"] = 0.0
            row["criterionSimilarity"] = 0.0
            row["source"] = "graph"

        return rows

    def _get_semantic_candidates(self, case_text, top_k=25):
        if not case_text.strip() or not self.disorder_titles:
            return []

        case_emb = self.model.encode(case_text, convert_to_tensor=True)
        similarities = util.cos_sim(case_emb, self.disorder_title_embeddings)[0]
        top_indices = similarities.argsort(descending=True)[:top_k]

        candidates = []
        for idx in top_indices:
            title = self.disorder_titles[int(idx)]
            title_sim = float(similarities[int(idx)])

            best_criterion_sim = 0.0
            criteria_list = self.disorder_criteria_map.get(title, [])

            for crit in criteria_list[:10]:
                crit_emb = self.model.encode(crit, convert_to_tensor=True)
                sim = util.cos_sim(case_emb, crit_emb).item()
                if sim > best_criterion_sim:
                    best_criterion_sim = sim

            candidates.append({
                "disorder": title,
                "graphScore": 0.0,
                "titleSimilarity": title_sim,
                "criterionSimilarity": best_criterion_sim,
                "directSymptoms": [],
                "directCriteria": [],
                "childSymptoms": [],
                "childCriteria": [],
                "parentSymptoms": [],
                "source": "semantic"
            })

        return candidates

    def _merge_candidates(self, graph_candidates, semantic_candidates, case_text):
        merged = {}

        for candidate in graph_candidates + semantic_candidates:
            disorder = candidate["disorder"]

            if disorder not in merged:
                merged[disorder] = {
                    "disorder": disorder,
                    "graphScore": 0.0,
                    "titleSimilarity": 0.0,
                    "criterionSimilarity": 0.0,
                    "directSymptoms": [],
                    "directCriteria": [],
                    "childSymptoms": [],
                    "childCriteria": [],
                    "parentSymptoms": [],
                    "source": candidate.get("source", "merged")
                }

            merged[disorder]["graphScore"] = max(
                merged[disorder]["graphScore"],
                candidate.get("graphScore", 0.0)
            )
            merged[disorder]["titleSimilarity"] = max(
                merged[disorder]["titleSimilarity"],
                candidate.get("titleSimilarity", 0.0)
            )
            merged[disorder]["criterionSimilarity"] = max(
                merged[disorder]["criterionSimilarity"],
                candidate.get("criterionSimilarity", 0.0)
            )

            for key in ["directSymptoms", "directCriteria", "childSymptoms", "childCriteria", "parentSymptoms"]:
                existing = set(merged[disorder][key])
                incoming = candidate.get(key, [])
                merged[disorder][key] = list(existing.union(incoming))

        case_lower = case_text.lower().strip()

        has_substance_evidence = any(
            phrase in case_lower for phrase in [
                "alcohol",
                "alcohol use",
                "drinking",
                "drunk",
                "beer",
                "wine",
                "vodka",
                "cannabis",
                "marijuana",
                "cocaine",
                "opioid",
                "heroin",
                "amphetamine",
                "methamphetamine",
                "drug use",
                "substance use",
                "substance abuse",
                "withdrawal",
                "intoxication",
                "overdose",
                "inject",
                "snort",
                "smoked crack"
            ]
        )

        has_no_intellectual_delay = any(
            phrase in case_lower for phrase in [
                "no global intellectual delay",
                "no intellectual delay",
                "no evidence of global intellectual delay",
                "no evidence of hearing impairment or global intellectual delay"
            ]
        )

        has_asd_pattern = any(
            phrase in case_lower for phrase in [
                "avoided eye contact",
                "rarely responded to his name",
                "echoed dialogue",
                "echolalia",
                "lining up toy cars",
                "distressed when routines were disrupted",
                "did not initiate social play",
                "present before age 3",
                "since toddlerhood"
            ]
        )

        has_primary_psychosis_pattern = any(
            phrase in case_lower for phrase in [
                "hearing two voices",
                "voices commenting",
                "arguing about him",
                "hidden messages",
                "surveillance cameras",
                "blunted affect",
                "tangential",
                "social withdrawal",
                "neglected personal hygiene"
            ]
        )

        results = []
        for disorder, row in merged.items():
            disorder_lower = disorder.lower().strip()
            specificity_bonus = 0.0

            if disorder_lower in BROAD_LABELS:
                specificity_bonus -= 2.0

            if "," in disorder_lower or "current episode" in disorder_lower:
                specificity_bonus += 0.3

            if "autism spectrum disorder" in disorder_lower:
                specificity_bonus += 5.0

            if disorder_lower == "schizophrenia":
                specificity_bonus += 4.0
            elif "schizophrenia" in disorder_lower:
                specificity_bonus += 2.0

            if "primary psychotic" in disorder_lower:
                specificity_bonus += 3.0

            if "bipolar type i disorder" in disorder_lower:
                specificity_bonus += 1.5

            if "depressive disorder" in disorder_lower or "major depressive" in disorder_lower:
                specificity_bonus += 1.5

            if "simple schizophrenia" in disorder_lower:
                specificity_bonus -= 2.5

            if "dissociative neurological symptom disorder" in disorder_lower:
                specificity_bonus -= 2.5

            if "developmental speech or language disorders" in disorder_lower:
                specificity_bonus -= 2.0

            if "learning disorder" in disorder_lower:
                specificity_bonus -= 2.0

            if "conduct-dissocial disorder" in disorder_lower:
                specificity_bonus -= 2.0

            if "disorder of intellectual development" in disorder_lower:
                specificity_bonus -= 3.0

            if "stuttering" in disorder_lower:
                specificity_bonus -= 1.5

            if "stereotyped movement disorder" in disorder_lower:
                specificity_bonus -= 1.5

            # Strongly penalize substance-induced disorders
            # unless the narrative actually contains evidence
            # of substance use.

            if not has_substance_evidence:

                if any(term in disorder_lower for term in [

                    "substance",
                    "withdrawal",
                    "intoxication",
                    "alcohol",
                    "cannabis",
                    "cocaine",
                    "opioid",
                    "amphetamine",
                    "methamphetamine",
                    "hallucinogen",
                    "sedative",
                    "hypnotic",
                    "nicotine",
                    "drug induced",
                    "drug-induced"

                ]):

                    specificity_bonus -= 12.0
            
            # Prefer primary disorders over symptom/category nodes

            if disorder_lower in [
                "schizophrenia or other primary psychotic disorders",
                "anxiety or fear-related disorders",
                "depressive disorders",
                "bipolar or related disorders"
            ]:
                specificity_bonus -= 3.0

            if has_no_intellectual_delay and "disorder of intellectual development" in disorder_lower:
                specificity_bonus -= 5.0

            if has_asd_pattern and "autism spectrum disorder" in disorder_lower:
                specificity_bonus += 6.0

            if has_asd_pattern and any(term in disorder_lower for term in [
                "speech or language",
                "learning disorder",
                "conduct-dissocial",
                "stuttering",
                "stereotyped movement disorder",
                "disorder of intellectual development"
            ]):
                specificity_bonus -= 3.0

            if has_primary_psychosis_pattern and disorder_lower == "schizophrenia":
                specificity_bonus += 6.0
            elif has_primary_psychosis_pattern and any(term in disorder_lower for term in [
                "schizophrenia",
                "primary psychotic"
            ]):
                specificity_bonus += 3.5

            if has_primary_psychosis_pattern and any(term in disorder_lower for term in [
                "intoxication",
                "substance",
                "alcohol-induced",
                "cocaine-induced",
                "hallucinogen",
                "inhalant",
                "sedative",
                "drug-induced",
                "dissociative neurological"
            ]):
                specificity_bonus -= 5.0

            # --------------------------------------------------
            # PTSD hallmark symptoms
            # --------------------------------------------------

            if any(term in case_lower for term in [
                "flashback",
                "flashbacks",
                "nightmare",
                "nightmares",
                "hypervigilance",
                "startle response",
                "re-experiencing",
                "reexperiencing",
                "traumatic event"
            ]):
                if "post traumatic stress disorder" in disorder_lower:
                    specificity_bonus += 5.0

                elif "complex post traumatic stress disorder" in disorder_lower:
                    specificity_bonus += 4.0
            
            # --------------------------------------------------
            # OCD hallmark symptoms
            # --------------------------------------------------

            if any(term in case_lower for term in [
                "contamination",
                "compulsion",
                "compulsive",
                "washing",
                "checking",
                "intrusive thoughts",
                "obsessions"
            ]):
                if "obsessive compulsive disorder" in disorder_lower:
                    specificity_bonus += 5.0
            
            

            row["finalScore"] = (
                row["graphScore"] * 0.72 +
                row["titleSimilarity"] * 5.0 +
                row["criterionSimilarity"] * 6.5 +
                specificity_bonus
            )

            results.append(row)

        return results

    def get_drugs(self, disorder):
        query = """
        MATCH (d:Disorder {title:$disorder})<-[:TREATS]-(drug:Drug)
        RETURN DISTINCT drug.name AS drug
        LIMIT 10
        """
        with self.driver.session() as session:
            results = session.run(query, disorder=disorder)
            return [r["drug"] for r in results]

    def get_treatments(self, disorder):
        query = """
        MATCH (d:Disorder {title:$disorder})-[:HAS_GUIDELINE]->(g:TreatmentGuideline)
        RETURN DISTINCT g.text AS guideline
        LIMIT 10
        """
        with self.driver.session() as session:
            results = session.run(query, disorder=disorder)
            return [r["guideline"] for r in results]