import re
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util

# =====================================================
# CONFIG
# =====================================================

from src.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASS

SIM_THRESHOLD = 0.75
MIN_FRAGMENT_LENGTH = 15

embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5")

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASS)
)

# =====================================================
# CRITERION FRAGMENTATION
# =====================================================

def split_criterion(text):
    # Split by punctuation and conjunctions
    fragments = re.split(r';|\.|\band\b|\bor\b', text)
    cleaned = []

    for f in fragments:
        f = f.strip()
        if len(f) > MIN_FRAGMENT_LENGTH:
            cleaned.append(f)

    return cleaned

# =====================================================
# MAIN ENRICHMENT
# =====================================================

def run():

    with driver.session() as session:

        # Load all symptom nodes
        symptom_result = session.run("""
            MATCH (s:Symptom)
            RETURN s.name AS name
        """)
        symptom_list = [r["name"] for r in symptom_result]
        symptom_embeddings = embed_model.encode(
            symptom_list,
            convert_to_tensor=True
        )

        # Load all disorder criteria
        disorder_result = session.run("""
            MATCH (d:Disorder)-[:HAS_CRITERION]->(c:Criterion)
            RETURN d.title AS title,
                   collect(c.text) AS criteria
        """)

        for record in disorder_result:

            disorder_title = record["title"]
            criteria_texts = record["criteria"]

            for criterion in criteria_texts:

                fragments = split_criterion(criterion)

                for frag in fragments:

                    frag_embedding = embed_model.encode(
                        frag,
                        convert_to_tensor=True
                    )

                    similarities = util.cos_sim(
                        frag_embedding,
                        symptom_embeddings
                    )[0]

                    best_idx = int(similarities.argmax())
                    best_score = float(similarities[best_idx])

                    if best_score > SIM_THRESHOLD:

                        symptom_name = symptom_list[best_idx]

                        session.run("""
                            MATCH (d:Disorder {title:$title})
                            MATCH (s:Symptom {name:$symptom})
                            MERGE (d)-[:HAS_SYMPTOM]->(s)
                        """, title=disorder_title, symptom=symptom_name)

                    else:
                        # Create new Symptom node
                        session.run("""
                            MATCH (d:Disorder {title:$title})
                            MERGE (s:Symptom {name:$frag})
                            MERGE (d)-[:HAS_SYMPTOM]->(s)
                        """, title=disorder_title, frag=frag)

            print("Processed:", disorder_title)

if __name__ == "__main__":
    run()