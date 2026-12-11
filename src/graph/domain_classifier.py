import csv
import requests
from neo4j import GraphDatabase

# -----------------------------
# CONFIG
# -----------------------------
from src.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASS

LM_SERVER = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "qwen2.5-14b-instruct-uncensored"

DOMAINS = [
    "Psychotic Disorders",
    "Mood Disorders",
    "Anxiety Disorders",
    "Substance-Related Disorders",
    "Neurodevelopmental Disorders",
    "Personality Disorders",
    "Eating Disorders",
    "Trauma-Related Disorders",
    "Obsessive-Compulsive Disorders",
    "Somatic/Dissociative Disorders"
]

# -----------------------------
# CONNECT TO NEO4J
# -----------------------------
driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASS)
)

def fetch_disorders():
    with driver.session() as session:
        result = session.run("""
            MATCH (d:Disorder)
            RETURN d.id AS id, d.title AS title
        """)
        return list(result)

# -----------------------------
# LLM CLASSIFICATION
# -----------------------------
def classify_domain(title):
    prompt = f"""
You are a psychiatric ontology classifier.

Classify the following disorder into EXACTLY ONE of these domains:

{DOMAINS}

Rules:
- Return ONLY one domain name.
- Do NOT explain.
- Do NOT add extra text.
- Output must exactly match one domain from the list.

Disorder: {title}
"""

    response = requests.post(
        LM_SERVER,
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0
        }
    )

    result = response.json()
    output = result["choices"][0]["message"]["content"].strip()

    # Safety normalization
    for domain in DOMAINS:
        if domain.lower() in output.lower():
            return domain

    return "Unclassified"

# -----------------------------
# MAIN PIPELINE
# -----------------------------
disorders = fetch_disorders()

with open("domain_assignments.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "title", "domain"])

    for record in disorders:
        disorder_id = record["id"]
        title = record["title"]

        try:
            domain = classify_domain(title)
        except Exception as e:
            print("Error:", title, e)
            domain = "Unclassified"

        print(f"{title} → {domain}")
        writer.writerow([disorder_id, title, domain])

print("Domain classification complete.")
