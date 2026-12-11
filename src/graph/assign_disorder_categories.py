import requests
from neo4j import GraphDatabase
import time

# ==========================
# CONFIG
# ==========================

from src.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASS

LM_SERVER = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "qwen2.5-14b-instruct-uncensored"

CATEGORIES = [
    "Psychotic",
    "Mood",
    "Neurodevelopmental",
    "Substance",
    "Sleep",
    "Personality",
    "Neurocognitive"
]

# ==========================
# LLM CALL
# ==========================

def classify_with_llm(disorder_name):

    prompt = f"""
You are a psychiatric diagnostic classifier.

Assign the following mental disorder to ONE of these categories:

{CATEGORIES}

Respond ONLY with the category name.

Disorder:
{disorder_name}
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 20
    }

    try:
        r = requests.post(LM_SERVER, json=payload)
        r.raise_for_status()
        response = r.json()["choices"][0]["message"]["content"].strip()

        for cat in CATEGORIES:
            if cat.lower() in response.lower():
                return cat

    except Exception as e:
        print("LLM error:", e)

    return None


# ==========================
# MAIN
# ==========================

def main():

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASS)
    )

    with driver.session() as session:

        # Get disorders without category
        result = session.run("""
            MATCH (d:Disorder)
            WHERE NOT (d)-[:BELONGS_TO]->(:DisorderCategory)
            RETURN d.title AS title
        """)

        disorders = [record["title"] for record in result]

        print(f"Found {len(disorders)} uncategorized disorders")

        for i, disorder in enumerate(disorders):

            print(f"[{i+1}/{len(disorders)}] Classifying: {disorder}")

            category = classify_with_llm(disorder)

            if not category:
                print("  → Could not classify")
                continue

            session.run("""
                MATCH (d:Disorder {title:$title})
                MATCH (c:DisorderCategory {name:$category})
                MERGE (d)-[:BELONGS_TO]->(c)
            """, title=disorder, category=category)

            print(f"  → Assigned to {category}")

            time.sleep(0.2)  # prevent overload

    driver.close()
    print("Done.")


if __name__ == "__main__":
    main()
