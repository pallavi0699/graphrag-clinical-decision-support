#!/usr/bin/env python3
# download_chapter06.py
import os
import json
import time
import requests
import certifi
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("ICD_CLIENT_ID")
CLIENT_SECRET = os.getenv("ICD_CLIENT_SECRET")

TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
API_BASE = "https://id.who.int"
RELEASE = "2025-01"

CHAPTER_06_ID = "334423054"   # ICD-11 Mental, behavioural or neurodevelopmental disorders


# ---- Fix SSL on macOS ----
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager
import ssl

class CertifiAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context(cafile=certifi.where())
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)

session = requests.Session()
session.mount("https://", CertifiAdapter())
session.mount("http://", CertifiAdapter())
# --------------------------


def get_token():
    data = {"grant_type": "client_credentials", "scope": "icdapi_access"}
    r = session.post(TOKEN_URL, data=data, auth=(CLIENT_ID, CLIENT_SECRET))
    r.raise_for_status()
    return r.json()["access_token"]


def fetch_entity(entity_id, token):
    """Fetch a single ICD entity by ID."""
    url = f"{API_BASE}/icd/entity/{entity_id}"
    params = {"releaseId": RELEASE}
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "API-Version": "v2",
        "Accept-Language": "en"
    }

    r = session.get(url, headers=headers, params=params)
    r.raise_for_status()
    return r.json()


def crawl_children(entity_id, token, collected=None):
    """
    Recursively fetches an ICD-11 entity and all its descendants.
    - entity_id: numeric ID or full URI
    - token: OAuth token
    - collected: dict of id -> entity
    """
    if collected is None:
        collected = {}

    # Normalize ID
    if entity_id.startswith("http"):
        entity_url = entity_id
        numeric_id = entity_id.split("/")[-1]
    else:
        numeric_id = entity_id
        entity_url = f"http://id.who.int/icd/entity/{entity_id}"

    # Skip if already fetched
    if numeric_id in collected:
        return collected

    print(f"Fetching entity {numeric_id} ...", flush=True)

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "API-Version": "v2",
        "Accept-Language": "en"
    }

    r = session.get(entity_url, headers=headers, timeout=60)
    r.raise_for_status()
    data = r.json()

    # Store the entity
    collected[numeric_id] = data

    # ---- FIX: children are STRINGS, not dicts ----
    raw_children = data.get("child", [])

    # Some entities use "child", some "childEntities"
    if not raw_children:
        raw_children = data.get("childEntities", [])

    # Normalize children (all should become numeric IDs)
    child_ids = []
    for ch in raw_children:
        if isinstance(ch, str):  
            # format: http://id.who.int/icd/entity/XXXX
            child_ids.append(ch.split("/")[-1])
        elif isinstance(ch, dict):  
            # older API variant
            if "id" in ch:
                child_ids.append(ch["id"].split("/")[-1])

    # Recurse into each child
    for cid in child_ids:
        crawl_children(cid, token, collected)

    return collected




if __name__ == "__main__":
    print("\nFetching ICD-11 Chapter 06 recursively...\n")

    token = get_token()

    all_entities = crawl_children(CHAPTER_06_ID, token)

    print(f"\nTotal entities fetched: {len(all_entities)}")

    # Save output
    out_file = "chapter06_entities.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_entities, f, ensure_ascii=False, indent=2)

    print(f"Saved to {out_file}\n")
