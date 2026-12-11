
"""
build_csv.py

Creates the evaluation CSV from the extracted
clinical narratives.

Pipeline

clinical_narratives/
        ↓
build_csv.py
        ↓
real_case_evaluation.csv
"""

from pathlib import Path
import pandas as pd

from src.real_case_pipeline.config import REAL_CASES_DIR


# ==========================================================
# Paths
# ==========================================================

NARRATIVE_FOLDER = REAL_CASES_DIR / "clinical_narratives"

OUTPUT_CSV = REAL_CASES_DIR / "real_case_evaluation.csv"


# ==========================================================
# Metadata
# ==========================================================

CASE_METADATA = {

    "10.1177_15346501221123568": {
        "domain": "Personality Disorders",
        "gold_diagnosis": "Borderline Personality Disorder",
        "acceptable_top3": "Complex Post-Traumatic Stress Disorder|Bipolar II Disorder|Histrionic Personality Disorder",
        "notes": "DBT case report (Jane). Published psychotherapy case."
    },

    "behavior-therapy-adults": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Recurrent Depressive Disorder",
        "notes": "Behavioral Activation psychotherapy case (Mark). Published psychotherapy case."
    },

    "bishop-lane-2003-psychodynamic-treatment-of-a-case-of-grief-superimposed-on-melancholia": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Prolonged Grief Disorder|Persistent Depressive Disorder|Generalized Anxiety Disorder",
        "notes": "Psychodynamic psychotherapy case (Peggy). Published psychotherapy case."
    },

    "cognitive-behavioral-therapy-adults": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Generalized Anxiety Disorder",
        "notes": "Behavioral Activation / CBT case report for adult depression."
    },

    "cognitive-therapy-adults": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder, Recurrent",
        "acceptable_top3": "Persistent Depressive Disorder|Generalized Anxiety Disorder|Social Anxiety Disorder",
        "notes": "CBT case report (Nancy). Published psychotherapy case."
    },

    "CRIPS2023-3430636": {
        "domain": "Anxiety Disorders",
        "gold_diagnosis": "Social Anxiety Disorder",
        "acceptable_top3": "Major Depressive Disorder|Substance Use Disorder|Avoidant Personality Disorder",
        "notes": "CBT case of Social Anxiety Disorder with comorbid depression and substance abuse."
    },

        "Depression and Anxiety - 2009 - Jiménez Chafey - Clinical case study  CBT for depression in a Puerto Rican adolescent  challenges": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Generalized Anxiety Disorder|Separation Anxiety Disorder|Attention-Deficit/Hyperactivity Disorder",
        "notes": "CBT case of a Puerto Rican adolescent with severe depression and suicidal ideation."
    },

    "interpersonal-psychotherapy-adolescent": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Generalized Anxiety Disorder",
        "notes": "Interpersonal Psychotherapy (IPT) adolescent depression case."
    },

    "Interpersonal Psychotherapy for Depressed Adolescents IPT-A A Case Illustration": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Generalized Anxiety Disorder",
        "notes": "Interpersonal Psychotherapy for Adolescents (IPT-A) case illustration."
    },

    "Journal of Medical Internet Research - A Cognitive Behavioral Therapy Chatbot for Young People With Depressive Symptoms": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Generalized Anxiety Disorder",
        "notes": "Clinical case demonstrating CBT chatbot intervention for depressive symptoms."
    },

    "journal.pone.0321078": {
        "domain": "Trauma- and Stressor-Related Disorders",
        "gold_diagnosis": "Post-Traumatic Stress Disorder",
        "acceptable_top3": "Acute Stress Disorder|Complex Post-Traumatic Stress Disorder|Major Depressive Disorder",
        "notes": "Published psychotherapy case report involving PTSD."
    },

    "sanpp-149-00100": {
        "domain": "Anxiety Disorders",
        "gold_diagnosis": "Generalized Anxiety Disorder",
        "acceptable_top3": "Major Depressive Disorder|Panic Disorder|Adjustment Disorder with Anxiety",
        "notes": "Published psychotherapy case report of CBT for generalized anxiety."
    },

        "PCSP_015_06_Case_Study": {
        "domain": "Obsessive-Compulsive and Related Disorders",
        "gold_diagnosis": "Obsessive-Compulsive Disorder",
        "acceptable_top3": "Generalized Anxiety Disorder|Obsessive-Compulsive Personality Disorder|Illness Anxiety Disorder",
        "notes": "Published PCSP psychotherapy case report of CBT/ERP for OCD."
    },

    "PCSP_018_03_Case_Study": {
        "domain": "Bipolar and Related Disorders",
        "gold_diagnosis": "Bipolar II Disorder",
        "acceptable_top3": "Major Depressive Disorder|Cyclothymic Disorder|Borderline Personality Disorder",
        "notes": "Published PCSP psychotherapy case report."
    },

    "PCSP_019_02_Case_Study": {
        "domain": "Trauma- and Stressor-Related Disorders",
        "gold_diagnosis": "Post-Traumatic Stress Disorder",
        "acceptable_top3": "Complex Post-Traumatic Stress Disorder|Major Depressive Disorder|Generalized Anxiety Disorder",
        "notes": "Published PCSP psychotherapy case report."
    },

    "PCSP_020_01_Case_Study": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Adjustment Disorder with Depressed Mood|Generalized Anxiety Disorder",
        "notes": "Published PCSP psychotherapy case report."
    },

    "PCSP_021_02_Case_Study": {
        "domain": "Anxiety Disorders",
        "gold_diagnosis": "Generalized Anxiety Disorder",
        "acceptable_top3": "Social Anxiety Disorder|Panic Disorder|Adjustment Disorder with Anxiety",
        "notes": "Published PCSP psychotherapy case report."
    },

    "PCSP_022_01_Case_Study": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Generalized Anxiety Disorder|Prolonged Grief Disorder",
        "notes": "Published PCSP psychotherapy case report."
    },

        "The_Case_of_Caroline": {
        "domain": "Eating Disorders",
        "gold_diagnosis": "Anorexia Nervosa",
        "acceptable_top3": "Avoidant/Restrictive Food Intake Disorder|Bulimia Nervosa|Body Dysmorphic Disorder",
        "notes": "Published psychotherapy case report."
    },

    "The_Case_of_Helen": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Generalized Anxiety Disorder|Adjustment Disorder with Depressed Mood",
        "notes": "Published psychotherapy case report."
    },

    "The_Case_of_Linda": {
        "domain": "Personality Disorders",
        "gold_diagnosis": "Borderline Personality Disorder",
        "acceptable_top3": "Complex Post-Traumatic Stress Disorder|Bipolar II Disorder|Histrionic Personality Disorder",
        "notes": "Published psychotherapy case report."
    },

    "The_Case_of_Maria": {
        "domain": "Anxiety Disorders",
        "gold_diagnosis": "Panic Disorder",
        "acceptable_top3": "Generalized Anxiety Disorder|Agoraphobia|Social Anxiety Disorder",
        "notes": "Published psychotherapy case report."
    },

    "The_Case_of_Ray": {
        "domain": "Substance Use Disorders",
        "gold_diagnosis": "Alcohol Use Disorder",
        "acceptable_top3": "Major Depressive Disorder|Generalized Anxiety Disorder|Cannabis Use Disorder",
        "notes": "Published psychotherapy case report."
    },

        "mindfulness-cognitive-therapy-adults": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Generalized Anxiety Disorder|Adjustment Disorder with Depressed Mood",
        "notes": "Mindfulness-Based Cognitive Therapy case report."
    },

    "ruladmin,+1-Lichtman+FINAL,+3-49+with+bookmarks,+Tourette's+Case+of+Hiro,+04-15-17": {
        "domain": "Neurodevelopmental Disorders",
        "gold_diagnosis": "Tourette Syndrome",
        "acceptable_top3": "Persistent (Chronic) Motor Tic Disorder|Obsessive-Compulsive Disorder|Attention-Deficit/Hyperactivity Disorder",
        "notes": "PCSP case report (Hiro) using behavioral treatment for Tourette Syndrome."
    },

    "ruladmin,+1-Tice,+revised-March+ref,+Case+of+Daniel,+03-22-19+": {
        "domain": "Trauma- and Stressor-Related Disorders",
        "gold_diagnosis": "Post-Traumatic Stress Disorder",
        "acceptable_top3": "Complex Post-Traumatic Stress Disorder|Major Depressive Disorder|Generalized Anxiety Disorder",
        "notes": "PCSP case report (Daniel)."
    },

    "ruladmin,+1.+TARGET,+GLASGOLD,+positive,+CaseofFelix,+10-23-09": {
        "domain": "Depressive Disorders",
        "gold_diagnosis": "Major Depressive Disorder",
        "acceptable_top3": "Persistent Depressive Disorder|Generalized Anxiety Disorder|Adjustment Disorder with Depressed Mood",
        "notes": "PCSP case report (Felix)."
    },

}




# ==========================================================
# Read Narrative
# ==========================================================

def read_text(path):

    with open(path, "r", encoding="utf-8") as f:

        return f.read().strip()


# ==========================================================
# Build DataFrame
# ==========================================================

def build_dataframe():

    rows = []

    narrative_files = sorted(
        NARRATIVE_FOLDER.glob("*.txt")
    )

    case_number = 1

    for file in narrative_files:

        # Ignore intermediate evidence files
        if file.stem.endswith("_evidence"):
            continue

        filename = file.stem

        metadata = CASE_METADATA.get(
            filename,
            {
                "domain": "UNKNOWN",
                "gold_diagnosis": "UNKNOWN",
                "acceptable_top3": "",
                "notes": "Needs manual annotation"
            }
        )

        row = {

            "case_id":
                f"RC{case_number:03d}",

            "domain":
                metadata["domain"],

            "case_text":
                read_text(file),

            "gold_diagnosis":
                metadata["gold_diagnosis"],

            "acceptable_top3":
                metadata["acceptable_top3"],

            "notes":
                metadata["notes"]

        }

        rows.append(row)

        case_number += 1

    return pd.DataFrame(rows)


# ==========================================================
# Main
# ==========================================================

def main():

    print("\nBuilding evaluation CSV...")

    df = build_dataframe()

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nSaved {len(df)} cases")

    print(f"\nCSV written to:\n{OUTPUT_CSV}")

    print("\nColumns:")

    print(df.columns.tolist())

    unknown = df[df["gold_diagnosis"] == "UNKNOWN"]

    if len(unknown):

        print(
            f"\nWARNING: {len(unknown)} case(s) still need manual diagnosis annotation."
        )

    else:

        print("\nAll cases successfully annotated.")


# ==========================================================
# Entry Point
# ==========================================================

if __name__ == "__main__":

    main()
