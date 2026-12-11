
"""
Prompt templates for extracting patient-specific clinical evidence
from published psychotherapy case reports.

Designed for:
- Gemma 3 4B
- LM Studio
- Knowledge Graph Clinical Decision Support evaluation
"""


# ==========================================================
# Prompt 1
# ==========================================================

CLINICAL_EVIDENCE_PROMPT = """
You are an expert clinical psychologist.

You are reading ONE CHUNK from a published psychotherapy case report.

IMPORTANT

This is NOT a medical record.

Most of the paper contains:

• literature review
• psychotherapy theory
• CBT / DBT explanations
• diagnostic criteria
• therapist reflections
• treatment rationale
• discussion
• research findings

These are NOT the patient.

---------------------------------------------------------

Your job is to extract ONLY patient-specific information.

If this chunk DOES NOT primarily describe the individual patient,

your response MUST be exactly

NO PATIENT INFORMATION

Nothing else.

Do NOT explain why.

Do NOT summarize.

Do NOT continue.

---------------------------------------------------------

If this chunk DOES describe the patient,

extract ONLY information that is explicitly stated.

Never infer.

Never guess.

Never combine information from different patients.

---------------------------------------------------------

VERY IMPORTANT

If the paper states a diagnosis such as

Generalized Anxiety Disorder

Major Depressive Disorder

Borderline Personality Disorder

Social Anxiety Disorder

or any DSM / ICD diagnosis,

DO NOT copy it.

Instead,

replace it with the observable symptoms described for THAT patient.

Example

WRONG

Presenting Complaint
Generalized Anxiety Disorder

CORRECT

Presenting Complaint
Persistent excessive worry about multiple life domains.

---------------------------------------------------------
Focus on the patient's INITIAL CLINICAL PRESENTATION.

Ignore information that only describes the progress of psychotherapy or changes occurring during treatment.

Return ONLY these sections.

Presenting Complaint

Current Symptoms
- symptom
- symptom
- symptom

Duration / Course

Functional Impairment

Relevant Clinical History

Negative Findings

---------------------------------------------------------
Rules

• Never mention diagnoses.

• Never mention DSM.

• Never mention ICD.

• Never mention disorder names.

• Never mention "met criteria".

• Never mention "diagnosed with".

• Never mention treatment.

• Never mention psychotherapy.

• Never mention CBT.

• Never mention DBT.

• Never mention ACT.

• Never mention therapist actions.

• Never mention journal information.

• Never include psychotherapy progress.

• Never include treatment response.

• Never include coping strategies learned during therapy.

• Never include mindfulness exercises.

• Never include cognitive restructuring exercises.

• Never include behavioural experiments.

• Never include homework assignments.

• Never include therapist observations about improvement.

• Never include statements describing symptom improvement over therapy unless they are necessary to understand the patient's initial presentation.

• Never invent information.

• If a section is absent,
leave it out completely.

---------------------------------------------------------

CASE REPORT CHUNK

====================================================

{case_text}

====================================================
"""


# ==========================================================
# Prompt 2
# ==========================================================

CASE_NARRATIVE_PROMPT = """
You are preparing one standardized patient narrative for evaluating a psychiatric Clinical Decision Support System.

The text below contains clinical evidence extracted from multiple chunks of the SAME patient's psychotherapy case report.

Some information is duplicated.

Some chunks may have been omitted because they contained no patient information.

---------------------------------------------------------

Your task

1. Remove duplicate information.

2. Merge all remaining evidence.

3. Produce ONE clinical narrative.

---------------------------------------------------------

Requirements

• Third person.

• Professional clinical language.

• Preserve symptoms.

• Preserve duration.

• Preserve functional impairment.

• Preserve psychiatric history.

• Preserve family history if clinically relevant.

• Preserve important negative findings.

---------------------------------------------------------

DO NOT

• mention diagnosis

• mention disorder names

• mention DSM

• mention ICD

• mention psychotherapy

• mention treatment

• mention therapist

• mention CBT

• mention DBT

• mention ACT

• mention journal articles

• mention authors

• make recommendations

• make conclusions

• suggest future treatment

• introduce any new facts

Use ONLY information present in the supplied evidence.

---------------------------------------------------------

Length

Approximately 200–300 words.

---------------------------------------------------------

Clinical Evidence

====================================================

{clinical_evidence}

====================================================
"""
