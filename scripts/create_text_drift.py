"""
scripts/create_text_drift.py
============================
Creates a drifted extractions file by replacing extracted_facts[*].text
with texts from a completely different domain (clinical/medical).

Original domain : fiscal/government documents (tax expenditure, budget reports)
Replacement domain : clinical trial abstracts and medical case notes

This produces a genuine semantic shift that the real embedding API will detect
as cosine drift > 0.15 against a baseline set on the original texts.

Usage:
    python scripts/create_text_drift.py

Output:
    outputs/week3/extractions_text_drifted.jsonl
"""

import json
import itertools
from pathlib import Path

SOURCE = Path("outputs/week3/extractions.jsonl")
DEST   = Path("outputs/week3/extractions_text_drifted.jsonl")

# Replacement texts — clinical/medical domain, clearly different from
# fiscal government documents. Cycled across all facts.
REPLACEMENT_TEXTS = [
    "Patient presented with acute myocardial infarction and was administered thrombolytic therapy within the 90-minute window.",
    "MRI findings revealed a 2.3 cm herniated nucleus pulposus at L4-L5 with moderate neural foraminal stenosis bilaterally.",
    "Randomised controlled trial of metformin versus placebo in type 2 diabetic patients over a 52-week follow-up period.",
    "Serum creatinine levels elevated at 2.1 mg/dL indicating stage 3 chronic kidney disease with concurrent hypertension.",
    "Post-operative recovery following laparoscopic cholecystectomy was uneventful; patient discharged after 24-hour observation.",
    "Electroencephalogram showed generalised spike-wave discharges consistent with idiopathic generalised epilepsy.",
    "Biopsy specimen revealed moderately differentiated adenocarcinoma with lymphovascular invasion and clear resection margins.",
    "Pulmonary function tests indicated FEV1/FVC ratio of 0.62 consistent with obstructive airway disease.",
    "Informed consent obtained for phase III oncology trial; ECOG performance status 1, no prior platinum-based chemotherapy.",
    "Neonatal screening identified elevated phenylalanine levels; dietary phenylalanine restriction initiated within 48 hours.",
    "Echocardiogram demonstrated ejection fraction of 35% with global hypokinesis and moderate mitral regurgitation.",
    "Neuropsychological assessment confirmed mild cognitive impairment with disproportionate episodic memory deficit.",
    "Liver biopsy consistent with non-alcoholic steatohepatitis; NAFLD activity score of 5 with bridging fibrosis.",
    "Genetic sequencing identified BRCA1 pathogenic variant c.5266dupC confirming hereditary breast-ovarian cancer syndrome.",
    "Haemoglobin A1c of 9.2% at baseline; after 6-month insulin optimisation, reduced to 7.1% with no hypoglycaemic events.",
    "CT pulmonary angiography confirmed bilateral pulmonary emboli; anticoagulation initiated with low-molecular-weight heparin.",
    "Fundoscopic examination revealed proliferative diabetic retinopathy with vitreous haemorrhage requiring urgent photocoagulation.",
    "Cerebrospinal fluid analysis showed elevated protein at 78 mg/dL and pleocytosis consistent with bacterial meningitis.",
    "Bone densitometry T-score of -2.8 at lumbar spine confirming osteoporosis; bisphosphonate therapy commenced.",
    "Allergy workup identified sensitisation to house dust mite and grass pollen; subcutaneous immunotherapy initiated.",
]


def main() -> None:
    records = []
    with SOURCE.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    replacement_cycle = itertools.cycle(REPLACEMENT_TEXTS)
    modified_facts = 0

    drifted = []
    for record in records:
        rec = dict(record)
        facts = rec.get("extracted_facts")
        if isinstance(facts, list):
            new_facts = []
            for fact in facts:
                f = dict(fact)
                f["text"] = next(replacement_cycle)
                new_facts.append(f)
                modified_facts += 1
            rec["extracted_facts"] = new_facts
        drifted.append(rec)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("w", encoding="utf-8") as fh:
        for rec in drifted:
            fh.write(json.dumps(rec) + "\n")

    print(f"Source : {SOURCE}  ({len(records)} records)")
    print(f"Output : {DEST}")
    print(f"Facts modified : {modified_facts}")
    print("Original domain : fiscal/government documents")
    print("New domain      : clinical/medical texts")
    print("Expected result : embedding drift FAIL when run against fiscal baseline")


if __name__ == "__main__":
    main()
