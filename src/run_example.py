"""Runs Check-Before-List on the synthetic stay. Without --model, scripted answers stand in for the generator
(offline, no GPU or data needed). Run from the repository root: python src/run_example.py [--model <HF id>]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check_before_list import check_before_list
from llm import LLM, EchoLLM

SCRIPTED = {   # key: text that occurs only in that prompt; value: the scripted model answer
    "report id R01": json.dumps({"recommendations": [
        {"finding": "6 mm right upper lobe nodule", "action": "CT chest", "modality": "CT", "body_region": "chest",
         "timeframe": "12 months", "certainty": "firm", "category": "imaging_followup",
         "evidence": "Follow-up chest CT in 12 months is recommended."},
        {"finding": "1.5 cm thyroid nodule", "action": "thyroid ultrasound", "modality": "US", "body_region": "neck",
         "timeframe": "not stated", "certainty": "firm", "category": "imaging_followup",
         "evidence": "Thyroid ultrasound is recommended for further evaluation of the thyroid nodule."},
        {"finding": "lumbar degenerative change", "action": "MRI lumbar spine", "modality": "MRI", "body_region": "spine",
         "timeframe": "not stated", "certainty": "conditional", "category": "imaging_followup",
         "evidence": "If back pain persists, consider MRI of the lumbar spine."}]}),
    "report id R02": json.dumps({"recommendations": [
        {"finding": "nonspecific bowel gas pattern", "action": "CT abdomen and pelvis", "modality": "CT",
         "body_region": "abdomen, pelvis", "timeframe": "not stated", "certainty": "firm", "category": "imaging_followup",
         "evidence": "Recommend CT abdomen and pelvis for further evaluation."}]}),
    "report id R03": json.dumps({"recommendations": []}),
    "Requested: CT chest | Timeframe": json.dumps({"decision": "firm", "evidence": "Follow-up chest CT in 12 months is recommended."}),
    # the agent answers "conditional", but its quote has no condition word: the guard changes it to firm
    "Requested: thyroid ultrasound | Timeframe": json.dumps({"decision": "conditional",
                                                             "evidence": "for further evaluation of the thyroid nodule"}),
    "Requested: MRI lumbar spine | Timeframe": json.dumps({"decision": "conditional", "evidence": "If back pain persists, consider MRI"}),
    "Requested: CT abdomen and pelvis | Timeframe": json.dumps({"decision": "firm", "evidence": "Recommend CT abdomen and pelvis"}),
    "Requested: CT abdomen and pelvis | for:": json.dumps({"done": "yes", "study": "R03", "evidence": "Acute appendicitis."}),
    "extract follow-up information": json.dumps({"planned_followup": [
        {"action": "Primary care follow-up", "reason": "post-discharge visit", "when": "1 week",
         "evidence": "Please follow up with your primary care physician in one week."}], "pending": []}),
    "Write only the hospital course": "The patient was admitted with abdominal pain and fever. CT showed acute "
                                      "appendicitis, which was treated, and the patient improved and was discharged home.",
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Hugging Face model id of the generator (omit for the offline demo)")
    a = ap.parse_args()
    stay = json.load(open("examples/synthetic_stay.json"))
    llm = LLM(a.model) if a.model else EchoLLM(SCRIPTED)
    out = check_before_list(llm, stay)
    print("DECISIONS")
    for d in out["decisions"]:
        print(f'  {d["action"]}: {d["conditionality"]}' + (" (guard: changed to firm)" if d["guard_changed_to_firm"] else "")
              + (f', candidate studies {d["candidate_studies"]}' if "candidate_studies" in d else "")
              + (f', performed: {d["performed"]}' if "performed" in d else "") + f' -> {"listed" if d["listed"] else "dropped"}')
    print("\nHOSPITAL COURSE:\n" + out["hospital_course"])
    print("\nFOLLOW-UP:\n" + "\n".join(out["followup"]))
