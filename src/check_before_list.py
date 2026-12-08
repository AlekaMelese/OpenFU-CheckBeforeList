"""Sample Check-Before-List pipeline (simplified for readability).

Steps (paper, Section 4):
  1. Report agent: one radiology report at a time -> candidate recommendations.
  2. Code keeps imaging follow-up candidates and merges those with the same modality and body regions
     (the candidate from the latest report represents the group).
  3. Conditionality agent: firm / conditional / condition met / resolved / not a recommendation, with a quote.
     Condition guard (code): a conditional answer whose quote has no condition word becomes firm.
     Firm and condition-met items are kept.
  4. Completion: code lists later studies with the same modality and an overlapping region. If there is none, the
     item stays open without a model call; otherwise the completion agent decides whether one of them was the
     requested study. Items answered as performed are dropped.
  5. Note agent: planned follow-up (added unless it names a modality and region already decided) and results the
     note places as pending at discharge.
  6. Culture rule (code): one line per culture group with no result reported by discharge.
  7. Code writes the Follow-up section; the writer agent writes only the hospital course.
Omitted here for brevity: report-sentence lookup for the quote, retries on invalid JSON, failure fallbacks,
the relevance step for culture groups and the hospital-course length budget."""
from __future__ import annotations

import json
import re
from pathlib import Path

from llm import fill, load_prompt, messages

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

# ---- condition guard (exact word list used in the paper) ----
COND_CUE = re.compile(r"\bif\b|consider|\bmay\b|\bcould\b|clinically indicated|as needed|optional|alternativ|\bcan\b|"
                      r"depend|risk|\bunless\b|persist|\bwould\b|\bmight\b|correlat", re.I)
COND_KEEP = {"firm", "condition_met"}

# ---- modality and body region (copied from the paper's code) ----
REGION = [("head", r"\b(stroke|neuro|head|brain|intracranial|cranial|sinus\w*|orbit\w*|maxillofacial|mandible|pituitary|IAC)\b"),
          ("neck", r"\b(neck|thyroid|carotid|parotid\w*|soft tissue neck|larynx|cervical lymph)\b"),
          ("chest", r"\b(thor|brachiocephalic|(?:upper|middle|lower) lobes?|lingula\w*|subpleural|chest|thora\w+|lungs?|"
                    r"pulmonary|CXR|ribs?|mediastin\w+|hil(?:ar|um)|pleura\w*|airway|PA and lateral|"
                    r"radiograph(?:s|ic)? of the chest|torso)\b"),
          ("cardiac", r"\b(cardiac|heart|echo\w*|coronary)\b"),
          ("breast", r"\b(breast|mammo\w*)\b"),
          ("abdomen", r"\b(colonograph\w*|upper GI|UGI|abd\w*|liver|hepat\w*|gallbladder|biliary|pancrea\w*|renal|kidneys?|"
                      r"adrenal\w*|spleen|splenic|MRCP|bowel|colon|enterograph\w*|RUQ|aort\w* aneurysm|AAA|torso|GU|CTU)\b"),
          ("pelvis", r"\b(pelvi\w*|ovar\w*|uter\w*|adnex\w*|bladder|prostat\w*|scrot\w*|testic\w*|endometri\w*|OB|TV|torso)\b"),
          ("spine", r"\b(lumbar|spine|spinal|vertebra\w*|[CTL]-?SPINE|lumbo\w*|sacr\w*|disc)\b"),
          ("upper_ext", r"\b(shoulder|humer\w*|elbow|forearm|wrist|hand|fingers?|upper ext\w*|UP EXT|clavicle)\b"),
          ("lower_ext", r"\b(hip|femur|knee|tib\w*|fib\w*|ankle|foot|toes?|lower ext\w*|LOW EXT|LE veins|patella)\b")]
REGION = [(n, re.compile(p, re.I)) for n, p in REGION]
AGENT_MOD = {"CT": "CT", "MRI": "MRI", "MR": "MRI", "US": "US", "XR": "XR", "PET": "PET"}
MODS = [("CT", re.compile(r"\b(CTA?|CTU|computed tomograph\w*|cross[- ]sectional imaging)\b", re.I)),
        ("MRI", re.compile(r"\b(MRI?|MRA|MRCP|magnetic resonance|MR (?:enterography|angiogra\w+))\b")),
        ("US", re.compile(r"\b((?i:ultrasound\w*|sonograph\w*|duplex|doppler)|US|U\.S\.)")),
        ("PET", re.compile(r"\bPET\b")),
        ("XR", re.compile(r"\b(radiograph\w*|x-?rays?|CXR|chest film|PA and lateral|views?)\b", re.I))]


def text_mods(text: str) -> set[str]:
    return {n for n, p in MODS if p.search(text or "")}


def regions(text: str) -> set[str]:
    return {n for n, r in REGION if r.search(text or "")}


def exam_mod(exam: str) -> str:
    n = exam.upper()
    if re.search(r"\bPET\b", n): return "PET"
    if re.search(r"^CTA?\b|\bCTA?\b|\bCTU\b", n): return "CT"
    if re.search(r"^MR|\bMRA?\b|\bMRI\b|MRCP", n): return "MRI"
    if re.search(r"U\.?S\.?\b|ULTRASOUND|DUPLEX|DOPP|VEINS|SONO|CAROTID SERIES", n): return "US"
    return "XR"


def first_json(text: str):
    i = (text or "").find("{")
    while i != -1:
        for j in range(len(text), i, -1):
            try:
                return json.loads(text[i:j])
            except json.JSONDecodeError:
                continue
        i = text.find("{", i + 1)
    return None


def ask(llm, name: str, **fields):
    system, user = load_prompt(PROMPTS / f"{name}.txt")
    return first_json(llm(messages(system, fill(user, **fields)))) or {}


def impression(text: str) -> str:
    m = re.search(r"(IMPRESSION|CONCLUSION)\s*:(.*)", text or "", re.S | re.I)
    return re.sub(r"\s+", " ", m.group(2) if m else text[-500:]).strip()[:500]


def culture_lines(cultures: list[dict]) -> list[str]:
    """Culture rule: one line per (specimen type, collection day) with no result reported by discharge."""
    groups = {}
    for c in cultures:
        if not c["results_by_discharge"]:
            groups.setdefault((c["spec_type"], c["collected"][:10]), []).append(c)
    return [f"- Follow up {t.lower()} microbiology result (collected {d}) | reason: no result reported by discharge "
            f"({len(cs)} specimen(s)) | when: not stated" for (t, d), cs in sorted(groups.items(), key=lambda x: x[0][1])]


def check_before_list(llm, stay: dict) -> dict:
    reports = sorted(stay["reports"], key=lambda r: r["time"])
    # 1. report agent
    cands = []
    for r in reports:
        out = ask(llm, "report_agent", exam=r["exam"], time=r["time"], rid=r["id"], text=r["text"])
        for rec in out.get("recommendations", []):
            cands.append({"report": r["id"], "exam": r["exam"], "time": r["time"], **rec})
    # 2. merge imaging candidates (same modality + body regions; latest report represents the group)
    groups = {}
    for c in cands:
        if c.get("category") != "imaging_followup":
            continue
        m = AGENT_MOD.get(str(c.get("modality", "")).upper())
        rg = frozenset(regions(c.get("body_region", "")) or regions(f'{c.get("action", "")} {c.get("finding", "")}'))
        groups.setdefault((m, rg) if m else ("?", c["report"] + c.get("action", "")), []).append(c)
    decisions, lines = [], []
    for (m, rg), cs in groups.items():
        c = max(cs, key=lambda y: y["time"])
        later = [r for r in reports if r["time"] > c["time"]]
        # 3. conditionality agent + condition guard
        out = ask(llm, "conditionality_agent", rid=c["report"], exam=c["exam"], time=c["time"], sentence=c.get("evidence", ""),
                  finding=c.get("finding", ""), action=c.get("action", ""), timeframe=c.get("timeframe", ""),
                  later="\n".join(f'{r["id"]} {r["exam"]} | {r["time"]} | {impression(r["text"])}' for r in later) or "(none)",
                  note=stay["note"])
        dec, guard = out.get("decision"), False
        if dec == "conditional" and not COND_CUE.search(out.get("evidence", "")):
            dec, guard = "firm", True
        d = {"action": c.get("action"), "conditionality": dec, "guard_changed_to_firm": guard, "evidence": out.get("evidence")}
        keep = dec in COND_KEEP
        # 4. completion: code search, then the completion agent only if a candidate study exists
        if keep and m != "?":
            studies = [r for r in later if exam_mod(r["exam"]) == m and (not rg or not regions(r["exam"]) or rg & regions(r["exam"]))]
            d["candidate_studies"] = [r["id"] for r in studies]
            if studies:
                out = ask(llm, "completion_agent", rid=c["report"], exam=c["exam"], time=c["time"], sentence=c.get("evidence", ""),
                          action=c.get("action", ""), finding=c.get("finding", ""),
                          studies="\n\n".join(f'[{r["id"]}] {r["exam"]} | performed {r["time"]}\n{r["text"]}' for r in studies))
                d["performed"] = out.get("done")
                keep = out.get("done") != "yes"
        d["listed"] = keep
        decisions.append(d)
        if keep:
            lines.append(f'- {c.get("action")} | reason: {c.get("finding")} ({c["exam"]}, {c["time"][:10]}) | '
                         f'when: {c.get("timeframe") or "not stated"}')
    # 5. note agent: planned follow-up not already decided above, and results pending at discharge
    out = ask(llm, "note_agent", note=stay["note"])
    decided = [(m, rg) for (m, rg) in groups if m != "?"]
    for p in out.get("planned_followup", []):
        txt = f'{p.get("action", "")} {p.get("reason", "")}'
        if any(m in text_mods(txt) and (not rg or not regions(txt) or rg & regions(txt)) for m, rg in decided):
            continue
        lines.append(f'- {p.get("action")} | reason: {p.get("reason")} | when: {p.get("when") or "not stated"}')
    for p in out.get("pending", []):
        if p.get("refers_to") == "at_discharge":
            lines.append(f'- Follow up {p.get("test")} | reason: pending at discharge | when: not stated')
    # 6. culture rule; 7. hospital course by the writer agent
    lines += culture_lines(stay["cultures"])
    system, user = load_prompt(PROMPTS / "writer_hospital_course.txt")
    sources = fill(load_prompt_raw("sources_header.txt"), admit=stay["admit"], disch=stay["discharge"], note=stay["note"],
                   reports="\n\n".join(f'[{r["id"]}] {r["exam"]} | {r["time"]}\n{r["text"]}' for r in reports),
                   micro="\n".join(f'{c["spec_type"]} | collected {c["collected"]} | '
                                   f'{"; ".join(c["results_by_discharge"]) or "no result reported by discharge"}'
                                   for c in stay["cultures"]))
    hc = llm(messages(system, fill(user, sources=sources, words=150)))
    return {"decisions": decisions, "followup": lines or ["- None"], "hospital_course": hc.strip()}


def load_prompt_raw(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8").strip()
