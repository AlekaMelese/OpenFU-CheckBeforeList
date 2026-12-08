# Check Before You List: Multi-Agent Verification of Open Follow-Up Items at Hospital Discharge

This anonymous repository accompanies the paper **"Check Before You List: Multi-Agent Verification of Open Follow-Up Items at Hospital Discharge"** (under review).

It contains **sample code**, the **main prompts** and a **runnable offline example**. The full code, including the scripts that rebuild OpenFU from MIMIC, will be released after review.

---

## Overview

### Problem
A discharge summary lists the follow-up that is still open at discharge, such as an imaging study recommended by a radiologist or a culture whose result is not yet available. When a language model writes the summary in a single call, many of the imaging items it lists are not open at discharge: the recommended study was already performed later in the stay, or the recommendation was conditional. We call this **false-open follow-up**.

### Contributions
- **OpenFU**, a benchmark of 700 hospital stays (200 development, 500 test) from MIMIC-IV. Each stay has a chest X-ray study in MIMIC-CXR and the discharge note, all radiology reports and the culture table, cut at the discharge time. Imaging items are labeled by a jury of three LLMs, and cultures from their timestamps.
- **Check-Before-List**, a code-orchestrated multi-agent pipeline that decides whether each imaging recommendation applies and whether it was completed, each with quoted evidence checked by code, before the item is listed. Code writes the Follow-up section.
- **An evaluation with five open generators**, comparing Check-Before-List with single-call baselines that receive the same sources.

---

## Check-Before-List

<p align="center">
  <img src="images/architecture.png" width="95%" alt="Check-Before-List architecture">
</p>

| Step | Role |
|------|------|
| Report agent | Reads one radiology report at a time and returns each recommendation: finding, action, modality, body region, timeframe, certainty, category and a quote. |
| Merge items (code) | Keeps imaging follow-up candidates and merges those with the same modality and body regions; the candidate from the latest report represents the item. |
| Conditionality agent | Decides firm, conditional, condition met, resolved or not a recommendation, with a quote. Firm and condition-met items are kept. |
| Condition guard (code) | A conditional answer whose quote contains no condition word (*if*, *consider*, *may*, *could*, *unless*, *persist*, ...) is changed to firm. |
| Find later studies (code) | Lists studies performed after the recommending report with the same modality and an overlapping region. If there is none, the item stays open and no model call is made. |
| Completion agent | Decides whether one of these studies was the requested study, with the study identifier and a quote. Items answered as performed are dropped. |
| Note agent | Returns planned follow-up and the results the note describes as pending at discharge. |
| Culture rule (code) | Adds one line per culture group with no result reported by discharge. |
| Follow-up builder (code) | Writes one line per open item. A writer agent writes only the hospital course. |

The same generator performs every agent role. Because code writes the Follow-up section, no model adds or drops items at the writing stage.

---

## Main Results

Follow-up lists on the OpenFU test set (500 stays). Img P: imaging precision. Checklist + rule is the strongest single-call baseline: it uses the same culture rule, so the two systems differ only in how they decide imaging and note items.

| Generator | F1, Checklist + rule | F1, Check-Before-List | Img P, Checklist + rule | Img P, Check-Before-List |
|-----------|-----:|-----:|-----:|-----:|
| Qwen3-VL-32B | 0.775 | **0.827*** | 0.603 | **0.731*** |
| MedGemma-27B | 0.778 | **0.814** | 0.579 | **0.690*** |
| InternVL3.5-38B | 0.748 | **0.818*** | 0.519 | **0.710*** |
| Gemma-3-27B | 0.767 | **0.783** | 0.588 | **0.616** |
| LLaVA-Med-7B | 0.654 | **0.703*** | **0.644** | 0.511 |

\* Higher than Checklist + rule with a 95% paired bootstrap interval (2,000 resamples) that excludes zero. Check-Before-List has the highest F1 with all five generators. With Qwen3-VL-32B, it lists 81 wrong imaging items instead of 165.

---

## Repository Structure

```
├── README.md
├── LICENSE
├── requirements.txt
├── images/
│   └── architecture.png               # Figure used in this README
├── examples/
│   └── synthetic_stay.json            # Invented stay: note, three reports, cultures (no patient data)
├── prompts/
│   ├── sources_header.txt             # Layout of one stay's sources (used by the writer and the baselines)
│   ├── report_agent.txt               # Recommendations from one radiology report
│   ├── note_agent.txt                 # Planned follow-up and pending results from the discharge note
│   ├── conditionality_agent.txt       # Does the recommendation apply? (with a quote)
│   ├── completion_agent.txt           # Was the requested study performed later in the stay?
│   ├── writer_hospital_course.txt     # Hospital-course writer
│   ├── baseline_single.txt            # Single baseline (hospital course + Follow-up in one call)
│   ├── baseline_checklist.txt         # Checklist baseline (with four invented examples)
│   ├── jury_labels.txt                # LLM jury: reference labels from the sources
│   └── jury_matching.txt              # LLM jury: links Follow-up lines to reference items
└── src/
    ├── llm.py                         # Generator wrapper (greedy decoding) and an offline stand-in
    ├── check_before_list.py           # Sample Check-Before-List pipeline
    ├── stats.py                       # Precision, recall, F1 and the paired bootstrap
    └── run_example.py                 # Runs Check-Before-List on the synthetic stay
```

The sample code is simplified for readability. For example, it omits retries on invalid output, failure fallbacks and the hospital-course length budget. The condition-word list and the modality and region rules are the ones used in the paper.

---

## Quick Start

```bash
python -m venv venv && source venv/bin/activate      # Python 3.9 or later
pip install -r requirements.txt

# Offline demo: scripted model answers, no GPU or data needed
python src/run_example.py

# With a real generator
python src/run_example.py --model Qwen/Qwen3-VL-32B-Instruct

# Statistics example
python src/stats.py
```

Run the commands from the repository root. Generators used in the paper (Hugging Face): `Qwen/Qwen3-VL-32B-Instruct`, `google/medgemma-27b-it`, `google/gemma-3-27b-it`, `OpenGVLab/InternVL3_5-38B-HF` and `microsoft/llava-med-v1.5-mistral-7b` (language model only). All run on text only, in bfloat16 with greedy decoding and no fine-tuning. Jury models: `mistralai/Mistral-Small-3.1-24B-Instruct-2503`, `meta-llama/Llama-3.3-70B-Instruct` and `LGAI-EXAONE/EXAONE-4.0-32B`; they are never used as generators.

---

## Data

| Dataset | Content | Role |
|---------|---------|------|
| [MIMIC-IV-Ext-BHC](https://physionet.org/content/labelled-notes-hospital-course/1.2.0/) | Discharge notes without the hospital course; reference brief hospital courses | Note input; hospital-course evaluation |
| [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/) | Radiology reports (all modalities) | Report input |
| [MIMIC-IV](https://physionet.org/content/mimiciv/) | Admissions, culture table | Stay times, culture input and culture labels |
| [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) and [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | Chest X-ray studies | Selection of stays (a frontal chest X-ray study in the stay) |

All datasets are available on PhysioNet to credentialed users who sign the data use agreement. This repository contains **no patient data**: the example stay is invented. OpenFU is distributed only as code that rebuilds it from the original datasets.

---

## Citation

The citation will be added after the review.

## License

The code is released under the [MIT License](LICENSE). The MIMIC datasets are not covered by this license and must be obtained from PhysioNet under its data use agreement. Check-Before-List is a research system and is not intended for clinical use.
