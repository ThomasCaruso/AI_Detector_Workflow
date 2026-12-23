# Training-data quality: the 60 Experiment D rows behind the existing adapter

Status: diagnosis complete. Specification `guarded-train-v1` is proposed, implemented and tested on synthetic fixtures. **Nothing has been retrained.**

Commits: analysis on `ec5ce2f`; spec code in `src/authorship_shift/guarded/dataspec.py`.

**Privacy.** This document contains aggregate counts only. The per-row findings and the converted rows are kept in the git-ignored directory `research/lora/local_corpus/personal_style/data_quality_audit/`:
- `audit_experiment_d_train.py`;
- `audit_items.json`;
- `experiment_d_train.guarded-train-v1.jsonl`.

**Inputs.** The inputs were read and never modified:
- `experiment_d_train.jsonl`: sha256 `9b2d02f0…`; 60 rows from 25 documents; schema `personal-dataset-row/v2`.
- The 15-row Experiment D holdout, used only for the leakage check.
- The 8-document / 75-output post-hoc scale sweep, which is **exposed and exploratory**. It is used descriptively in §7 and is never used for a model comparison.

## 1. Row shape and how it is serialized

Each row has these fields:
- `instruction`;
- `content_atoms` (698 atoms in total, mostly propositions);
- `immutable_details` (203, written as propositions such as "the source is X's 'Y'");
- `required_qualifications`;
- `metadata.communicative_function`: reflect 28, summarize 13, explain 7, persuade 5, analyze 5, argue 2;
- `target_text`: the author's own passage. Length ranges from 72 to 563 words, with a median of 221.

The `semantic-plan-v1` serializer renders a generic instruction followed by these lists. It does not say how long the text should be, what kind of artifact it is, or what voice to use.

## 2. Answers to the six diagnostic questions

### Q1. Which "mismatches" are legitimate paraphrase?

Almost all of them. The headline figure, 202 of 203 immutable details "not found verbatim" in their own targets, comes from how the details are represented. It is not evidence of corruption.

- **The contract signal is uninformative here.** The frozen contract's `immutable_detail_not_found` signal fires on **60/60** of the author's own gold targets. A detail written as a proposition ("the mentor is X") is never written that way in the prose; the prose uses X.
- **The exact parts of the details all appear.** 91 of the 203 details contain an exact anchor: a name, number, quoted title or date. These anchors yield 151 anchors in total (the converter's count). After the extractor fixes in `ec5ce2f`, **none** of those anchors is missing from its own target, except in the one excluded row (§3).
  - Before the fix, the extractor reported 17 such anchors missing. All 17 were caused by the extractor itself: possessives, quoted titles, "X and Y" read as one name, and case.
- **Manual semantic review** covered:
  - all 17 lowest-overlap details (content-word recall below 0.4);
  - a random 15 of the 86 medium-overlap details.

  Every one is semantically present in its target as a paraphrase.

**Conclusion.** Lexical mismatch between a detail and its target is the normal state of this data. It must not be scored as semantic corruption. This is the evidence behind the change in `ec5ce2f` that makes missing-anchor and added-number findings escalate to the judge instead of hard-failing.

### Q2. Which target content was in the source but left out of the plan?

The frozen contract's own deterministic checks were run with each row's **plan** as the permitted source. They flag 16 rows: 10 for added names and 7 for added numbers, with one row flagged for both. Every flag was checked by hand.

| Category | Rows | What it is |
|---|---|---|
| False positive: number words and ordinals | 4 | "Day 1" against a plan that says "the first day"; "5" against "five". |
| False positive: grammatical capitals | 4 | Sentence-initial "It", "This", "These", and an apostrophe-less "Im". |
| False positive: curly-apostrophe possessive | 2 | The same name with `’s` instead of `'s`. |
| **Genuine plan omission** | **6** | The target states a fact that the source document contains but the plan never supplies. The omitted facts are: a lecture title, a historical period, a nationality, a lecturer's name, an exhibition title, a duration and an episode number (one row has two). |

A separate audit, the guarded-train-v1 converter's `unplanned_identifiers` check, flags **11 rows (19 tokens)**.
- About 6 of those rows are converter false positives: sentence-medial capitalised common words, and a two-word concept name.
- It misses one genuine omission, a duration, because the same number word appears elsewhere in that plan.
- The converter therefore routes rows to human repair. It is not a final judge (§5).

### Q3. Which content is genuinely unsupported?

**None that could be checked.**
- 43 of the 60 rows have their source document in the extracted-source store.
- For all 43, the target appears verbatim in the extracted source. The targets are the author's own text, so nothing in them is invented relative to the source.
- The other 17 rows' sources are not in the store and could not be checked.

The 6 rows in Q2 are **unsupported by the plan, not by the source**. That distinction matters for training (Q6).

### Q4. Which examples teach the wrong task form?

The targets do not. The inputs do.

**Targets** (counts are out of 60):
- 0 narrate the source ("The writer argues…");
- 0 are lists or have headings;
- 0 start in lowercase;
- 1 is cut off mid-sentence and is excluded (§3);
- 45 are clearly first person (two or more first-person pronouns), 15 are not.

**Inputs:**
- **135 of the 698 content atoms (19%)** are written in meta register: "the writer recalls…", "the source describes…".
- **14/15 holdout units and 46/60 train units** contain at least one meta-register plan item.
- A model trained on these rows learns to map a meta-register plan to first-person prose. A model *prompted* with the same plans and no adapter tends to copy the register. This matches the measured narration rate of the base model: 9/15 hard task failures at scale 0.00 (§7).
- **37 "pointer" atoms in 24 rows** announce content without stating it ("each parent's work is named", "the steps are listed"). The missing content usually sits in an immutable detail, so the link between atom and detail is implicit. The model has to learn that link from 60 examples.

### Q5. Does the serializer lose information?

Yes. It loses five things:

1. **Length.** The targets range from 72 to 563 words and nothing tells the model which length is wanted. It must guess from the number of atoms.
2. **Voice and artifact.** "Reflection, first person" is never stated. The instruction is the same for every function.
3. **Pointer bindings.** The link between an atom and its detail is never stated (Q4).
4. **Which tokens are exact.** Exact identifiers sit inside paraphrasable propositions, so the model cannot tell which tokens must survive verbatim.
5. **Block structure.** 27 of the 60 targets span 2–7 paragraphs. Paragraph structure is not serialized.

### Q6. Was the LoRA trained on contradictory examples?

**Partly: about 10% of rows.**
- The instruction says "Do not invent … names, numbers".
- In the 6 rows of Q2, the target nonetheless states names and numbers that the plan does not supply. Each such row rewards the behaviour the instruction forbids.
- The remaining rows are consistent once paraphrase is accepted as legitimate (Q1).

The data is therefore **not contradictory overall**. Its problem is under-specification (Q4, Q5) plus a small set of plan omissions.

**One hypothesis was tested and found unsupported.** It was that the adapter imports names from the training corpus. On the exposed sweep, contract-flagged added names per scale were 3, 4, 1, 1 and 3 for scales 0.00 to 1.00. That count is flat, and none of the flagged names occurs anywhere in the training corpus (§7).

## 3. Admission decisions under guarded-train-v1

| Decision | Rows | Meaning |
|---|---|---|
| `admit` | 29 | Every anchor is in the target, no unplanned identifiers, no pointer atoms, and the target ends cleanly. |
| `repair_plan` | 30 | Reasons (a row can have both): pointer atoms (24 rows); target identifiers that the plan never supplies (11 rows, about 6 of them false positives). **The plan needs human repair. The target is never changed.** |
| `exclude` | 1 | The target is cut off. |

**Leakage check.** The training and holdout targets share no document-level text, measured by maximum 8-gram overlap. However, **all 33 accepted documents are already used** (25 train, 8 holdout). No unseen document remains for a fresh holdout. This is a material blocker for the experiment (see `EXPERIMENT_DESIGN.md` §3).

## 4. Specification: guarded-train-v1

**Purpose:** keep exact facts exact and let everything else be paraphrased. Implemented in `guarded/dataspec.py` and tested in `tests/test_guarded_dataspec.py`, which uses synthetic fixtures only.

### 4.1 Record

```
{
  "schema": "guarded-train-v1",
  "legacy_id": "<Experiment D row id>",           # provenance; legacy row is never modified
  "unit": <ConstraintSet>,                         # see below
  "target_text": "<author text, unchanged>",
  "audit": {anchors_missing_in_target, unplanned_identifiers, pointer_atoms,
            target_terminated, target_words, decision, reasons}
}
```

The `ConstraintSet` (schema `guarded-constraints-v1`) separates three kinds of content:

| Layer | Field | Contract |
|---|---|---|
| **Exact anchors** | `anchors[]`: `{anchor_id, text, kind ∈ name/number/quote/date/title, variants[]}` | Must appear verbatim, allowing only the listed variants (e.g. "five" for "5"). Names match case-sensitively; accents and apostrophes are folded. |
| **Paraphrasable claims** | `claims[]`: `{claim_id, text, kind ∈ content/detail/qualification, required}` | Must be conveyed in meaning. Wording is free. Checked by a judge, never lexically. |
| **Task form** | `task`: `{communicative_function, artifact, voice, min_words, max_words, max_paragraphs, allow_lists, allow_headings}` | Explicit. Previously only implicit. |
| Context | `permitted_text` | The plan text, which is the scope for "no new identifiers". |
| Gold | `reference_text` | `""` in converted training records. Never shown to the selection judge. |

### 4.2 Construction rules

1. **Never change the legacy row or the target.** Conversion is a pure function (`convert_legacy_row`). A test checks that the legacy row is unchanged after conversion.
2. **Exact anchors** are extracted from the immutable details by `extract_anchors`. The extractor:
   - reads quoted titles and spans;
   - splits "X and Y" into separate referents;
   - strips possessives;
   - skips grammatical capitals.

   Anchor review starts as `unreviewed`. A human confirms the anchor set before the row is used for training.
3. **Length** is set to the target's own word count ±25% (`length_band`).
4. **Voice** is `first_person` if the target has two or more first-person pronouns; otherwise `any` (`infer_voice`).
5. **Artifact** is mapped from the communicative function (reflect → reflection, and so on).
6. **Admission:**
   - `exclude` if a plan anchor is missing from the target, or the target is cut off. The row contradicts its own constraints.
   - `repair_plan` if the target contains identifiers the plan never supplies (numbers are matched against digits, cardinal words and ordinals 1–12), or if the plan has pointer atoms.
   - `admit` otherwise.
7. **Repair is human work.** For an unplanned identifier there are two options:
   - add the fact to the plan as an anchor and claim, if it is in the source;
   - otherwise exclude the row.

   For a pointer atom, rewrite the atom so it states the content. Repairs are written to a new versioned file with a repair log. They never overwrite the legacy file or the frozen records.
8. **Meta-register atoms** ("the writer recalls X") should be rewritten as content ("X") during repair. This is recommended, not enforced, because the audit's register detector is heuristic.
9. **Only aggregate counts may be published** (`summarize_audits`). A test asserts that the summary contains no fixture text.

### 4.3 Known limits of the converter

- About half of its `unplanned_identifiers` flags are false positives: capitalised common words in the middle of a sentence, and concept names. It flags rows for review; it does not decide them.
- A number word that appears elsewhere in the plan hides a genuinely unplanned number (one known miss).
- Pointer detection is a regex (`POINTER_RE`). Atoms phrased "is described as …" are correctly not flagged. Other phrasings may be missed.

## 5. What this means for the architecture

- The deterministic gates must not hard-fail on anchor or number mismatch. The author's own text fails them: 20 of 60 train rows and 6 of 15 holdout rows under the committed `128772d` gates (Review A, A4). Since `ec5ce2f` these findings escalate to the judge instead. The remaining false-rejection rate on author texts must be **measured** before any arm is run (experiment step 0).
- The cheapest data fix is **serialization**: explicit length, voice and artifact, exact anchors marked as exact, and pointer atoms resolved. Retraining on repaired rows is a later, GPU-costing step. It is justified only if inference-only arms show that a prompt cannot carry the same information (`EXPERIMENT_DESIGN.md`).

## 6. Reproducing the counts

From the repo root, with the private corpus present:

```
python research/lora/local_corpus/personal_style/data_quality_audit/audit_experiment_d_train.py
python -c "import json,sys; sys.path.insert(0,'src'); from authorship_shift.guarded.dataspec import *; \
rows=[json.loads(l) for l in open('research/lora/local_corpus/personal_style/experiment_d/datasets/experiment_d_train.jsonl',encoding='utf-8') if l.strip()]; \
print(summarize_audits([convert_legacy_row(r) for r in rows]))"
```

Expected summary: `{"rows": 60, "documents": 25, "decisions": {"admit": 29, "repair_plan": 30, "exclude": 1}}`.

## 7. Exploratory context from the exposed scale sweep (descriptive only)

The sweep covers 15 units from 8 documents, each generated at five adapter scales, with the same seed for a unit across scales. The holdout is retired and exposed. **These numbers are not a model comparison and must not be used to choose an arm.**

| Scale | Mean fidelity (0–10) | Mean style composite | Hard failures | of which task form | of which semantic |
|---|---|---|---|---|---|
| 0.00 | 9.07 | 2.24 | 10/15 | 9 | 3 |
| 0.25 | 8.93 | 2.43 | 9/15 | 6 | 3 |
| 0.50 | 8.53 | 2.95 | 6/15 | 2 | 6 |
| 0.75 | 7.73 | 2.73 | 3/15 | 2 | 2 |
| 1.00 | 7.33 | 2.72 | 5/15 | 1 | 7 |

How the table is counted:
- The task-form and semantic columns count failure *categories*. An output can have both, so they may not sum to the hard-failure count.
- Semantic categories are: contradicts plan, immutable-detail error, invented name or number, and qualification lost.

What the table shows:
- Task-form failure falls as scale rises; semantic failure rises.
- The fidelity drop from scale 0 to scale 1 (−1.74) breaks down into four components:
  - content coverage −0.80;
  - immutable-detail accuracy −0.60;
  - qualifications −0.20;
  - unsupported additions −0.13.
- Most of the drop is **omission** (coverage and detail accuracy), not invention. That fits Q4 and Q5: the adapter learned to write long first-person prose from under-specified plans, and at higher scale it drops plan content.
