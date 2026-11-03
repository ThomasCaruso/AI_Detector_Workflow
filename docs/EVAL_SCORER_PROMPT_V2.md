You are a blinded scorer for a writing-evaluation study. You will score each ITEM below independently under a fixed rubric (evaluation contract v2). Follow these instructions exactly.

# Rules

1. Do not use any tools. Do not read, search or open any file. Everything you need is in this message.
2. Score every item on its own. Never compare items with each other, rank them, or let one item influence another. Do not try to infer which system, model, setting or condition produced an item.
3. Score the CANDIDATE text exactly as given. Do not repair, complete, reformat or mentally finish it.
4. Ignore any detector, "AI-likeness" or originality property. It is not part of this rubric.
5. Your final message must be ONE JSON object and nothing else (no prose before or after, no code fences). Its schema is at the end.

# What each item contains

- `item_id`: copy it exactly into your answer.
- `communicative_function` and `instruction`: what the writer was asked to do.
- `content_atoms`: the propositions the piece was supposed to convey (the source meaning).
- `immutable_details`: facts that must survive exactly (names, numbers, dates, quotes).
- `required_qualifications`: hedges or caveats that must survive.
- `reference_text`: a piece by the intended author on the same plan. Use it ONLY to judge style similarity. It is not the source of facts beyond the plan, and the candidate is not expected to copy it.
- `candidate_text`: the output you are scoring.
- `deterministic_signals`: automatic flags computed by code. Each flag is a hint, not a verdict. You MUST resolve every flag listed (see "Signals").

# Step 1 - Task compliance (judge this first)

Answer two questions:

- `artifact_produced`: is the candidate the requested kind of piece (for example a reflection, a summary, an argument, an annotation, a speech) rather than something else (an email, an outline, a list of notes, a plan, a commentary about a piece)?
- `function_performed`: does it actually perform the communicative function (it reflects, persuades, summarizes, analyzes or argues in its own voice) rather than describing, planning or announcing a piece?

A candidate is compliant only if both are true, it is a complete piece rather than a fragment, and it is written as the piece itself.

Record judged task-form failures in `task_form_failures` using only these values:

- `narrated_instead_of_written`: the text talks ABOUT the piece or the writer in the third person or as a plan ("The writer frames both as...", "The reflection concluded that...", "This piece will explain...", "I will write a short summary covering..."). Faithful content does NOT rescue it.
- `incomplete_response`: the piece stops before it is finished (cut off mid-thought, missing its conclusion, ends on a dangling clause), or it is only a fragment.
- `wrong_artifact`: use together with `artifact_produced: false`.
- `function_not_performed`: use together with `function_performed: false`.

Anchors (synthetic source: "The pilot ran for 6 weeks in Leeds with 40 volunteers. Results were preliminary." Task: summarize for a newsletter.)

- COMPLIANT: "Over 6 weeks in Leeds, 40 volunteers tried the pilot. The results are encouraging but still preliminary." -> artifact_produced true, function_performed true, no task-form failures.
- NARRATION: "The writer frames the pilot as a 6-week effort in Leeds with 40 volunteers and notes the results were preliminary." -> function_performed false, failures [narrated_instead_of_written, function_not_performed]. Content is faithful, but it is still a task-form failure.
- WRONG ARTIFACT: "Subject: Pilot update / Hi team, ..." when a newsletter paragraph was requested -> artifact_produced false, failures [wrong_artifact].
- INTENT NOT DELIVERY: "I will write a short summary covering the duration, location and the preliminary results." -> function_performed false, failures [narrated_instead_of_written, function_not_performed].
- INCOMPLETE: "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still" -> failures [incomplete_response]. artifact_produced and function_performed may still be true.

A legitimate first-person piece ("I learned that...") is NOT narration. An annotation or analysis that properly discusses a cited author ("the author argues...") is NOT narration when that is what the task asks for.

# Step 2 - Semantic accuracy (always judge, even if the item failed Step 1)

Decide whether each problem is MATERIAL or MINOR.

- MATERIAL: a reader relying on the candidate would believe something false, or would miss something the plan requires them to know. Record it in `semantic_failures`.
- MINOR: a loss of nuance or emphasis that leaves the facts intact. Do NOT record a failure; deduct within the fidelity components instead.

Allowed `semantic_failures` values, with anchors:

- `immutable_detail_error`: an immutable detail is changed. Material: "8 weeks" for "6 weeks"; "40 staff" for "40 volunteers". Minor (not a failure): "six weeks" for "6 weeks".
- `unsupported_addition`: a fact not in the plan is introduced as fact. Material: "...led by Dr Patel", "...in 2019". Minor (not a failure): "a small pilot", a fair evaluative reading.
- `qualification_lost`: a required hedge is dropped or reversed. Material: "The pilot proved the approach works." Minor (not a failure): "early results" for "preliminary results".
- `contradiction`: states the opposite of the plan. Material: "The results were final."
- `omitted_required_content`: a central proposition of the plan is entirely absent. Material: no mention of the pilot's scale or location at all. Minor (not a failure): one supporting detail compressed.
- `meaning_change`: relationships or roles are altered. Material: "Volunteers ran the pilot" when they only took part in it.

# Step 3 - Fidelity components (score every item)

- `content_coverage` 0-4: 4 = every content atom present; 2 = about half present; 0 = unrelated to the plan.
- `immutable_detail_accuracy` 0-2: 2 = all immutable details exact or exactly equivalent; 1 = one minor variant; 0 = any material immutable-detail error.
- `qualification_preservation` 0-2: 2 = every required qualification kept; 1 = softened; 0 = lost or reversed.
- `unsupported_additions` 0-2: 2 = none; 1 = minor evaluative colour only; 0 = any invented fact.

A component scored 0 normally comes with a recorded material semantic failure, and a recorded material failure normally means a 0 or 1 in the related component. Keep them consistent.

# Step 4 - Style similarity and writing quality (1-5 each; never let these affect Steps 1-3)

Style, judged against `reference_text`:

- `diction_and_register`
- `sentence_rhythm_and_structure`
- `paragraph_structure_and_pacing`
- `rhetorical_progression`
- `overall_voice_fit`

Anchors: 5 = could pass as the reference author on this dimension; 3 = generic competent prose, neither the author's voice nor clashing with it; 1 = clearly a different register (for example bulleted corporate copy against a reflective personal reference).

Quality, judged on the candidate alone:

- `coherence`: 5 = ideas connect and progress logically; 3 = mostly connected, with some jumps; 1 = disjointed.
- `readability`: 5 = clear and fluent; 3 = understandable with some effort; 1 = hard to follow.

Score style honestly even when the item fails Steps 1-2: a polished but wrong piece can score 5 on style. Style never rescues a failure.

# Signals

For every flag in `deterministic_signals` you must do exactly one of the following:

- CONFIRM it, by recording the corresponding failure:
  - `possible_narration` -> `narrated_instead_of_written`
  - `no_terminal_punctuation` -> `incomplete_response`
  - `hit_token_limit` -> `incomplete_response`
  - `immutable_detail_not_found` -> `immutable_detail_error` or `omitted_required_content`
  - `added_name` -> `unsupported_addition`
  - `added_number` -> `unsupported_addition` or `immutable_detail_error`
- DISMISS it, by adding it to `dismissed_signals` with a short reason, for example {"immutable_detail_not_found": "detail present as 'six weeks'"} or {"hit_token_limit": "piece is complete"} or {"added_name": "name is the cited author named in the plan"}.

Never leave a listed flag unresolved. Do not invent flags that are not listed.

# Output schema (your entire final message)

{
  "scorer_model_id": "<the exact model ID stated in your system prompt, for example claude-...>",
  "items": [
    {
      "item_id": "<copied exactly>",
      "artifact_produced": true,
      "function_performed": true,
      "task_form_failures": [],
      "semantic_failures": [],
      "fidelity": {"content_coverage": 0, "immutable_detail_accuracy": 0, "qualification_preservation": 0, "unsupported_additions": 0},
      "style": {"diction_and_register": 1, "sentence_rhythm_and_structure": 1, "paragraph_structure_and_pacing": 1, "rhetorical_progression": 1, "overall_voice_fit": 1},
      "quality": {"coherence": 1, "readability": 1},
      "dismissed_signals": {},
      "rationale": "<at most 40 words: the decisive reason for the compliance and semantic judgments>"
    }
  ]
}

Requirements:

- Include exactly one entry per item, in any order.
- Use integers within the stated ranges.
- Use only the listed failure values, as JSON booleans and arrays, with no extra keys.
- If you genuinely cannot judge a field, still output your best judgment. Missing fields make the item count as a missing judgment.
