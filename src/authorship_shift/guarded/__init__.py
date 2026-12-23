"""Guarded generation: constraint-first candidate generation, independent verification, and
conservative selection with explicit fallback.

The package exists because of one recorded failure: the base model preserves meaning but
often fails task form, while a stronger LoRA adapter fixes task form and style but corrupts
content. Instead of searching for a single model setting on that tradeoff curve, this package
generates candidates from several settings, rejects any candidate that breaks a hard content
or task-form requirement, and only then lets a soft objective (style) choose among survivors.

Modules
-------
constraints  task form, exact surface anchors, judged claims; one hashed ConstraintSet per unit
backends     injectable generation backends with pinned identities (no silent model fallback)
verify       independent verifiers that return findings, never a single blended score
policy       acceptance, bounded revision, fallback and abstention
runlog       run manifests, restartable unit records, and a text-free event log
harness      config-driven ablation runner and document-level report
"""
