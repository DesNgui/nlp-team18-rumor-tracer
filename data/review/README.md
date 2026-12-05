# Targeted annotation corrections

Seven messages, thirteen flag changes. This is not a complete re-annotation of all 500 messages.

- `annotation_corrections.json`: exact old/new values, evidence and reasons.
- `annotation_changes.csv`: one table row per changed flag.
- `correction_manifest.json`: counts and original/corrected file fingerprints.
- Original `status`, `notes` and message text are preserved; no new reviewer-status label was introduced.

The changes distinguish an incorrect fact from a compatible summary. A date changed from Q1 to Q2 is a contradiction. EUR993 million summarized as almost EUR1 billion is compatible. Missing central measurements remain omissions. This pass does not implement the architecture's task-specific required-claim selection or certify the remaining labels.

To reproduce from the preserved original, run `python scripts/apply_annotation_corrections.py`.
It refuses to overwrite unrelated later edits. Rebuilding a frozen split after future dataset changes must be intentional.
