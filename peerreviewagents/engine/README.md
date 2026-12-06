# Evidence-linked review engine

`peerreviewagents.engine` reviews a manuscript in context. It imports a PDF, optionally uses publisher JATS XML for text and references, preserves supplementary table cells, and produces source-linked findings and proposed wording changes. It does not rerun author analyses.

This subpackage is the headless engine that landed in PeerReviewAgents 0.7.0. The LangGraph panel in the rest of the package is legacy. The app layer that used to sit on top of this engine (the local viewer, the revision loop, native Scaffold export, Word review copies) is not part of it.

## Use

Follow the [repository installation steps](../../README.md#install) to set up
Python dependencies and Poppler. Both `peerreview <command>` and
`python -m peerreviewagents.engine <command>` use the same engine parser. The
installed `peerreview` command loads `.env`. For OpenRouter with the module
form, export `OPENROUTER_API_KEY` in your shell first.

```bash
peerreview import manuscript.pdf workspace --xml manuscript.xml --supplements supplement-directory
peerreview verify workspace
```

Import and verification run locally. A model review sends manuscript text and selected source images to the selected model provider. The evidence tools can send focused queries or exact identifiers to public literature and registry services.

Import structured findings with `peerreview add-review workspace response.json --id review-name`. Findings contain a block ID, exact quote, kind, comment, evidence block IDs, and optional replacement. The schemas in `review_schema.py` are the current reference. Ambiguous anchors remain unplaced comments. Replacements introducing numerical literals are withheld. Overlapping accepted edits and stale source hashes are rejected.

## Investigation tools

### OpenRouter

Put `OPENROUTER_API_KEY` in the repository's `.env` or in your environment. The
OpenRouter route uses this key for every model call, including synthesis. It
requires no Codex or Claude Code subscription or billing confirmation. Set
`MODEL` to an exact OpenRouter ID with tool calling and JSON Schema support.
If reviewers inspect PDF pages, the reviewer and synthesis models both need
image input because synthesis can receive inspected pages.

```bash
MODEL='publisher/model'
WORKSPACE='reports/my-review/workspace'
RUN="reports/my-review/general-$(date +%Y%m%d-%H%M%S)"

peerreview import '/absolute/path/to/manuscript.pdf' "$WORKSPACE" &&
peerreview verify "$WORKSPACE" &&
peerreview review "$WORKSPACE" "$RUN" --provider openrouter \
  --model "$MODEL" --literature-cutoff "$(date +%F)"
```

Use a fresh `RUN` folder for each new review. Reuse the verified workspace
when reviewing the same PDF again. By default the engine runs two independent
reviewers and a debate synthesis. Set `--reviewers` to change the general
reviewer count. The Python `ReviewRequest` accepts the same model ID with
`billing_confirmation=None`.

#### Five specialist reviewers

The OpenRouter ensemble can assign five independent specialists using
`--specialist-panel`. Each specialist reads the full manuscript and focuses
on one area. The roles are Scientific Validity, Quantitative Evidence,
Contribution and Prior Work, Reporting and Reproducibility, and Ethics.
The saved review and both reports identify the specialists by role.

```bash
RUN="reports/my-review/specialists-$(date +%Y%m%d-%H%M%S)"
peerreview review "$WORKSPACE" "$RUN" --provider openrouter --specialist-panel \
  --model publisher/reviewer-model --synthesis-model publisher/synthesis-model \
  --literature-cutoff "$(date +%F)"
```

`--model` selects the model shared by all five reviewers.
`--synthesis-model` selects the model for synthesis and the final editorial
recommendation. Either ensemble uses the reviewer model for synthesis by
default. Both choices must be exact OpenRouter IDs when using separate
models. Choose either `--specialist-panel` or `--reviewers`. The default
ensemble token allowance is 750,000 observed tokens. Use `--token-budget` to
change the allowance for the reviews and synthesis.

#### Live evidence

Live lookups are enabled by default. Evidence tools can send focused queries
and exact identifiers directly to Europe PMC, Crossref, ClinicalTrials.gov, OSF,
and other supported sources. Reviewers and synthesis choose when a lookup is
relevant. The publication cutoff applies to literature search, and the engine
enforces request limits. With the default tool profile, a stage that makes
live requests records them in `sources/requests.json`. Use `--source-packet`
to restrict lookups to saved records. Use `--historical-snapshots` to
provide dated registry snapshots for historical questions.

#### Resume a review

If an ensemble stops, resume the same run. The command checks and reuses
completed reviewer drafts, continues unfinished stages, and writes both
reports. It keeps earlier attempts and their usage under `attempts/`.
If a saved OpenRouter synthesis was blocked by extra standalone wording for
a merged finding, resume can validate and export that response offline.
The original model response is preserved and the affected issue ID is
recorded in the synthesis validation audit.

```bash
peerreview resume "$RUN"

# Retry only synthesis when the reviewer drafts are already complete.
peerreview resume "$RUN" --synthesis-policy ordinary \
  --synthesis-model publisher/model --synthesis-max-output-tokens 32768
```

Use `--workspace` if the original workspace moved. Resume keeps the run's
original evidence policy and reviewer assignments, along with the saved
reviewer and synthesis models. Use `--synthesis-model` on resume to change the
model for an unfinished synthesis. Start a fresh run to enable live lookups
for a review that began with live evidence disabled.

- **HTTP 429** means OpenRouter rate-limited the request. Wait for the limit to
  reset and resume. If only synthesis remains, you can select another compatible
  OpenRouter model with `--synthesis-model`.
- **Synthesis output ended with `length`.** Raise
  `--synthesis-max-output-tokens` within the model's output limits.
- **The run reached its token ceiling.** Use `--token-budget` on `resume` to
  set a larger total allowance if intended. The allowance counts earlier
  attempts and gates new requests based on observed usage. An in-flight
  request can carry the total past the threshold. Unresolved usage blocks resume.

#### Editorial recommendation and reports

`peerreview review` writes `REVIEW.md` and `REVIEW.txt` when an OpenRouter
ensemble completes. `peerreview report "$RUN"` regenerates both offline from
saved results. OpenRouter ensemble synthesis includes an editorial recommendation
and rationale in both reports. The verdict is Accept, Minor revision, Major
revision, or Reject. Both reports show the synthesis first, then the
individual reviews. For a specialist run, each reviewer section names the
specialty. The underlying reviewer output is in
`reviewer-N/editor-package.json` inside `RUN`.

For an earlier completed OpenRouter ensemble, run
`peerreview recommend "$RUN"` to add the verdict from the saved synthesis and
refresh both reports. This uses a single OpenRouter request when a verdict
needs to be generated. It defaults to the synthesis model. Pass
`--model publisher/model` to choose a different OpenRouter model. The saved
recommendation can be exported offline with `peerreview report "$RUN"`.

Check the run status when exporting an interrupted review. Resuming a completed
run also regenerates both reports offline.

### Subscription providers

`investigation.py` exposes a bounded MCP server for source reads and searches, PDF page and supplementary figure inspection, saved evidence notes, arithmetic, DOI metadata checks, and focused literature searches. Tool logs and retrieved metadata retain provenance. Search defaults to a publication cutoff configured per paper. Abstracts and DOI metadata are not treated as full-text support.

The engine defaults to Terra medium and also supports Sol medium, and supports plain review, workspace investigation, and a panel with a debate pass. No API key, paid credit, fallback model, shell tool, author-code execution, or automatic retry is used. Inputs and code are fingerprinted before inference. Cache identity includes tool configuration, the manuscript manifest, and attached image paths and hashes. Completed calls can be recovered without another inference. Unknown usage and unresolved interrupted calls block further inference in that attempt directory. The observed-token stop is checked before each call. It is not a hard within-call cap.

```bash
peerreview review workspace run-output --mode panel --literature-cutoff 2026-01-05 --billing-confirmation billing_confirmation.json
```

This command uses Codex inference and requires an active ChatGPT subscription
login. Its billing record can use a verified zero-credit check from the last
24 hours or an authoritative included-allowance snapshot from the last five
minutes that passes the checks in [`billing.py`](billing.py). For a Claude Code
subscription run, select `--provider claude-code` and use the billing record
created by `peerreview confirm-billing` after confirming that paid extra usage
is disabled.

Use `peerreview report run-output` to [export both reports](#editorial-recommendation-and-reports).

The first reviewer receives the full extracted text. With the default tool
profile, workspace review allows up to six initial tool calls and panel
review allows up to four. The legacy tool profile allows three. Both modes
ask the reviewer to consider claims, comparators, measurement, interventions,
replication, and internal consistency before selecting up to three
uncertainties for investigation. The response records examined, unresolved,
and inapplicable areas and preserves exact source quotations where available.

Coverage validation checks that every area appears once and that supplied quotations match the manuscript. Invalid entries remain unresolved. The validated record is saved to the run directory and included in workspace and panel JSON exports. Raw responses are retained separately.

The debate receives guarded review suggestions, the coverage record, cited source blocks, and up to three source images inspected by the first reviewer. It has two further evidence lookups. Withheld numerical replacements are passed as author questions. Debate output receives the same guards before entering the editor package. Every input finding has a stable ID. The debate must explicitly retain, merge, reject with reasons, or request verification for each one. Missing, duplicate, or invalid dispositions remain in an unendorsed verification queue. A shared source passage does not establish that two concerns are equivalent. Original suggestions and raw responses remain available, with guarded findings, dispositions, and validation records preserved in the editor package.

`debate_revision.py` provides a versioned component-preserving debate schema, prompt, validator, and editor package. `debate_evidence.py` provides a fixed source-only tool profile with explicit any/all search and bounded claim or experiment context. Every original component receives a treatment, and scientific status is separate from editorial priority. Exact quotations and complete accounting are checked without asserting scientific correctness.

## Paper Scaffold checks

The optional adapter genuinely reuses `readability.metrics` and `prose_check.check` from an explicitly selected Paper Scaffold checkout. It reports prose word counts, readability, and source-linked advisory findings. It records the checkout revision, tool hashes, and optional dependency versions. The imported manuscript stays unchanged.

```bash
peerreview checks workspace --scaffold-root /path/to/paper-scaffold --output scaffold-report.json
peerreview review workspace run-output --mode panel --literature-cutoff 2026-01-05 --billing-confirmation billing_confirmation.json --scaffold-root /path/to/paper-scaffold
```

The checks operate on extracted plain text and skip headings, references, and tables. They include captions and supplementary prose. Their word convention differs from the importer totals. Readability and prose warnings are editorial cues, not evidence of scientific defects. Scaffold's Typst authoring rules and journal limits are not imposed on imported manuscripts.

Scaffold's bibliography checker requires BibTeX entries and citation keys, so it is not currently reused for extracted references. The adapter checks conservative citation-ID linkage for XML imports. PDF-only linkage is explicitly unavailable. The investigation tools still support focused Crossref identity checks, which cannot establish whether a citation supports a scientific claim.

## Headless API

`peerreviewagents.engine.api` is the versioned integration boundary, re-exported from `peerreviewagents.engine` itself. It carries `ReviewRequest`, `capabilities`, `load_manuscript`, `evidence_registry`, `validate_review`, `run_review`, `StructuredRequest`, `run_structured`, `usage_summary`, `review_request_from_preset`, `SavedDraftSynthesisRequest` and `run_saved_draft_synthesis`, with the presets and resolved configuration in `config.py`. Importing it starts no model provider and reads no manuscript.

Run manifests record a content hash of this package directory under `engine_source` and `core_source`. Both keys are kept for artifact compatibility; after the move into `peerreviewagents.engine` they hash the same directory, so runs started under the previous layout cannot be resumed.

## Boundaries

- PDF layout and reading order can be imperfect. Source-page links support inspection, and unresolved anchors are explicit.
- Publisher XML is preferred when available. PDF-only references remain provisional.
- The engine preserves text and references rather than reconstructing a complete editable Typst paper.
- JSON export is implemented. Native Word comments, tracked changes, and PDF annotation writeback are not part of this package.
- Literature search is focused and bounded. It does not establish exhaustive novelty or citation coverage.
- Model output remains provisional. Source anchoring prevents misplaced edits, but it cannot prove a scientific allegation correct.
- The completed pilots behind this engine were development demonstrations on published final papers, not held-out benchmarks or claims of superiority over single agents. The two-paper pilot and the later four-paper panel both found no measured overlap improvement from debate.

## Verification

```bash
pytest tests/engine -q
```

Tests cover Unicode anchors, ambiguous quotes, source tampering, overlap rejection, numerical guards, retained unplaced comments, table extraction, tool limits, restricted arithmetic, distinct concerns on shared passages, malformed debate dispositions, source-image provenance, export history, cache identity, interrupted-call recovery, and usage accounting. They make no model calls.
