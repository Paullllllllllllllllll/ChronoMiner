---
name: chronominer
description: >-
  Extract structured records from text, images or PDFs with ChronoMiner and a
  JSON schema. Adjust line ranges, classify chunks, entries or documents,
  resume or repair an extraction, check batches, render or drop documents,
  or inspect chronominer.sqlite, _output.json or _output.csv.
---

# ChronoMiner

Use the repository set up under "Installation" in `<clone>/README.md`. All
section names below refer to that file, even when this skill is installed
elsewhere. Use absolute paths because uv runs the command from the clone.
Check `<command> --help` for flags.

```bash
uv --directory <clone> run chronominer <command> [options] --json
```

For inspection alone, read "Store" and "Output Contract". Query the views of
`chronominer.sqlite` read-only, close the connection and report the requested
evidence. For an existing run, start with the relevant operation below.

## Extract records

1. Read "Schemas" and "Inputs and Chunking". Choose the schema, input,
   context and chunk boundaries. For line ranges, complete the boundary
   checks below first. Before a model call, check the provider's key
   variable under "Installation". Use the configured model, effort, service
   tier, output token limit and concurrency unless the user specifies a
   change.
2. Plan `extract --schema <name-or-path> --input <path> --dry-run --json`
   with the intended options. Require exit 0. Check the values and sources
   in `spec` and each item's state, `chunking`, `chunks`, `line_ranges` and
   `context_file` in `to_process`. Account for skipped, blocked, refused and
   unstored inputs. A dry run can succeed without the provider key.
3. For larger jobs, sample the first five text chunks or PDF pages
   (`--pages first:5`) or a few inputs (`--select 1-5`). Check the records
   against the source and show the user a projection of total usage based
   on `usage.total.total_tokens` and the units processed.
4. Run the full selection in the same output location to resume the sample.
   Run long jobs in the background and collect the final JSON. Require
   exit 0, no failed or blocked items and an existing file for each path in
   `outputs`. Check requested chunks and entries in the store. Report gaps.

## Check line ranges

Before generating, editing or adjusting ranges, read "Line Ranges".
Preview `ranges generate` with `--dry-run`. It replaces the range file and
earlier decisions. Preserve manual edits before proceeding.
Generated token cuts can split entries. Run
`ranges adjust` before extracting from generated ranges. Adjustment
rewrites the file beside the input, even with a separate output folder.
Check that every boundary has a decision. Read the first nonempty line at
**every** retained start and verify that it opens an entry. Resolve bad
cuts before using `--chunking line-ranges`. Add context lines only after
adjustment.

## Other operations

- For relevance checks before extraction, read "Decision pre-pass". Use
  them on request and report missing `decision_probability` values among
  the selected chunks.
- For classification alone, read "Classifiers". Choose `classify chunks`,
  `classify entries` or `classify documents` and supply `--classifier`.
  Compare dry-run `targets` with the requested units. Require exit 0,
  check `items_failed`, `items_refused` and `items_blocked`, explain
  `items_skipped` and verify new or reused answers in `classifications`.
- For changed inputs, schemas or image settings, read "Resume". To redo
  individual chunks, read "Repairing chunks" and dry-run `repair` first. Match
  `repaired` and `failed` to the selection and inspect the stored results.
- Before submitting or collecting batches, read "Batch Processing".
  Run `batch check --input <output folder> --wait`. Check `pending`,
  `unresolved` and `failed` and verify the collected outputs. A submission
  can exit 0 while chunks still await results.
- Before `render` or `drop`, read "Store" and preview with `--dry-run`.
  Check which files changed or stayed in place and report every refusal.
  Preserve JSON files with external metadata by omitting `render --force`.

Get approval before deleting data, resetting documents or overwriting
edits. `extract --force` resets the entire document, even with `--pages`.
On a nonzero exit read "Exit Codes and JSON Summary". For exit 3 report
`stopped` and earlier failures, then resume pending work when the provider
is available. For exit 4 read "Chunk timeouts" before retrying. An unchanged
request can time out again.
