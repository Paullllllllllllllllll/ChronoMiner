# ChronoMiner v1.24.0

<img src="assets/logo.svg" alt="ChronoMiner logo" width="64" align="right">

ChronoMiner extracts structured data from text files, images and PDFs with language
models. A JSON schema describes the entries to find, such as the items of a price list
or the households of a census return; the model reads each chunk of a source and
returns the entries as JSON. Model calls run on OpenAI, Anthropic, Google and
OpenRouter models and on OpenAI-compatible endpoints that you name in the settings.
The commands serve scripts and agents; `chronominer ui` walks you through a run in the
terminal. Please report bugs on the
[GitHub issue tracker](https://github.com/Paullllllllllllllllll/ChronoMiner/issues).

## Overview

An item is one text (`.txt`, `.md`), image or PDF file, cut into chunks: the line
ranges of a text, the image, the pages of a PDF. Each chunk is one model request and
one unit of the item's document in the database `chronominer.sqlite` of the output
folder, committed with the provider response and its parsed entries as soon as the
answer arrives. `{stem}_output.json` and, on request, a CSV are rendered from the
database, so an interrupted run resumes from it and `render` rewrites the files
without model calls. For `prices.txt` and `--output out`, a run writes
`out/prices_output.json` and `out/chronominer.sqlite`. The `classify` commands ask
a decision model a [classifier](#classifiers)'s questions about chunks, entries or
whole documents and record the answers in the same database, without changing the
extraction.

## Installation

ChronoMiner needs Python 3.13 or later and [uv](https://docs.astral.sh/uv/). Install it
from a clone, since the settings file and the schemas are read from the repository.

```bash
git clone https://github.com/Paullllllllllllllllll/ChronoMiner.git
cd ChronoMiner
uv sync --all-extras          # or uv sync, plus --extra dev for the tests
mkdir config
cp chronominer/resources/settings.example.yaml config/settings.yaml
export OPENAI_API_KEY="sk-..."   # PowerShell: $env:OPENAI_API_KEY = "sk-..."
```

The `dev` extra holds pytest, ruff and mypy. The settings name the API key variable of
each provider (`api_keys:`); the defaults are `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GOOGLE_API_KEY` and `OPENROUTER_API_KEY`.

## Quick Start

```bash
uv run chronominer extract --schema price_list_entries --input list.txt --output out
uv run chronominer extract --schema wage_records --input sources --all --formats csv
uv run chronominer ranges generate --input texts --chunk-tokens 3000
uv run chronominer extract --schema trade_records --input portbook.txt --chunking adjust
uv run chronominer extract --schema census_households --input scans --select 1-3 --dry-run --json
uv run chronominer classify entries --classifier commodity_group --input out
uv run chronominer ui
```

Bare `chronominer` prints the commands, `<command> --help` the options of one. A
folder that holds several items needs `--all`, `--select` or `--files`. Relative
paths resolve against the current directory; with `uv --directory <clone> run ...`
that is the clone, so pass absolute paths.

## Command Reference

The tables list every option of each command with its `--help` wording and default.
They mirror the option tables in `chronominer/spec.py`, and
`tests/cli/test_readme_options.py` checks them against those tables. Options without a
stated default are off or unset until given. The last column says whether the settings
`defaults:` block can set the option; the key is the flag without dashes, with
underscores for hyphens (`chunk_tokens`). A list option given twice keeps the values of
both.

### extract

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | text (.txt, .md), image or PDF file, or a folder of these | | no |
| `--type {auto,text,images,pdf}` | input type; auto takes the text, image and PDF files of a folder and detects a file's type by its extension | auto | yes |
| `--select EXPR` | select items by number (1,3), range (1-5) or name search | | yes |
| `--all` | process every discovered item | | yes |
| `--files LIST` | comma-separated paths of files relative to the input folder | | no |
| `--recursive`, `--no-recursive` | search the subfolders of the input folder | off | yes |
| `--pages RANGE` | chunks (PDF pages, line ranges): 5, first:5, last:5, 3-7, 3-, -7 or 1,3,5-8 | all | no |
| `--output DIR` | output folder | beside the input | yes |
| `--beside-input` | write outputs beside each input | | no |
| `--layout {flat,mirror}` | output folder layout: flat (every output in the output folder) or mirror (the input folder tree) | flat | yes |
| `--formats LIST` | comma-separated formats rendered besides {stem}_output.json and chronominer.sqlite; from csv | none | yes |
| `--schema NAME\|PATH` | extraction schema: a file path, or the file name without .json or the name field of a schema in the --schemas-dir folders, the settings' schemas_dirs or schemas/ | required | yes |
| `--schemas-dir DIR` | folder of schemas, searched for --schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--context TEXT\|PATH\|auto\|none` | extraction context: topics as text or a path to a text file (overrides sidecars), auto (the input's {stem}_extract_context.txt, else the folder's context file) or none | auto | yes |
| `--fallback-context TEXT\|PATH\|none` | extraction context for inputs without a sidecar under --context auto: topics as text, a path to a text file, or none | none | yes |
| `--context-image PATH\|auto\|none` | image sent with every chunk: an image file, auto (the input's {stem}_extract_context image) or none | none | yes |
| `--chunking {auto,line-ranges,adjust}` | text chunking: auto (by --chunk-tokens), line-ranges (the input's {stem}_line_ranges.txt) or adjust (line ranges whose boundaries the model moves first); adjust rewrites that file beside the input, not under --output | auto | yes |
| `--chunk-tokens N` | target tokens per text chunk, also for line ranges written anew | 3500 | yes |
| `--context-window N` | lines around each range boundary sent to the model; only for chunking adjust | 6 | yes |
| `--marker-length MIN-MAX` | characters the model's boundary marker should have, MIN-MAX; shorter markers are rejected and asked for again; only for chunking adjust | 5-15 | yes |
| `--provider {openai,anthropic,google,openrouter,custom}` | model provider | inferred from the model name | yes |
| `--model NAME` | model name; a provider: prefix (anthropic:NAME) selects the provider | gpt-6-luna | yes |
| `--endpoint NAME` | named custom endpoint from the settings (implies provider custom) | none | yes |
| `--reasoning-effort {none,minimal,low,medium,high,xhigh,max}` | reasoning effort | xhigh | yes |
| `--verbosity {low,medium,high}` | output verbosity | medium | yes |
| `--max-output-tokens N` | maximum output tokens | the model's output limit | yes |
| `--temperature T` | sampling temperature, 0.0 to 2.0 | 1.0 | yes |
| `--top-p P` | nucleus sampling, 0.0 to 1.0; sent only when supported | 1.0 | yes |
| `--presence-penalty X` | presence penalty, -2.0 to 2.0; a given value replaces the default; only for provider custom, google, openrouter | 0 for the models that take penalties, else not sent | yes |
| `--frequency-penalty X` | frequency penalty, -2.0 to 2.0; a given value replaces the default; only for provider custom, google, openrouter | 0 for the models that take penalties, else not sent | yes |
| `--top-k N` | top-k sampling, a positive integer; sent only when given, to Anthropic only without thinking; only for provider anthropic, custom, google, openrouter | not sent | yes |
| `--min-p X` | min-p sampling, 0.0 to 1.0; sent only when given; only for provider custom, openrouter | not sent | yes |
| `--repetition-penalty X` | repetition penalty, above 0.0 to 2.0; sent only when given; only for provider custom, openrouter | not sent | yes |
| `--service-tier {auto,default,flex,priority}` | OpenAI service tier; only for provider openai | default | yes |
| `--response-format {schema,json}` | schema (API-enforced) or json (prompted, validated) | schema when the model supports it, else json | yes |
| `--openrouter-provider NAME` | provider slug that serves every OpenRouter model request, with no fallback to another provider; decision-model requests keep OpenRouter's routing; only for provider openrouter | OpenRouter's routing | no |
| `--decisions {off,shadow,apply}` | decision-model pre-pass: shadow records each chunk's relevance to the schema; apply also skips the chunks below the validated threshold | off | yes |
| `--decision-model ID` | decision model id; only for decisions apply, shadow | typesafe/jev-1.14 | yes |
| `--decision-provider {openai,openrouter}` | decision API dialect; only for decisions apply, shadow | from the model id | yes |
| `--decision-endpoint URL` | decision endpoint URL; only for decisions apply, shadow | the provider's | yes |
| `--dpi native\|N` | render resolution: native or a DPI value | the provider's recommended value | yes |
| `--image-detail {low,high,auto,original}` | image detail sent to the model | the provider's recommended value | yes |
| `--image-format {jpeg,png}` | page image format | the provider's recommended value | yes |
| `--jpeg-quality N` | JPEG quality, 1 to 100 | the provider's recommended value | yes |
| `--grayscale`, `--no-grayscale` | convert page images to grayscale | the provider's recommended value | yes |
| `--batch`, `--no-batch` | submit the chunks to the provider's batch API | off | yes |
| `--force` | extract inputs again from the start: every stored unit of the input is reset, also outside --pages; stored responses are kept | | no |
| `--concurrency N` | parallel requests | 16 | yes |
| `--open-items N` | items open at once, sharing the --concurrency requests; no effect with --batch or on a single item | 1 | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

`--schema` and `--input` are required, and `--beside-input` overrides an `output`
settings default. A folder holding several items needs one of `--all`, `--select`
and `--files`, which exclude each other; without one the run exits 2 before any
call. The run processes its items in the natural order of their paths below the
input folder (`p2` before `p10`, case ignored), also those `--files` names.
`--files` takes paths relative to the input folder (`vol1/p1.png`, forward or back
slashes); a name that is missing or lies outside the folder exits 2. `--select`
numbers the items in that order (1-based) and takes numbers and ranges (`1,3,5-8`)
or, for any other text, keeps the items whose path below the input folder holds it,
ignoring case; a file input is searched by its name. An option whose condition does
not hold (`--context-window` with `--chunking auto`) has no effect, and the run warns
on stderr. The chunking options apply to text items, the image options to image and
PDF items. A dry run plans without the API key variables and names an unset one in a
warning.

`--concurrency` bounds the requests of the whole run, and `--open-items` sets how
many items share them. With the default of 1 the items run one after another. A
higher value opens the next item whenever the open ones have fewer chunks left than
`--concurrency`, so a folder of short documents keeps every request slot busy. Each
item keeps its own lease, the items render their files one at a time, and the
summary lists the items in their order whatever the timing. Under `--batch`, and for
a run of one item, `--open-items` has no effect and the run warns.

### ranges generate

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | text file, or a folder of text files, to write line ranges for | | no |
| `--recursive`, `--no-recursive` | search the subfolders of the input folder | off | yes |
| `--chunk-tokens N` | target tokens per text chunk, also for line ranges written anew | 3500 | yes |
| `--model NAME` | model whose tokenizer counts the chunk tokens | gpt-6-luna | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### ranges adjust

`ranges adjust` also takes the model options of `extract`, with their defaults and
settings defaults.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | text file, or a folder of text files, whose line ranges to adjust | | no |
| `--recursive`, `--no-recursive` | search the subfolders of the input folder | off | yes |
| `--schema NAME\|PATH` | schema of the entries whose boundaries the model looks for, found as in extract | required | yes |
| `--schemas-dir DIR` | folder of schemas, searched for --schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--context-window N` | lines around each range boundary sent to the model | 6 | yes |
| `--marker-length MIN-MAX` | characters the model's boundary marker should have, MIN-MAX; shorter markers are rejected and asked for again | 5-15 | yes |
| `--context TEXT\|PATH\|auto\|none` | adjust context: topics as text or a path to a text file (overrides sidecars), auto (the input's {stem}_adjust_context.txt, else the folder's context file) or none | auto | no |
| `--fallback-context TEXT\|PATH\|none` | adjust context for inputs without a sidecar under --context auto: topics as text, a path to a text file, or none | none | no |
| `--pages RANGE` | line ranges: 5, first:5, last:5, 3-7, 3-, -7 or 1,3,5-8 | all | no |
| `--force` | adjust the line ranges again: the stored decisions are reset | | no |
| `--concurrency N` | parallel requests | 16 | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### batch check

Without `--wait`, `batch check` checks every submission once; with `--wait` it checks
again as described under [Batch Processing](#batch-processing). `--adopt` and
`--abandon` act in the first check only, and the guided UI checks once. A finalized
document is rendered in the formats of the run that submitted it, plus those it was
rendered in before; `--formats` names other formats instead of the run's.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input DIR` | folder searched for batch submissions, subfolders included | the current directory | no |
| `--schema NAME` | check only documents extracted with this schema | every schema | no |
| `--schemas-dir DIR` | folder of schemas, searched for --schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--batch-ids IDS` | comma-separated batch IDs to check | every batch | no |
| `--adopt BATCH_ID` | record this provider batch for the unresolved submission it belongs to, then finalize it | | no |
| `--abandon SUBMISSION_ID` | give up an unresolved or submitted submission: its chunks return to pending and its uploaded files are deleted; a submitted batch is not cancelled | | no |
| `--wait` | check again every --poll-minutes until no batch work is pending, or until --wait-hours have passed | | no |
| `--poll-minutes N` | minutes between two checks with --wait | 15 | no |
| `--wait-hours N` | hours after which --wait starts no further check; a running check finishes | 50 | no |
| `--formats LIST` | comma-separated formats rendered besides {stem}_output.json and chronominer.sqlite; from csv | the formats of the run that submitted each document | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### batch cancel

One of `--batch-ids`, `--all` and `--input` is required.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--batch-ids IDS` | comma-separated batch IDs to cancel | | no |
| `--all` | cancel every unfinished batch of every provider | | no |
| `--input DIR` | cancel the open batch submissions recorded in the databases below this folder | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### repair

`repair` also takes the model and image options of `extract`, with their defaults and
settings defaults.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | folder, chronominer.sqlite or input whose failed chunks to run again; subfolders included | the current directory | no |
| `--schema NAME` | repair only documents extracted with this schema | every schema | no |
| `--schemas-dir DIR` | folder of schemas, searched for --schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--indices LIST` | 0-based chunk indices (order in the document) among the failed chunks: 0,5,12 or 3-7 | every failed chunk | no |
| `--skipped` | extract the chunks the decision pre-pass skipped as irrelevant instead of the failed ones | | no |
| `--batch`, `--no-batch` | submit the repairs to the provider's batch API | off | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### render

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | folder or chronominer.sqlite to render | . | no |
| `--formats LIST` | comma-separated formats to render besides {stem}_output.json; from csv | the formats each document was rendered in | no |
| `--force` | replace files changed outside the tool | | no |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |

### drop

`--input` and exactly one of `--select`, `--files` and `--all` are required.
`--select` numbers the stored documents in name order; a `--files` entry names a
document or the file name of its input, and an entry that names two documents is
refused.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | output folder holding chronominer.sqlite, or the database | | no |
| `--select EXPR` | select documents by number (1,3), range (1-5) or name search | | no |
| `--all` | drop every stored document | | no |
| `--files LIST` | comma-separated document names or input file names | | no |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |

### classify chunks

`--classifier` and `--input` are required, and the classifier's unit must be
`chunk`. `classify chunks` also takes the image options of `extract`, with their
defaults and settings defaults; they size the pages of items the store does not
hold, while a document with stored pages keeps the settings it was extracted with.
Every classify command keeps up to `--concurrency` requests of the run in flight;
`classify chunks` and `classify documents` share them among `--open-items`
documents at once, as `extract` does, while `classify entries` asks about one
document at a time. A run stop lets the requests in flight finish and starts no
further request.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | text (.txt, .md), image or PDF file, or a folder of these | | no |
| `--type {auto,text,images,pdf}` | input type; auto takes the text, image and PDF files of a folder and detects a file's type by its extension | auto | yes |
| `--select EXPR` | select items by number (1,3), range (1-5) or name search | | yes |
| `--all` | process every discovered item | | yes |
| `--files LIST` | comma-separated paths of files relative to the input folder | | no |
| `--recursive`, `--no-recursive` | search the subfolders of the input folder | off | yes |
| `--pages RANGE` | chunks (PDF pages, line ranges): 5, first:5, last:5, 3-7, 3-, -7 or 1,3,5-8 | all | no |
| `--output DIR` | output folder whose chronominer.sqlite holds the answers | beside the input | yes |
| `--beside-input` | use the chronominer.sqlite beside each input | | no |
| `--layout {flat,mirror}` | output folder layout: flat (every output in the output folder) or mirror (the input folder tree) | flat | yes |
| `--chunking {auto,line-ranges,adjust}` | text chunking of items the store does not hold: auto (by --chunk-tokens) or line-ranges (the input's {stem}_line_ranges.txt, which must exist); adjust is refused | auto | yes |
| `--chunk-tokens N` | target tokens per text chunk under --chunking auto | 3500 | yes |
| `--model NAME` | model whose tokenizer counts the chunk tokens and whose image presets size the pages of items the store does not hold | gpt-6-luna | yes |
| `--classifier NAME\|PATH` | classifier: a file path, a file name in the classifier folder without .json, or the name field of a classifier there | required | no |
| `--classifiers-dir DIR` | folder of classifiers, searched for --classifier before the settings' classifiers_dirs and classifiers/; repeatable | | no |
| `--decision-model ID` | decision model id | typesafe/jev-1.14 | yes |
| `--decision-provider {openai,openrouter}` | decision API dialect | from the model id | yes |
| `--decision-endpoint URL` | decision endpoint URL | the provider's | yes |
| `--force` | ask about every chunk again instead of reusing the stored answers | | no |
| `--concurrency N` | parallel requests | 16 | yes |
| `--open-items N` | items open at once, sharing the --concurrency requests; no effect on a single item | 1 | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### classify entries

`--classifier` and `--input` are required, and the classifier's unit must be
`entry`.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | output folder or chronominer.sqlite whose entries to classify; subfolders included | | no |
| `--classifier NAME\|PATH` | classifier: a file path, a file name in the classifier folder without .json, or the name field of a classifier there | required | no |
| `--classifiers-dir DIR` | folder of classifiers, searched for --classifier before the settings' classifiers_dirs and classifiers/; repeatable | | no |
| `--schemas-dir DIR` | folder of schemas, searched for the classifier's schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--decision-model ID` | decision model id | typesafe/jev-1.14 | yes |
| `--decision-provider {openai,openrouter}` | decision API dialect | from the model id | yes |
| `--decision-endpoint URL` | decision endpoint URL | the provider's | yes |
| `--force` | ask about every entry again instead of reusing the stored answers | | no |
| `--concurrency N` | parallel requests | 16 | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### classify documents

`--classifier` and `--input` are required, and the classifier's unit must be
`document`. `classify documents` also takes the image options of `extract`, as
`classify chunks` does.

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--input PATH` | text (.txt, .md), image or PDF file, or a folder of these | | no |
| `--type {auto,text,images,pdf}` | input type; auto takes the text, image and PDF files of a folder and detects a file's type by its extension | auto | yes |
| `--select EXPR` | select items by number (1,3), range (1-5) or name search | | yes |
| `--all` | process every discovered item | | yes |
| `--files LIST` | comma-separated paths of files relative to the input folder | | no |
| `--recursive`, `--no-recursive` | search the subfolders of the input folder | off | yes |
| `--output DIR` | output folder whose chronominer.sqlite holds the answers | beside the input | yes |
| `--beside-input` | use the chronominer.sqlite beside each input | | no |
| `--layout {flat,mirror}` | output folder layout: flat (every output in the output folder) or mirror (the input folder tree) | flat | yes |
| `--chunking {auto,line-ranges,adjust}` | text chunking of items the store does not hold: auto (by --chunk-tokens) or line-ranges (the input's {stem}_line_ranges.txt, which must exist); adjust is refused | auto | yes |
| `--chunk-tokens N` | target tokens per text chunk under --chunking auto | 3500 | yes |
| `--model NAME` | model whose tokenizer counts the chunk tokens and whose image presets size the pages of items the store does not hold | gpt-6-luna | yes |
| `--classifier NAME\|PATH` | classifier: a file path, a file name in the classifier folder without .json, or the name field of a classifier there | required | no |
| `--classifiers-dir DIR` | folder of classifiers, searched for --classifier before the settings' classifiers_dirs and classifiers/; repeatable | | no |
| `--decision-model ID` | decision model id | typesafe/jev-1.14 | yes |
| `--decision-provider {openai,openrouter}` | decision API dialect | from the model id | yes |
| `--decision-endpoint URL` | decision endpoint URL | the provider's | yes |
| `--force` | ask about every document again instead of reusing the stored answers | | no |
| `--concurrency N` | parallel requests | 16 | yes |
| `--open-items N` | items open at once, sharing the --concurrency requests; no effect on a single item | 1 | yes |
| `--dry-run` | plan without API calls or writes | | no |
| `--json` | print one JSON summary line on stdout | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

### ui

| Flag | Description | Default | In `defaults:` |
| --- | --- | --- | --- |
| `--schemas-dir DIR` | folder of schemas, searched for --schema before the settings' schemas_dirs and schemas/; repeatable | | no |
| `--settings FILE` | alternate settings file | config/settings.yaml | no |

## Exit Codes and JSON Summary

| Code | Meaning |
| --- | --- |
| 0 | every item completed or, under `--batch`, was submitted, or nothing was left to do |
| 1 | an item failed (refused items included), another run leases an item (the final message names each blocked item with its reason and a lease with its expiry; an item waiting for a batch is named but does not change the exit code), a repaired chunk stayed unrepaired, a batch failed or waits unresolved, `batch check --wait` reached `--wait-hours` with batches pending, a cancellation failed, a file could not be rendered or its document was held by another run, `drop` refused a document, a `classify` request failed or a document to classify was refused or leased, or an unexpected error |
| 2 | usage or configuration error: invalid flags or settings, an unknown schema, an unset API key variable (outside a dry run), a provider without a batch API under `--batch`, a model without image input for image or PDF items, no items in the input, a folder of several items without `--all`, `--select` or `--files`, a `--select` or `--files` that matches no item or stored document, a missing input path or folder, no store at the `drop` input, two inputs that share one output, an unknown classifier or one of another unit, `classify --chunking adjust`, a missing line-ranges file under `classify --chunking line-ranges`, a line-ranges file with context lines under `ranges adjust` or `--chunking adjust`, no document to classify, a database without schema version, newer than the tool, unreadable or due a schema step while another run holds a lease |
| 3 | stopped: a provider serves no further calls of the run (`extract`, `ranges adjust`, `repair`, `classify`); the run ends at once, the chunks, ranges and documents it did not reach stay as they were and a rerun resumes them; the error line names the reason and what was left, and the code wins over 0, 1 and 4 |
| 4 | A chunk in `extract` timed out on every attempt. The run stores the other chunks and reports each timeout with the input and chunk number (see [Chunk timeouts](#chunk-timeouts)). This code takes precedence over 1. |
| 130 | interrupted (Ctrl+C, or Ctrl+Break on Windows) |

Each command's `--help` lists its own exit codes. Progress, warnings and errors go to
stderr, in color only on a terminal and when `NO_COLOR` is unset or empty. With
`--json`, stdout carries exactly one JSON line on every exit, errors and interrupts
included; `ui` writes none. Every line starts with `dry_run`, true whenever
`--dry-run` was given. Every field listed for a command is present on every exit path,
zero where nothing ran, unless stated otherwise.

| Command | Fields |
| --- | --- |
| `extract`, `ranges generate`, `ranges adjust` | `items_total`, `items_complete`, `items_failed`, `items_skipped`, `items_blocked`, `items_submitted`, `outputs`, `usage`, `stopped` |
| `batch check` | `command` (`check_batches`), `finalized`, `pending`, `failed`, `unresolved`, `submitted`, `complete`, `outputs`, `usage`; the booleans `adopted` with `--adopt` and `abandoned` with `--abandon`; with `--wait`, `polls` (checks made), `waited_seconds` and `stopped` (`settled`, `timeout`, `interrupted`, `error`, or null before the first check) |
| `batch cancel` | `command` (`cancel_batches`), `cancelled`, `failed` |
| `repair` | `command` (`repair`), `repaired`, `failed`, `usage`, `stopped` |
| `render` | `command` (`render`), `databases`, `documents`, `written`, `unchanged`, `kept`, `stale`, `skipped`, `outputs` |
| `drop` | `command` (`drop`), `dropped`, `refused`, `deleted_files`, `kept_files` |
| `classify chunks`, `classify entries`, `classify documents` | `command` (`classify`), `unit`, `classifier`, `items_total`, `items_classified`, `items_refused`, `items_blocked`, `items_failed`, `items_skipped`, `units_asked`, `units_reused`, `outputs`, `usage`, `stopped` |

`items_total` counts the items processed (on a plan error, those the run would have
processed), `items_skipped` the complete, unstored and blocked items and those of which
`extract --pages` selects no chunk (each named in a warning), `items_blocked` the
blocked items among them (those another run leases exit 1; those waiting for a batch
do not; `ranges` commands count a held file as failed, so it stays 0 there),
`items_submitted` the items whose chunks wait in batches for `batch check`
(`--batch`; they count neither complete nor failed), and `outputs` the absolute
paths written, the databases last. An item whose selected chunks all succeeded
while chunks outside `--pages` remain pending or failed counts neither complete nor
failed; stderr reports it as left partial by `--pages`. `usage` holds the tokens of
each role that made calls (`extract`, and `adjust` for boundary decisions) and their
sum under `total`, each as `input_tokens`, `output_tokens`, `total_tokens`,
`cached_tokens` and `reasoning_tokens`, also after an interrupt. A successful dry run
adds `to_process` (each item's `name`, `type`, resume `state`, `chunking` (`auto`,
`line-ranges`, `adjust`, or `pages` for an image or PDF), `chunks` (from the
line-range file, for `adjust` before the boundaries move, the stored chunks or the
pages; null where only the tokenizer could count them, which a dry run does not
load, or when a file cannot be read or decoded, with the reason in `chunks_error`),
the `line_ranges` file and the `context_file` it reads, each null when none was
found, and the
`context_source` (`explicit`, `file`, `folder`, `default`, or null without context);
stderr gives the same per item), `skipped`,
`unstored`, `blocked` and `refused` (`name` and `reason`), and `spec`, which maps
every field of the effective run specification, such as `model.model`, to its
`value` and `source` (`flag`, `settings`, `default` or `resolved`, described under
[Settings File](#settings-file)); the ranges commands add `to_process` and `spec`
only. `run.open_items` appears in `spec`, and in the spec the store records with the
run, only above 1.

`stopped` is null unless a provider stopped the run (exit code 3); it then holds the
type and message of the error that stopped it. A stopped run counts the items it was
working on and the items it did not open neither complete nor failed. Their finished
chunks are stored and rendered, their leases are released, and a rerun resumes the
rest.
A stopped `repair` leaves the chunks it did not reach pending, so an `extract` run of
the document resumes them, and its later documents keep their failed chunks for the
next `repair`. The `stopped` field of `batch check --wait` is a different field,
described below.

For `batch check`, the first four count submissions by outcome (`unresolved`: waiting
for `--adopt` or `--abandon`), `submitted` the submissions a check opened (always 0,
since a check only collects), `complete` the finalized documents left with no pending
or failed chunk, `outputs` the files rendered and `usage` the tokens of the finalized
results under `extract`; a check that finalizes a failed chunk exits 1. For
`render`, `kept` counts files changed outside the tool and left alone, `stale` files
that could not be replaced and `skipped` documents another run holds. For `drop`,
`dropped` names the documents deleted (in a dry run, those it would delete),
`refused` lists each document left in place as `doc_id`, `name` and `reason`,
`deleted_files` the files removed and `kept_files` each file left in place as `path`
and `reason`. For `classify`, the `items_` fields count documents: `items_refused`
those whose input changed since the store recorded it, `items_blocked` those another
run leases (both exit 1), `items_skipped` those with nothing to ask (an unfinished
extraction, no entries, or a `--pages` that selects no chunk); `units_asked` counts
the units asked about, `units_reused` those whose stored answers were kept, `outputs`
the databases written and `usage` the decision-model tokens under `classify`. A dry
run counts the units it would ask about and reuse, and adds `targets` (each
document's `name`, `document`, `state`, `reason`, `units_asked` and `units_reused`)
and `spec`.

When the environment variable `CHRONO_HEARTBEAT_FILE` names a file, `extract` and `batch
check --wait` also write their progress there as one JSON object for a job launcher:
`units_done` of `units_total` `unit_label`, `eta_seconds` and `updated_at` (ISO 8601,
UTC). An extraction counts the chunks of the open items and names the position of the
item opened last (`chunks processed, item 3/12`); its ETA, from the chunk rate, is given
only during the last item and is null otherwise. A wait counts the submissions finished
of those it has seen (`batches`) before each sleep. The file is replaced at most every
15 seconds, and a write that fails is skipped without affecting the run.

### Chunk timeouts

A chunk gets the error type `call_timeout` when every attempt
(`retry.timeout_attempts`) exceeds the read timeout `timeouts.request`.
This yields exit 4 for `extract` and exit 1 for synchronous `repair`. A
connection or pool timeout, a call exceeding `retry.page_timeout` or a proxy
returning a 5xx error can instead make `extract` exit 1.

An unchanged retry sends the same request with the same deadline. Increase
`timeouts.request` within the proxy's time limit, or lower `--reasoning-effort`.
Resume to retry failed chunks and keep finished ones. To change the size of
stored chunks with `--chunk-tokens` or new line ranges, select only the affected
input with `--files` and use `extract --force`. This resets all its chunks and
entries, even outside `--pages`.

## Guided UI

`chronominer ui` asks first for the task, one of the commands above. An extraction
then asks for the input, the type and, for a folder of several items, `Which items?`
(all, by number or range, by name search, or from the list), then chunking, the units
to extract (`Which pages?`, `Which line ranges?` or `Which chunks?`: all, or a range in
the `--pages` syntax), output and formats, model, prompt and context (response
format, schema, context and context image), page images, the decision-model
pre-pass (its model, API and endpoint only when it is on) and the run options, whose
`Parallel requests:` is asked only for a synchronous run; a step appears only for the
inputs that use it. The context is `Automatic (sidecar)`, with a fallback for items
without a sidecar, `Topics as text`, `A text file` or `None`. Every list offers Back,
a text or path prompt takes `<` as Back, settings defaults are preselected, and
answers act like flags over them; an input that holds nothing to process asks for the
path again. The review screen marks settings defaults with `(s)`, names on its
`access` line how the model calls authenticate (the provider's API key variable),
shows the condition warnings, previews the plan without API calls and prints the
equivalent command. It offers Run, Edit a step, Copy command and quit, and Quit; Run
is withheld while the plan fails and while an API key variable the run needs is unset
(the review names it), though a dry run works without keys. The UI needs an
interactive terminal, else it exits with code 2; otherwise its exit codes are those
of the chosen task's command.

## Settings File

`--settings FILE` reads the named file, which must exist. Otherwise ChronoMiner reads
`config/settings.yaml` in the repository (gitignored), else the packaged
`chronominer/resources/settings.example.yaml`, and then logs one line asking you to
copy it. Every key is optional; unknown keys are an error that names the file and the
key. The example file:

```yaml
# ChronoMiner settings: machine values and optional run defaults.
#
# Copy this file to config/settings.yaml in the repository (gitignored) and
# edit the copy, or pass another file with --settings FILE. Every key is
# optional; a missing key keeps the value shown here. Unknown keys are errors.
# Relative paths resolve against the current directory.

# Environment-variable NAMES that hold each provider's API key (never the key).
api_keys:
  openai: OPENAI_API_KEY
  anthropic: ANTHROPIC_API_KEY
  google: GOOGLE_API_KEY
  openrouter: OPENROUTER_API_KEY

# Named OpenAI-compatible endpoints, selected with --endpoint NAME.
endpoints: {}
#  example:
#    base_url: https://your-endpoint.example.com/v1/
#    api_key_env: YOUR_ENDPOINT_API_KEY
#    supports_vision: true   # the model accepts images
#    supports_schema: false  # the API enforces JSON schemas

# HTTP timeouts in seconds. request is the read timeout; 900 s suits the
# OpenAI flex tier, which may queue requests.
timeouts:
  request: 900
  connect: 10
  write: 30
  pool: 30

# Client-side rate limits per provider as [max_requests, window_seconds].
rate_limits:
  - [120, 1]
  - [15000, 60]
  - [15000, 3600]

# Retries of failed API calls (429, 5xx, timeouts, connection errors).
retry:
  max_attempts: 8         # every call, the first included
  timeout_attempts: 3     # calls that end in a timeout (billed, no usage)
  validation_attempts: 1  # calls that return unparseable structured output
  min_input_tokens: 0     # retry image requests reporting fewer input tokens
  # Wall-clock limit of one chunk across all attempts: auto (request timeout
  # times timeout_attempts plus 300 s), off, or seconds.
  page_timeout: auto

# Pacing of the --concurrency workers (the LLM chunk requests).
concurrency:
  delay_between_tasks: 0  # seconds each worker pauses before its next request

# Long-side limit in pixels of OpenAI pages sent at original detail; null
# keeps the model's default (3000 for gpt-6-luna, none for other models).
images:
  original_max_side_px: null

# Provider prompt caching of the static prompt (instructions, schema, context).
prompt_caching:
  enabled: true
  anthropic:
    ttl: 5m  # 5m or 1h
  openai:
    prompt_cache_retention: null  # or 24h: documented models; GPT-5.6+ get ttl 30m
  openrouter:
    anthropic_cache_control: true

# Decision models: the --decisions pre-pass (chunk relevance, skips) and classify.
decisions:
  image_max_px: 768       # longer side of the page images sent
  pages_per_request: 20   # classify: most images in one request
  timeout_s: 120
  thresholds: {}          # request fingerprint: relevance below which apply skips

# Folder of the state files of extensions; '' means ~/.chronominer.
state_dir: ''

# Log folder, or a file ending in .log; '' writes logs/application.log in the
# repository.
logs_dir: ''

# Folders of schemas and classifiers, searched in order after the
# --schemas-dir and --classifiers-dir folders and before the repository's
# schemas/ and classifiers/. A file shadows the repository's file of the same
# name; a name found in two such folders (flag or settings) is an error.
schemas_dirs: []
classifiers_dirs: []

# Run defaults keyed by option name (flags override them), for example:
# defaults:
#   model: gpt-6-luna
#   reasoning_effort: xhigh
#   service_tier: default
#   formats: [csv]  # chronominer.sqlite and {stem}_output.json are always written
#   layout: flat
#   chunk_tokens: 3500
#   concurrency: 16
#   batch: false
#   fallback_context: none  # inputs without a sidecar: topics as text or a file
```

A failed call waits 2 s, doubled per retry, plus up to 1 s of jitter, at most 120 s, a
server's `Retry-After` included. A chunk whose requests time out
`retry.timeout_attempts` times, or whose call runs past `retry.page_timeout`, fails
without further retries; when all those timeouts were read timeouts, `extract` exits
4. The `defaults:` block takes the
option names of the `extract` table; the other commands use the defaults of the
options they share with it. Options that only the command line sets and invalid
values are errors there.
Precedence is flag (or wizard answer), then settings default, then code default;
`--dry-run --json` prints the source of each value, and the database records the
effective spec of every run. In the dry run's spec an unset output limit, response
format and (for image inputs) image option shows the value the requests use, with
source `resolved` (the preset of new documents; a resumed document keeps the image
settings it was started with), and a provider other than OpenAI shows no service
tier. Dry runs write no log file.

## Providers and Response Formats

The provider comes from `--provider`, else a `provider:` prefix on the model name
(`anthropic:claude-sonnet-5-5`), else the provider rules of the shared capability
table, so that a model runs on the provider its capabilities are resolved for:
Google's `models/` prefix, `gemini` and `gemma` are Google, a `vendor/model` name is
OpenRouter, `claude` is Anthropic, the GPT, o-series and `whisper` names are OpenAI,
and bare `llama`, `mistral`, `mixtral`, `qwen` and `deepseek` names are OpenRouter;
any other name runs on OpenAI. A provider set at a higher precedence level than a
model of another provider is an error. `--endpoint NAME` selects an endpoint from
`endpoints:` and implies provider `custom`; the endpoint declares whether its model
takes images (`supports_vision`) and whether its API enforces JSON schemas
(`supports_schema`).

`--response-format schema` sends the selected schema with the request, and `json` puts
it into the prompt and validates the answer's required keys with retries; both work on
every provider. Unset, a model with structured output (or an endpoint with
`supports_schema`) uses `schema`, any other `json`; a requested `schema` on a model
without structured output falls back to `json` and logs a warning, while a custom
endpoint keeps the requested format. In both formats an answer that holds no JSON
object (a bare number, plain text) fails its chunk, in synchronous and batch runs.
OpenAI receives the schema as a strict `text.format`, custom endpoints as a strict
`response_format`, Anthropic as a `json_schema` structured output with union types
reduced to one type, and Google as `response_schema`. OpenRouter receives a
`response_format` without `strict`, so enforcement depends on OpenRouter and the
routed model. `--openrouter-provider NAME` adds OpenRouter's routing object
`{"order": [NAME], "allow_fallbacks": false, "require_parameters": true}` as
`provider` to every model request, so one provider serves the run and a request
it cannot serve fails instead of going to another provider. Decision-model
requests (`--decisions`) go to OpenRouter's decision API, which the pin does not
reach. A given `--presence-penalty`, `--frequency-penalty`, `--top-k`, `--min-p`
or `--repetition-penalty` goes only where the model takes it: all five to
OpenRouter and custom endpoints, the two penalties and `top_k` to Google models
that take a temperature, `top_k` to Anthropic requests without thinking for such
models, and none to OpenAI, whose Responses API has no such parameters. Left
unset, none of them is sent, apart from the 0 penalties that the models with
penalty support (some OpenRouter models) receive already.

The model capability table in `chronominer/common/capability_table.py`, shared with
AutoExcerpter and ChronoTranscriber, feeds the resolver in
`chronominer/common/capabilities.py`. Its family rules follow the vendors' documentation
(read 24.12.2026): each record of `common/capability_facts.py` adds, drops or re-matches
a rule, or sets one of its fields, and names its source. The first rule matching the
lowercased model name sets image input, structured output, reasoning and the documented
effort levels, verbosity, sampling, the Flex tier and output limits. An unmatched name,
one the vendor does not document (`gpt-5.3`, `glm-flash-latest`), or one its vendor
marks as deprecated, retired or shut down (`gpt-4o`, `claude-sonnet-4-5`,
`gemini-2.5-pro`), gets a conservative profile without image input or structured output,
so a run on images or PDFs stops at planning.

An OpenRouter model takes image input, structured output, reasoning and its effort
levels, temperature, top-p and the context length from `common/openrouter_models.json`,
a copy of OpenRouter's model list read on 24.12.2026; the corrections in
`common/capability_facts.py` take precedence where the vendor documents something else.
A variant such as `:nitro` without an entry of its own takes the entry of its model, and
an id the copy lacks takes the rule its name matches. Output limits are not read from
the list. `uv run python -m chronominer.common.openrouter_catalog` renews the copy. As
the shared modules are pinned, the new copy goes to all three tools with their
manifests.

Synchronous calls and batch bodies send the same OpenAI options. The service tier
reaches OpenAI only (synchronous calls send it to reasoning models only), and `flex`
only the models OpenAI lists for Flex processing (GPT-6 and 6.1 but none from 6.2 on,
GPT-5.6, 5.5, 5.4 and 5.2 with the listed mini and pro variants); other models get no
tier, with one warning per run. An effort a model does not document becomes the next
level it does, or its highest, with one warning per run: for example `none` and
`minimal` become `low` on gpt-6-astra, gpt-6.1-sol, gpt-6.2-sol, gpt-6.2-astra and
gpt-6.3-astra, and Gemini `minimal` becomes `low` on Gemini 3.1 Pro and 3.7/3.8 Flash.
Claude Haiku 5.5, Opus 5, Sonnet 5 and Sonnet 5.5 stop thinking at `none`; Opus 5.5,
Opus 5.6, Sonnet 5.6, Fable and Mythos always think and get `low`. `xhigh` and `max`
reach Gemini Helium, Neon and Hydrogen as `xhigh`, other Gemini models as `high`. The
verbosity reaches the GPT-5 and GPT-6 reasoning models only; `chat-latest` is not a
reasoning model. A set `prompt_cache_retention` goes to the models documented for
extended retention, and GPT-5.6 and later get `prompt_cache_options` with a `30m` TTL
instead, in synchronous and batch requests alike; other models get neither. Unset image
options take the preset of the model's family (OpenRouter models that of the family
their name names, Claude, Gemini or OpenAI; other OpenRouter models the custom preset);
every family sends colour JPEG at quality 95:

| Family | `--dpi` | `--image-detail` | Format | JPEG quality | Grayscale |
| --- | --- | --- | --- | --- | --- |
| openai | native | original | jpeg | 95 | no |
| anthropic | native | auto | jpeg | 95 | no |
| google | 300 | high | jpeg | 95 | no |
| custom | 150 | high | jpeg | 95 | no |

An item whose pages are stored keeps the stored DPI, format, JPEG quality and
grayscale for every image option the run leaves unset, so it resumes under the
values it was started with. `native` renders each PDF page at the density of its
scan. At `original` detail, gpt-6-luna pages are limited to 3,000 px on the long
side; `images.original_max_side_px` in the settings sets this limit for every OpenAI
model. Gemini pages at `high` detail are fitted into 768x1536 px with white
padding; at `original` detail they keep their rendered size and go out at media
resolution `ultra_high` (2,240 image tokens from Gemini 3 on; Gemini 2 takes no
media resolution), and a page over Google's 20 MB limit fails. A `native` render,
like a numeric one, holds at most 24 megapixels, and a page rendered smaller for
that reason records the downscale reason `memory_guard`.

## Schemas

`--schema` resolves, in this order: an existing file path; the user folders, first
those of `--schemas-dir` (repeatable) and then the settings list `schemas_dirs`; the
`schemas/` folder of the repository. In a folder the argument names a file
`<name>.json`, or else a schema whose `name` field equals it
(`--schema PriceListEntries`). A file in a user folder shadows the file of the same
name in `schemas/`. A name that matches a schema in two user folders exits 2 with an
error naming both files; pass the file path instead or keep one of them. An unknown
name exits 2, naming the folders searched and the schemas available. Every command
that takes a schema (`extract`, `ranges adjust`, the `--schema` filter of `repair`
and `batch check`, the schema an entry classifier names, the guided UI's schema
lists) searches the same folders; `ui --schemas-dir DIR` passes the folders to the
UI and to the command it prints. The repository ships nine example schemas:

| Schema | Sources |
| --- | --- |
| `price_list_entries` | price lists, price currents and market tariffs: item, quantity, unit, price, currency, date, place |
| `wage_records` | payrolls and wage books: person, occupation, wage, period, currency, date, employer |
| `trade_records` | port books, customs records and merchant accounts: vessel or merchant, port, cargo, quantity, value, currency, date |
| `probate_inventories` | probate and estate inventories: decedent, occupation, date, place, currency, items with appraised values |
| `census_households` | census returns and population registers: household, person, age, sex, occupation, relation to head, address |
| `parish_register_events` | baptisms, marriages and burials: event type, date, parish, persons and roles, officiant |
| `bibliographic_catalogue_entries` | catalogues, bibliographies and book lists: author, title, place, publisher, year, format |
| `correspondence_metadata` | letters and letter calendars: sender, recipient, date, place, language, summary |
| `secondary_literature_pages` | scholarly books and articles, one entry per page: section, page type, main points, key terms, works cited |

Every example entry also has `source_page` and `notes`; in `secondary_literature_pages`,
`source_page` is the page number printed on the page summarized. To write your own
schema, copy one of these files: it holds `name`, `description` and, under `schema`, an
object with a boolean `contains_no_content_of_requested_type` and an `entries` array.
Each top-level property of the entry object becomes a column of the `entries` view and
of the CSV. Keep your schemas in a folder of your project and name it with
`--schemas-dir` or `schemas_dirs` to call them by name, or pass a file's path.
`schema_version`, a top-level text of the file, is reported with the outputs (see
[Output Contract](#output-contract)).

Specify conventions and placeholders in each field's description. The prompt
asks for values that the input supplies or directly implies, and for `null`
or the specified placeholder when the source lacks the information.

### Decision pre-pass

With `--decisions shadow` or `apply`, a decision model answers one question per
chunk still to extract before extraction: whether the chunk's text or page image
holds at least one entry of the kind the schema asks for. The question is built
from the schema's `name` and `description`; a top-level `decision_question` text in
the schema file replaces it. Page images go out downscaled to
`decisions.image_max_px`, and the relevance lands in the store's `chunk_decisions`
table and the `decision_probability` column of `chunks`. The decision model is
OpenAI's `/v1/decisions` (a model id without `/`) or OpenRouter's decision API (a
model id with `/`, the default `typesafe/jev-1.14`); it uses the provider's key
variable from the settings.

`shadow` only records. `apply` also skips the chunks whose relevance falls below a
threshold, marks them done with the outcome `skipped_irrelevant` and without
entries, and extracts the rest. A threshold holds only for the request settings it
was validated on: `decisions.thresholds` maps a request fingerprint (the hash of
tool, provider, model, endpoint, question and image settings) to the threshold, and
`apply` without an entry for the run's fingerprint records only and names the
fingerprint in a warning. `repair --skipped` extracts skipped chunks.

If the pre-pass fails, extraction continues with a warning and the affected
chunks lack a decision. Check for missing `decision_probability` values in
the selected rows of `chunks`. A rerun leaves finished chunks alone.

## Classifiers

A classifier is a JSON file of questions that a decision model answers about one
unit at a time; the format and its validation are documented in
`chronominer/common/classifiers.py`, shared with ChronoTranscriber. `--classifier`
resolves like `--schema`: an existing file path; the `--classifiers-dir` folders, then
the settings list `classifiers_dirs`; the repository's `classifiers/` folder. In a
folder it names a file `<name>.json` or a classifier whose `name` field equals the
argument, a user folder shadows `classifiers/` by file name, and a name found in two
user folders exits 2 naming both files. A question is a predicate, a choice, a score,
or the shared page-type choice (`page_types`, for chunks only). The repository ships
nine examples:

| Classifier | Unit | Asks |
| --- | --- | --- |
| `chunk_kind` | chunk | the page type of the shared taxonomy, `general` profile |
| `language` | chunk | the main language of the text |
| `document_type` | document | printed book, periodical or newspaper, manuscript or letter, account book or ledger, register or list, printed form or ephemera, or other |
| `commodity_group` | entry of `PriceListEntries` | the commodity group of the priced item |
| `occupation_sector` | entry of `WageRecords` | the economic sector of the paid work |
| `cargo_class` | entry of `TradeRecords` | the class of goods of the cargo |
| `goods_category` | entry of `ProbateInventories` | the main category of the listed goods, and whether they include luxury goods |
| `subject_class` | entry of `BibliographicCatalogueEntries` | the subject class of the publication |
| `letter_topic` | entry of `CorrespondenceMetadata` | the main topic of the letter |

`classify chunks` asks a chunk classifier about each chunk of the input items, cut
as `extract` cuts them, and writes nothing to the extraction: a document the store
holds keeps its stored line ranges, a text the store lacks is cut in memory under
`--chunking auto` or by its `{stem}_line_ranges.txt` under `line-ranges` (missing:
exit 2, naming `ranges generate` and `ranges adjust`), and `--chunking adjust` is
refused. Pages are rendered by the extraction's page sources and sent as JPEG of at
most `decisions.image_max_px` on the longer side. `classify entries` asks an entry
classifier about each entry of the finished documents (no pending chunk) whose run
used the classifier's `schema`, sending the entry's `fields` as JSON; it leases each
document while it asks, and a document another run leases is blocked.
`classify documents` asks about each item once, from its leading text chunks up to
the classifier's `selection.max_tokens` (default 20,000) or its first
`selection.first_pages` pages (default 10, at most `decisions.pages_per_request`).
A classifier's `per_request` units go into one request; entries of different
chunks never share one.

Classification is shadow only: it never changes, skips or gates an extraction.
Every answer is one row of the `classifications` view (see [Store](#store)). A
request whose units all have stored answers for the same request fingerprint
(decision model, dialect, endpoint, classifier and page image settings), input and
content is reused instead of asked again and recorded once more under the current
run; `--force` asks again. An item whose stored document records another input
content is refused (exit 1) until it is extracted again. Database triggers make the
answers about a chunk's entries stale whenever any writer extracts the chunk again,
resets, flags or deletes it, so the next `classify entries` asks about them again,
and make a document's chunk answers stale when its stored chunk layout changes; an
older ChronoMiner refuses a database with these triggers.

## Inputs and Chunking

With `--type auto`, a folder yields the text, image and PDF files directly in it, and
with `--recursive` those of every subfolder too, in natural order. A file's type comes
from its extension; a file of no known type is text. `--type text`, `images` or `pdf`
keeps the files of that type. Every command that reads input folders (`extract`,
`ranges`, `classify chunks` and `classify documents`, the wizard) leaves out:

- Mabillon's `.mabillon` working folders, at any depth;
- the output folders `output` and `*_outputs` (case ignored) directly in the input
  folder;
- folder links and junctions;
- the files the tool reads or writes beside an input: `{stem}_extract_context.*`,
  `{stem}_adjust_context.*`, `{stem}_line_ranges.txt`, `{stem}_output.json`,
  `{stem}_output.csv`, and `chronominer.sqlite` with its `-journal`, `-wal` and `-shm`
  files.

Two inputs that would take one document name in one output root, or write one
`{stem}_line_ranges.txt` (`a.txt` and `a.md` in one folder), stop the command at
planning with exit code 2, and the error names both. An image is one chunk and a PDF
has one chunk per page. A text is cut into line ranges by `--chunking`:

| `--chunking` | Chunks of a text |
| --- | --- |
| `auto` | ranges of about `--chunk-tokens` tokens, cut in memory |
| `line-ranges` | the ranges of `{stem}_line_ranges.txt` beside the input, written from `--chunk-tokens` when missing |
| `adjust` | the same file after the model has moved its boundaries to entry boundaries, as `ranges adjust` does; the file is rewritten in place beside the input, also when `--output` names another folder |

A chunk grows line by line until the next line would pass `--chunk-tokens` (counted
with the model's tiktoken encoding, else `cl100k_base`). `--pages` selects chunks by
their 1-based position: PDF pages, or the line ranges of a text; such a run leaves the
document partial. `--context` takes topics as text or a path to a text file: a path
to an existing file is read, anything else is the context. With `--context auto`, an
item's context is `{stem}_extract_context.txt` beside the file, else
`{folder}_extract_context.txt` beside its folder, else `--fallback-context` (or
`fallback_context` in `defaults:`); without one the item has no context.
`--context-image auto` looks for `{stem}_extract_context.{png,jpg,...}` the same way,
else for `context/extract_context.{png,jpg,...}` in the repository. The context image
is sent before every chunk, synchronously and in batches, to every model that takes
images (`supports_vision`), whatever the provider; for a model without image input it
is skipped with a warning in the log. A chunk fails without a request when an image of
the request, the context image included, exceeds the payload limit of the model's
family (OpenAI 50 MB, Anthropic 10 MB, Gemini 20 MB) or when a Gemini request's
images and prompt text together exceed 20 MB.

The prompt applies the extraction context to every entry. Write the context
as rules that hold across the source. The tool warns when the context exceeds
4,000 characters.

## Line Ranges

`ranges generate` writes `{stem}_line_ranges.txt` beside every text file of its input;
a text that yields no range fails and keeps its stored ranges and file. Each line
holds one range as `(start, end)`, 1-based and inclusive. The file is an input: you
can edit it by hand, and `--chunking line-ranges` extracts one chunk per
range.

A line that begins with `context` names context ranges for the range above it:
lines from elsewhere in the same text that the model needs to read the chunk, such
as the heading of a group split across several chunks or the entry a "the same"
refers to. Several context lines of one range add up. Context lines belong to files
written by rule and read by `--chunking line-ranges`. `ranges adjust` and
`extract --chunking adjust` refuse a file that holds one (exit code 2), and
`ranges generate` and the store's renderings write none.

```text
(1, 40)
(41, 120)
(121, 180)
  context (41, 42), (95, 95)
```

Each request sends the context lines in a text block ahead of the chunk, every range
in a `<context lines="start-end">` element, after one fixed sentence saying that they
come from elsewhere in the document and give no content to extract. They change
neither the lines a chunk covers nor the number of chunks; their lines yield entries
only through the chunk that holds them. `_output.json` lists them per record
as `context_ranges`, and the stored request holds the text that was sent. A document
whose sent chunks recorded other context ranges than the file now gives them is
refused like one whose ranges changed (`--force` extracts it again), by the run and
not yet by the plan or a dry run. A chunk counts as sent once it is done, has a
stored response or belongs to a batch the provider accepted or may have accepted; a
chunk not yet sent takes the current context ranges. A chunk without text counts as
sent in such a batch too, since the store does not record which chunks of a
submission carried a request. A complete document keeps its
chunks and is skipped without a warning, as it is after a change of its ranges. Older
versions skip a context line with a warning and read the ranges.

`ranges adjust` asks the model, for each range, where the entries of the schema
begin in a window of `--context-window` lines around the range start, and moves,
keeps or deletes the boundary. While the model asks for more context, the window
doubles, up to 64 times its first radius on each side. A range whose entry start lies
beyond the last window, or whose nearest entry start lies past its end, sits inside an
earlier entry: when a scan of its interior also finds no start, it is merged into the
range before it (unit outcome `merged`) instead of keeping a cut inside the entry. One
range absorbs at most three merged ranges. Merges and deletions wait until every range
holds a decision; a range whose model calls all failed holds none until a later run
decides it. A marker that matches several lines resolves to a line it begins before a
line that only mentions it. Each decision is stored at once, and the file is then
rendered again from the store. A file the store rendered last,
or whose ranges equal the stored starting ranges, resumes the stored decisions; any
other file (written anew or edited) is a new starting point, as `--force` and changed
adjust settings are. A range whose model calls all failed is decided again by the
next run. Both commands record the ranges in the `chronominer.sqlite` beside the text
file; `extract --chunking adjust` runs the same adjustment in the database of the
extraction. The adjust context follows the lookup of
[Inputs and Chunking](#inputs-and-chunking) with the suffix `_adjust_context.txt`;
under `extract --chunking adjust` a `--context` text or file and the
`--fallback-context` serve the boundary decisions too.

### Checking adjusted ranges

A token cut can fall inside an entry. To check boundaries before extraction,
run `ranges adjust` separately. Both adjustment commands rewrite the range
file beside the input. The final layout removes overlaps and closes gaps
between retained ranges while preserving deletions.

1. Describe the actual entry openings in the adjustment context. If the
   template says that an imperative begins an entry but the source uses a
   title followed by instructions, explain that the title starts the entry
   and an imperative inside it does not. For long entries, a wider initial
   window such as `--context-window 24` can save repeated requests.
2. Check the `ranges` view for failed or missing decisions. A generated
   range can have status `done` before it has an `adjusted_start`. Read
   the first nonempty line at every retained start in the final file. If it
   falls inside an entry, correct the context or widen the window and repeat
   the adjustment. Check any range left separate after the merge limit.
3. Add any `context` lines to the final ranges. Run `extract` with
   `--chunking line-ranges --dry-run --json` and check `line_ranges` and
   `chunks` for each item. After extraction, compare the `context_ranges`
   of each record in `_output.json` with the intended context.

## Output Contract

For a folder input `in/` holding `prices.txt` and `sub/book.pdf`, `--output out`
writes:

```text
--layout flat (default)   out/prices_output.json, out/book_output.json
--layout mirror           out/prices_output.json, out/sub/book_output.json
--beside-input            in/prices_output.json, in/sub/book_output.json
```

The database `chronominer.sqlite` lies in the output root: the output folder for both
layouts (`out/chronominer.sqlite`), or each input's own folder with `--beside-input`
(`in/chronominer.sqlite` and `in/sub/chronominer.sqlite`). A single-file input
`in/sub/book.pdf` writes `out/book_output.json` under either layout, and
`in/sub/book_output.json` beside the input, the default without `--output`. Two inputs
whose outputs would share one path (`a/list.txt` and `b/list.txt` under `--layout
flat`) stop the run at planning with exit code 2; use `--layout mirror` instead.

`{stem}_output.json` is always written once a chunk is done or failed, as
`{"_chronominer_metadata": {...}, "records": [...]}`. Each done chunk is one record,
in chunk order: `custom_id`, `chunk_index` (1-based), `chunk_range` (`[start, end]` of
a text chunk, else null), for a chunk sent with context ranges `context_ranges`
(`[[start, end], ...]`), `response` (its `output_text` is the answer as received)
and, for an image or PDF page, `image_provenance`. `_chronominer_metadata` holds
`schema_name`, `schema_version`, `schema_sha256`, `model_name`, `chunking_method`,
`total_chunks`, `timestamp`, `version` and, when known, `partial`, `failed_chunks`,
`batch_tracking` and further run metadata. `render` keeps a file into which another
tool wrote metadata.

`schema_sha256` is the SHA-256 the store records for the schema text the document
was extracted with, and `schema_version` the top-level `schema_version` of that text,
as a string; both are read from the store when the file is rendered. A document
without a recorded hash, or whose schema text the store lacks, has neither key, and
a schema without `schema_version` gives `schema_sha256` alone. A run that resumes a
document without a recorded hash but with done chunks records its hash and marks the
document `schema_unverified: true`, since the schema of those chunks is unknown. Such
a document has neither key until a `--force` run, which extracts every chunk again,
removes the mark. Older outputs gain the keys at their next `render`, except a file
edited outside the tool, which `render` keeps.

`--formats csv` adds `{stem}_output.csv`: one row per entry, columns in the order of
the schema's entry object, an object field as one column per property named with dots
(`place.town`), lists of scalars joined by `"; "` and other nested values as JSON. The
file is UTF-8 with a byte-order mark and holds the header alone when the document has
no entries. `{stem}_line_ranges.txt` is the third rendered view, re-rendered from the
range units of a text. The context sidecars `{stem}_extract_context.{txt,png}` and
`{stem}_adjust_context.txt` are inputs and are never written.

## Store

Every output root holds one `chronominer.sqlite`, written by every run: the runs with
tool version and effective spec, the prompt and schema texts, the documents and their
units, every provider attempt verbatim, the parsed entries, the batch submissions and
the registry of rendered files. Readers outside the tool use the documented views,
which stay stable; the tables behind them may change.

| View | One row per | Columns |
| --- | --- | --- |
| `entries` | extracted entry of a done chunk, by document, chunk and entry | `document`, `chunk_index`, `entry_index`, `schema`, `model`, `provider`, `run_id` |
| `chunks` | chunk unit, by document and chunk | `document`, `chunk_index`, `source_index`, `label`, `status`, `model`, `provider`, `usage`, `output_text`, `error`, `error_type`, `custom_id`, `stale`, `run_id`, `outcome`, `decision_probability` |
| `ranges` | line range of a text, by document and range | `document`, `range_index`, `original_start`, `original_end`, `adjusted_start`, `adjusted_end`, `should_delete`, `status` |
| `classifications` | current answer of a classifier question about one unit | `document`, `doc_id`, `unit`, `locator`, `ordinal`, `input_sha256`, `content_sha256`, `request_sha256`, `classifier`, `classifier_version`, `classifier_sha256`, `question`, `kind`, `value`, `probability`, `probabilities`, `refusal`, `model`, `dialect`, `fingerprint`, `run_id`, `created_at`, `reused` |

A document is named by its `{stem}_output.json` path relative to the output root,
without that suffix (`sub/book`). In `entries`, one column per top-level field of the
schema's entry object sits between `schema` and `model`, typed TEXT, INTEGER or REAL
(booleans as 0 or 1, objects and lists as JSON text); a field named like a fixed
column appears as `field_<name>`. Field columns are added when a schema first writes
entries, and the fields of other schemas are NULL. In `chunks`, `chunk_index` is
1-based, `source_index` the line range (`start-end`), image name or 0-based PDF page,
`status` `pending`, `done` or `failed`, `outcome` `ok`, `no_content`, `unparsed`,
`failed` or `skipped_irrelevant` (skipped by `--decisions apply`),
`decision_probability` the relevance the decision pre-pass gave the chunk (NULL
without one), and `usage` JSON token counts
(`input_tokens`, `output_tokens`, `total_tokens`, `cached_tokens`,
`reasoning_tokens`, in synchronous and batch rows alike). In `ranges`,
`range_index` is 1-based, `original_start` and `original_end` are the starting bounds,
and `adjusted_start`, `adjusted_end` and `should_delete` (0 or 1) hold the boundary
decision of `ranges adjust` or `--chunking adjust`, NULL for a range without one.
`classifications` shows, per document, unit, locator and classifier, the latest
answer to each question of the classifier's latest revision, leaving out stale
answers and those of a document whose input changed. Its units: `chunk` (locator
`lines 120-180`, `page 3` or the image file name; `ordinal` the `chunk_index` at
classification time, so join chunk answers on `document` and `locator`, not on
`ordinal`; a change of the stored chunk layout makes them stale),
`entry` (locator `chunk_index:entry_index`, as in `entries`; `ordinal` the
`chunk_index`; `doc_id` set) and `document` (locator `document`, `ordinal` 0).
`value` is a choice's value or a score's expected 0-based level, `probability` a
predicate's probability, the chosen value's or a score's confidence,
`probabilities` a JSON object by value or level label, and `refusal` the reason
the model declined (the answer columns are then NULL); `reused` is 1 for an answer
kept from an earlier run. Open the database read-only and close it after the
query, so a running extraction never waits on the reader:

```python
import sqlite3
from pathlib import Path

database = Path("out") / "chronominer.sqlite"
connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
try:
    rows = connection.execute(
        "SELECT chunk_index, entry_index, item, price FROM entries "
        "WHERE document = ? ORDER BY chunk_index, entry_index",
        ("list",),
    ).fetchall()
finally:
    connection.close()
```

If a read fails with "attempt to write a readonly database" after an interrupted run,
run `chronominer render --input <folder> --dry-run` on the output folder to roll back
the journal.

`render` rewrites the files of every document in the databases at or below `--input`
without model calls, in the formats each document was rendered in unless `--formats`
names others. A file that matches neither its recorded hash nor the new rendering was
edited and is kept unless `--force` is given; a file that cannot be replaced is marked
stale while its units stay stored (exit 1).

A database without schema version is not a ChronoMiner store; it, a newer one and an
unreadable one exit 2 in every command and are left as they are.

`drop` deletes the selected documents of one store with their chunks, line ranges,
responses, entries and run metadata, so the next extraction processes them from the
start; runs and batch submissions stay recorded. It deletes a document's rendered
files (`_output.json`, the CSV and a `_line_ranges.txt` the store rendered) whose
contents still match a recorded hash. A file changed outside the tool, missing,
unreadable or still recorded for a document that stays is kept and named; a kept
`_output.json`, or a kept CSV in the formats of a run, makes that run list the item
as `unstored` and skip it until the file is moved away. A document
that another live run leases, or whose chunks a submitting, submitted or unresolved
batch holds, is refused and left as it is (exit 1); the others are dropped.
`--dry-run` lists the same outcome without changing anything.

## Batch Processing

`--batch` submits the chunks of an extraction to the batch API of OpenAI, Anthropic or
Google; OpenRouter and custom endpoints have none. The chunks of a document are
rendered and submitted in slices of at most 64 MiB of image data or text, so a long
document becomes several batches. A slice is split further by the provider's count
and byte limits, and each part becomes one submission in the database, committed
before the upload. A refused or unresolved part ends the document's submission; the
chunks after it are not rendered and stay pending.

`batch check` finds the databases below `--input`, finalizes every finished batch
into the store, renders the affected documents and deletes the batch's files at the
provider; failed requests become failed chunks for `repair`, and so do refusals,
content-filter stops and answers cut at a token limit. A submission whose
create got no confirmed response, or that a killed process left without a provider
batch ID, is unresolved, and its chunks are never resubmitted automatically. OpenAI
and Google batches name their submission and are adopted when exactly one matches.
Anthropic batches do not: `batch check` lists the candidates created around the
submission, and `--adopt BATCH_ID` or `--abandon SUBMISSION_ID` settles it.
`--abandon` also gives up a submitted batch whose results cannot be read (for example
one the provider cannot find); the batch is not cancelled, and a run submits its
chunks again.

Run `--adopt` or `--abandon` once, directly. A wrapper that retries a command
could repeat the decision. Before giving up a submission, check its status
with the provider to avoid paying twice for the same chunks.

`extract --batch` followed by `batch check --input DIR --wait` submits and collects in
one job. The wait checks again every `--poll-minutes` until no submission is pending
and starts no check after `--wait-hours`; a check that is running then finishes. A
submission stays pending while its batch runs and while another run holds one of its
documents. Failed and unresolved submissions do not keep the wait going, while a
provider error that is retried counts as pending. The limit is soft: OpenAI and
Anthropic expire a batch after 24 hours and Google after 48, a check finalizes an
expired batch as failed, and the wait then ends on its own; the limit bounds a wait
whose checks cannot read the batch statuses. The wait sleeps between checks without
holding a lease, so other runs can work the same folder, and each check records a run
in the database. It writes one line
before each sleep, such as `Waiting for batches: 4 pending; next check at 14:45
(check 3; 0.50 of 50 h).`, and one at the end, such as `Stopped after 22 checks and
5.25 h: settled.` Its counts cover every submission a check saw, read from the database
at the end; one a check reported as failed stays failed unless the database shows it
finalized. It exits 0 when nothing is pending and nothing failed, 1 when a submission
failed or waits unresolved, when `--wait-hours` passed with work pending or when a
check failed with an error that is not retried, 2 for a refused database, and 130 on
Ctrl+C, after writing the counts so far.
`batch cancel` cancels batches by ID (the provider is inferred from the ID), every
unfinished batch of each provider whose key is set (`--all`), or the open submissions
below a folder (`--input`), whose chunks return to pending.

## Repair

`repair --input PATH` takes a folder, a database or one file, whose document it finds
in the nearest `chronominer.sqlite` at or above it; a file no database records exits
2. It selects the failed chunks, narrowed by `--schema` and `--indices`, skips
chunks an open or unresolved batch holds, rebuilds each chunk from its source with the
image settings it was first rendered with, and extracts it with the schema and context
of its extraction run, synchronously or with `--batch`. Earlier responses stay stored,
and the document's files are rendered again. A document whose input changed since its
extraction is refused: its failed chunks stay unrepaired (exit 1), and `extract
--force` extracts it again.

## Resume

Resume is the default and reads only the store; a dry run shows each item's state.

| State | Meaning | Action |
| --- | --- | --- |
| `none` | no stored units | extract from the start |
| `partial` | chunks are pending or failed | extract those chunks |
| `complete` | no pending or failed chunks | skip; missing or stale files are rendered again without calls (a run that writes units marks every rendered file of the document stale and renders only its own formats; a file the store holds no record of counts as stale) |
| `unstored` | a rendered file exists without store rows, for example after `drop` kept it | skip and list; `--force` extracts it again |
| `blocked` | another live run holds the item, or its chunks wait for a batch | skip; a held item makes the run exit 1 |
| `refused` | the input's content changed since its extraction, or units remain but the stored pages used other image settings or the done chunks another schema | not processed, counted as failed; `--force` starts it over |

A run leases the items it plans or processes, a complete item whose files would be
rendered again included. An interrupted `extract` run releases its leases, so a rerun
right away resumes with the chunks still to do. A run that is killed instead keeps
its leases until they expire, at most 10 minutes later. A live run renews its leases
every minute, so a rerun reads the leases on its items again every 90 seconds: it
waits until an unrenewed lease expires and then extracts the item, and it reports an
item whose lease was renewed as blocked and exits 1.

`--force` resets every stored unit of the selected items, also outside `--pages`, and
keeps the stored responses. A resume with another model proceeds with a warning, and
each unit records its model. A model of another family (OpenAI, Anthropic, Google)
sizes page images by other settings, so a partial image or PDF item resumed with it is
refused. A text item cut with `--chunking auto` keeps its stored
line ranges on resume, also under another model or `--chunk-tokens`. To resume, run
the same command again: the state lives in the database, not in the rendered files.

To keep completed chunks after a refusal, restore the original input, schema
and image settings. For a partial image or PDF, use the original model family.
If a document is `unstored` because a rendered file contains manual edits,
preserve the file elsewhere before rerunning the extraction.

## Agent Skill

Copy or link `skills/chronominer/` into your agent's skills directory
(`~/.claude/skills/chronominer/` for Claude Code). Give the agent the path to
the clone set up under [Installation](#installation). The skill uses this
README for extraction, boundary checks, classification, batch processing,
repair and store queries. It checks each command's result against the
requested documents or units.

## Architecture

```text
chronominer/
  __main__.py   entry point: dispatch the subcommand
  spec.py       run specifications, the option tables and schema resolution
  settings.py   typed settings: machine values and the defaults block
  run.py        core: discover, plan, run
  events.py     run events reported to the front ends
  pool.py       worker pools and the request slots of an item
  stopping.py   the record of a run a provider stopped
  ext.py        extension seam with pass-through defaults
  providers.py  provider names and inference from model names
  discovery.py  input discovery, sidecar rules, type detection, output paths
  cli/          argparse from the option tables, reporter, --json, exit codes
  ui/           questionary wizard, review screen, rich progress
  common/       vendored modules shared with the sibling tools
  llm/          client factory, model calls, capabilities, prompts
  extract/      chunks, extraction calls, answer parsing, the unit pipeline
  ranges/       line-range format, generation, adjustment and their store
  batch/        submit, check, finalize, reconcile, cancel and repair
  classify/     classify commands: plan, units, decision-model requests
  output/       store views, resume classification, renderers
  resources/    prompts and the settings example
schemas/        example extraction schemas
classifiers/    example classifiers
```

The core imports nothing from `cli/` or `ui/`; it never prints, prompts or exits and
reports through run events. `ext.py` holds the extension hooks (extra arguments,
settings blocks, wizard steps, a startup hook, consent to batch submission, the key
variables of plan-time checks, client options and an attempt context around every model
call); its defaults pass everything through. Besides the shared option rows and settings
blocks, ChronoMiner has its own image presets, `IMAGE_PRESETS` in `spec.py`, and
request rules, `RULES` in `llm/options.py`.

### Shared modules

AutoExcerpter, ChronoMiner and ChronoTranscriber share the tool-agnostic modules in
`common/`. Each tool holds its own copy, and the copies are byte-identical, so a tool
installs without the other two. The modules cover:

- options and input: option tables and the option rows every tool declares, the settings
  loader and the shared settings blocks, the wizard, input discovery, item and page
  selection;
- model calls: the model capability table, image presets, page images and the helper
  processes that render them while rendering is the bottleneck, request builders per
  provider, structured answers, retries, rate limits, HTTP timeouts and the
  capture of requests and responses;
- runs: the request slots of open items, the SQLite store, the batch backends of OpenAI,
  Anthropic and Google with the reconciliation of unresolved submissions, interrupts, the
  heartbeat file, exit codes and the JSON summary;
- classification: classifier files, decision models and the store of their answers.

`common/MANIFEST.json` pins each module by its SHA-256. The tests of the modules, in
`tests/common/`, are the same in every tool apart from the package name and have a
manifest of their own. `tests/common/test_manifest.py` fails when a file differs from
its manifest. A change to either folder is therefore made in all three tools, together
with the manifests.

## Development

```bash
uv sync --all-extras
uv run pytest                        # hermetic suite
uv run ruff check .
uv run ruff format --check .
uv run mypy chronominer              # strict
```

The suite removes provider keys, points the home folder at a temporary directory,
blocks non-loopback connections and runs model calls against a scripted fake model and
fake batch services. After an intended change, rewrite the golden files with
`CM_UPDATE_GOLDEN=1` and review the diff; `tests/README.md` describes the layout.

Evaluation data for a subset of historical sources (ground-truth extractions and
benchmark runs) is available from the author upon request.

## Versioning

[CHANGELOG.md](CHANGELOG.md) describes each release.

## Contact

ChronoMiner is written and maintained by Paul Götz, Department of Sociology,
University of Zurich. Write to
[goetz@soziologie.uzh.ch](mailto:goetz@soziologie.uzh.ch) with questions, bug
reports or collaboration requests.

- Website: [paulgoetz.org](https://paulgoetz.org)
- Google Scholar: [Paul Götz](https://scholar.google.com/citations?user=V9WRFP4AAAAJ)
- ORCID: [0009-0005-9431-0900](https://orcid.org/0009-0005-9431-0900)
- LinkedIn: [paulg3737](https://www.linkedin.com/in/paulg3737)
- UZH: [institute profile](https://www.suz.uzh.ch/en/institute/aboutus/mid_level/goetz.html)

## License

MIT License. Copyright (c) 2025 Paul Goetz. See [LICENSE](LICENSE) for details.
