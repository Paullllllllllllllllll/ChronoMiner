# Changelog

- **v1.25.0** (31 December 2026) -- Update the OpenAI SDK to 3.77 and NumPy for
  development to 2.6. The uv resolver now requires LangSmith 0.18.3 or later for
  meteorjson and pyasn1 0.6.5 or later for its decoding fixes.
- **v1.24.0** (27 December 2026) -- Refresh dependencies within their current majors,
  among them anthropic 2.25, openai 3.76, google-genai 3.12, langchain-google-genai 4.6
  and PyMuPDF 2.3, and raise the minimum versions to match. The commands, settings and
  outputs do not change.
- **v1.23.2** (27 December 2026) -- The helper processes that render pages no longer
  import Python modules from the folder a run starts in, where a downloaded file such
  as `pickle.py` would have run. LangChain Core 1.9.6 is the new minimum, so that
  LangSmith uses meteorjson, a patched fork, in place of orjson, which has critical
  flaws and no fixed release.
- **v1.23.1** (24 December 2026) -- Reasoning effort `none` turns thinking off on the
  Claude models that think by default and allow it (Haiku 5.5, Opus 5, Sonnet 5, Sonnet
  5.5) and becomes `low` on those that always think (Opus 5.5 and 5.6, Sonnet 5.6,
  Fable, Mythos), which ran at their default effort until now. An answer that Anthropic
  reports as missing the enforced schema (`stop_reason` `schema_enforcement_failed`) no
  longer counts as a success: a synchronous call sends the request again within
  `retry.validation_attempts`, else the unit fails with `error_type` `schema_failed`, as
  a batch item does. An answer that stopped because the model's context window was full
  (`stop_reason` `model_context_window_exceeded`) fails as `truncated` instead of being
  kept as complete.
- **v1.23.0** (24 December 2026) -- The model tables are brought up to 24 December 2026.
  Gemini Helium gets its own thinking levels and its output limit of 65,536 tokens
  instead of 8,192, which cut long pages short; Gemini Carbon is held to the 32,768
  tokens that every kind of call accepts; Claude Mythos 5, `chat-latest`, the OpenAI
  cyber, healthcare and legal models, Gemini 3.5 Flash-Lite, the Gemini `-latest`
  aliases and GLM-5.4 have entries of their own. Models that OpenAI, Anthropic or Google
  mark as deprecated, retired or shut down leave the tables, among them GPT-4o, GPT-4.1,
  GPT-5, GPT-5.1, the o-series, Claude Sonnet 4.5 and Opus 4.5 and Gemini 2.5 Flash and
  Pro: such a name now gets the conservative profile of an unknown model, so a run on
  images or PDFs stops at planning. OpenRouter models take their abilities from a dated
  copy of OpenRouter's model list, one entry per model id, so that models such as Llama
  4, Mistral 5 and Muse are accepted for images, and a documented effort level is sent
  as it is, `max` included, instead of as a token budget. Gemini models that document
  `xhigh` receive it, and Gemini 2.5 Flash-Lite now follows the reasoning effort. The
  model suggestions of the wizard name current models.
- **v1.22.2** (24 December 2026) -- Runs spend less time on their own work, most of all
  runs over many short documents and over scans. Writes that wait together share one
  commit, and page images that are wanted faster than one process renders them are built
  in up to four helper processes. MuPDF's cache of decoded scans is emptied regularly,
  which lowers the memory of long runs. The plan, metadata and image settings of a
  document are stored in one commit, and the next document opens while the current one
  is still being planned. The shared modules and the tool lose functions no command
  used. Requests, page images and stored results are unchanged.
- **v1.22.1** (24 December 2026) -- The shared modules lose code no tool called, above
  all the one-step batch submission that the separate upload and create steps had
  replaced, and the four image preset functions become one table. The tests of the
  shared modules are now the same files in AutoExcerpter, ChronoMiner and
  ChronoTranscriber, pinned by a manifest beside them. The test suite no longer waits
  out rate limits in real time, which had cost one test 30 seconds. Runs behave as
  before.
- **v1.22.0** (20 December 2026) -- The capability table adds OpenAI's
  gpt-6.3-astra with the reasoning efforts `low` to `max` and structured outputs but
  no Flex processing, and the wizard lists it among its model suggestions.
- **v1.21.0** (8 December 2026) -- A ninth example schema,
  `secondary_literature_pages` (`SecondaryLiteraturePages`), summarizes scholarly
  books and articles page by page: each entry holds the section heading, the page
  type, two to five sentences on the page's claims and findings, up to five key
  terms and every work the page cites, besides the printed page number in
  `source_page` and `notes`. The README lists it with the other examples, and the
  schema, resolution and guided-UI tests include it.
- **v1.20.1** (6 December 2026) -- The Google clients now state the setup they
  support, the Gemini Developer API with an API key sent through `httpx2`. Batch and
  chat clients pass `vertexai=False`, and both refuse `GOOGLE_GENAI_HTTP_CLIENT=httpx`
  and a true `GOOGLE_GENAI_USE_VERTEXAI` or `GOOGLE_GENAI_USE_ENTERPRISE` with an
  error naming the variable; before, these settings silently skipped the capture
  hooks or sent requests to Vertex AI. The characterization tests clear these
  variables, so the goldens no longer depend on the machine. The `common/` files
  match ChronoTranscriber v1.19.1.
- **v1.20.0** (6 December 2026) -- Moved to the next majors of the provider SDKs:
  `openai` 3.65, `anthropic` 2.17 and `google-genai` 3.7 with
  `langchain-google-genai` 4.5.4. The three SDKs now send through `httpx2`, so the
  shared clients, capture hooks, timeouts and retry classification use `httpx2`
  in place of `httpx`. Batch requests pin the Anthropic API version 2023-06-01,
  which still accepts `temperature`, `top_p` and `top_k` for older models, and the
  Gemini API version `v1beta`, which serves the preview models; both match what
  the LangChain chat classes send. Anthropic's schema transform now drops the
  `type` beside an `enum`. The `common/` files match ChronoTranscriber v1.19.0.
- **v1.19.0** (6 December 2026) -- Upgraded dependencies within their current majors
  and raised the matching floors: `langchain-core` 1.9.1, `langchain-openai` 1.8.7,
  `langchain-anthropic` 1.9.0, `pydantic` 2.14.4 and `httpx` 0.29.0, plus the dev
  tools `coverage` 7.18.0, `pytest-asyncio` 1.5.0, `ruff` 0.17.6 and `types-PyYAML`
  6.0.12.20261122. The lockfile moves the other packages to their latest releases
  within the current major, among them `PyYAML` 6.0.4, `charset-normalizer` 3.5.3 and
  `numpy` 2.5.5; `cryptography`, `websockets` and `xxhash` stay on their current
  majors. No dependency was removed. The major releases of `anthropic` (2.x) and
  `openai` (3.x) are held, `google-genai` gets a `<3` cap to hold 3.x, and
  `langchain-google-genai` stays at 4.4.3 because 4.5 requires `google-genai` 3.x.
  `langchain-core` 1.9 gives the stored raw message of an OpenRouter response a
  random `lc_<uuid>` id where it had none; the characterization snapshots now
  normalize a UUID that follows `lc_`, and three OpenRouter goldens record the
  placeholder. The shared capability table now resolves the generally available
  Gemini 4 models `gemini-4-carbon`, `gemini-4-neon` and `gemini-4-hydrogen` to rules
  of their own, modeled on `gemini-4-argon`: a context window of 1,048,576 tokens,
  65,536 output tokens and the thinking levels each model page lists, where before
  the generic Gemini rule clamped their output to 8,192 tokens.
- **v1.18.0** (29 November 2026) -- PyMuPDF moves from 1.28.2 to 2.2, and the
  requirement becomes `PyMuPDF>=2.2,<3`. PyMuPDF 2.0 fixes CVE-2026-82035, a path
  traversal in the font extraction of its command line, for which the 1.x line has
  no fixed release; ChronoMiner never calls that path. PyMuPDF 2.x requires
  new packages, so the lockfile adds pymupdf-layout, pymupdf4llm, onnxruntime,
  networkx, psutil and tabulate with their dependencies. Its MuPDF rounds pixmap
  edges outward, so a PDF page whose rendered width falls just above a whole pixel
  comes out one pixel wider; the model size caps still hold, and the payload-sizing
  test expects the new sizes. No source change.
- **v1.17.0** (26 November 2026) -- A range in `{stem}_line_ranges.txt` can name
  context ranges on a `context (start, end), ...` line below it. Their lines are
  sent ahead of the chunk under a fixed note that they give no content to
  extract, in synchronous, batch and repair requests alike, and `_output.json`
  records them as `context_ranges`. A document whose sent chunk has other
  context ranges now is refused until `--force`, and `ranges adjust` and
  `--chunking adjust` refuse a file with context lines (exit 2). The `extract`
  dry run reports each item's chunking, chunk count, line-range file and context
  file. An `extract` run in which every request of a chunk's call went
  unanswered within `timeouts.request` now ends with exit 4: the chunk is stored
  with the error type `call_timeout`, the other chunks stay stored, and a job
  runner can tell a failure that a rerun cannot cure from one it can. Connect
  and pool timeouts, a wait beyond the page budget and a provider stop keep
  their exit codes.
- **v1.16.1** (25 November 2026) -- The capability table no longer lists Flex
  processing for gpt-6.2-sol and gpt-6.2-astra. OpenAI publishes no Flex price
  for them and its API refuses `service_tier=flex`, so a run with the `flex`
  tier failed on every request. These models now get no tier, with the usual
  warning.
- **v1.16.0** (17 November 2026) -- The capability table knows gpt-6.2-sol and
  gpt-6.2-astra. Both take text and image input with structured outputs and
  the reasoning efforts `low` to `max`, so `none` and `minimal` become `low`.
  gpt-6.2-sol otherwise takes the settings of gpt-6.1-sol and gpt-6.2-astra
  those of gpt-6-astra (Flex processing, image detail, prompt caching), and the
  wizard suggests both models.
- **v1.15.0** (14 November 2026) -- Schemas and classifiers can live in folders
  outside the repository. The repeatable flags `--schemas-dir` and
  `--classifiers-dir` and the settings lists `schemas_dirs` and `classifiers_dirs`
  name user folders that every lookup searches before the bundled `schemas/` and
  `classifiers/`. A user file shadows the bundled file of the same file name, and
  a name that two user folders hold is an error naming both files, also in the
  `--schema` filters of `repair` and `batch check` and for the schema an entry
  classifier names. `_chronominer_metadata` gains `schema_sha256` and
  `schema_version`, read from the store when the file is rendered; a document
  without a recorded hash has neither key, and older outputs gain them at their
  next `render`. A run that resumes a document without a recorded hash but with
  done chunks marks it `schema_unverified`, since the schema of those chunks is
  unknown, and `--force` removes the mark.
- **v1.14.0** (14 November 2026) -- The repository ships a skill for coding
  agents in `skills/chronominer/`. `SKILL.md` gives the steps of a job (dry run,
  sample, run, verify), the conventions for options, schemas, context files, the
  decision pre-pass and classifiers, and a troubleshooting table; `REFERENCE.md`
  covers line ranges, page images and store queries. The skill defers to the
  README and `--help` for flags and behavior, and the README's new Agent Skill
  section says how to install it. The tool's code and behavior are unchanged.
- **v1.13.0** (13 November 2026) -- A new option, `--open-items N` (default 1),
  lets `extract`, `classify chunks` and `classify documents` keep several items
  open at once. `--concurrency` now bounds the requests of the whole run, and
  the open items share them, so a folder of short documents keeps every request
  slot busy: 40 two-chunk items at `--concurrency 16` against an endpoint
  answering after 1 s took 12.6 s with eight items open, against 52.4 s with
  one. Each item keeps its own lease, items render their files one at a time,
  and the summary, the exit code and the failure list follow the item order
  whatever the timing. A provider stop opens no further item and closes every
  open item as an interrupted one; an item that was only opening then is left
  as it was, also under `--force`. The option has no effect under `--batch` or
  for a single item, where the run warns. The stored run spec records
  `run.open_items` only above 1. With the default of 1 a run behaves as before.
  The shared package gains `common/scheduler.py`.

- **v1.12.0** (13 November 2026) -- ChronoMiner now reads input folders through
  the discovery module it shares with AutoExcerpter and ChronoTranscriber
  (`common/discovery.py`). Items are processed in the natural order of their
  paths below the input folder (`p2` before `p10`, letter case ignored), also
  those `--files` names, and `--select N` numbers them in that order. `--files`
  takes paths relative to the input folder, with forward or back slashes, at
  every level of the tree; two spellings of one path give one item, and a path
  that is missing or leaves the input folder exits 2. Discovery no longer enters
  folder links or junctions. Two inputs that would take one document name in one
  output root, or write one `{stem}_line_ranges.txt`, stop every command at
  planning with exit code 2. The `classify` commands gain `--concurrency`
  (default 16) and ask up to that many requests about one document at once; a
  run stop lets the requests in flight finish and starts no further one.
  `extract --batch` renders and submits the chunks of a document in slices of at
  most 64 MiB of image data or text, so a long document becomes several batches
  and is never held in memory whole; a refused part ends the document's
  submission, and the chunks after it stay pending. Document names, output paths
  and the store are unchanged, so existing output folders resume as before.

- **v1.11.0** (13 November 2026) -- When the attempt context of `ext.py` answers a
  failed call with the new decision `STOP`, because a provider will serve no
  further calls of the run, `extract`, `ranges adjust`, `repair` and the
  `classify` commands stop at once with the new exit code 3 instead of failing
  every remaining chunk. The calls already running finish, and the item in work
  keeps its finished chunks, is rendered and is released; its other chunks stay
  pending, and for `repair` these are the chunks it had reset, which an `extract`
  rerun takes up. No further item starts, one error line names the reason and
  what was left, the JSON lines of these commands gain a `stopped` field, null
  unless the run was stopped, and `--help` lists the exit code. The store's tool
  component moves to version 4, which indexes the entry answers that the
  staleness triggers read: extracting a document with many entry answers again
  no longer reads all of them at every entry write. An older ChronoMiner refuses
  a store at version 4. `ranges adjust` and `--chunking adjust` decide
  `--concurrency` line ranges at a time and commit them one after another.
  Planning classifies the items of an output root over one read connection. A
  render reads each document when its turn comes and leaves it alone, without a
  lease or a write, when its files and rows already match the store. The stored
  message of a failed attempt names the transport error behind it, for example
  `(cause: httpx.ReadTimeout)`. The shared package gains `Decision.STOP`,
  `RunStopped`, `StopSignal`, `heed_stop`, `ExitCode.STOPPED` and the
  connection-level `resume_state`.
- **v1.10.0** (12 November 2026) -- The context image is sent before every
  chunk to every model that takes images, whatever the provider, in synchronous
  runs and in batches; it was limited to OpenAI and OpenRouter in synchronous
  runs and to OpenAI in batches. A model without image input skips it with a
  warning in the log.
- **v1.9.1** (8 November 2026) -- pyasn1 moves from 0.6.4 to 0.6.5 in
  `uv.lock` for GHSA-2qm8-x737-gmw5, GHSA-9m75-vc3g-4x39, GHSA-fm9c-5rcf-2q5p
  and GHSA-mm57-4v3p-rchx. No source change.
- **v1.9.0** (8 November 2026) -- Native PDF renders now stay within the
  `max_pixels_per_page` memory guard (24 MP) like numeric renders and record
  `memory_guard` when it lowers the zoom. A shared `check_request_size` in
  `common/provider_requests.py` holds every request to its provider's limits: each
  image, the context image included, within the family's per-image payload limit, and a
  Google request's images and prompt text together within 20 MB; a request over a limit
  is not sent and fails its page or chunk with the reason, while the rest of a batch is
  submitted and requests within the limits are unchanged.
- **v1.8.0** (8 November 2026) -- Gemini models at `--image-detail original` now get
  their pages at the rendered size, without the 768x1536 box and its padding, and every
  image part of synchronous and batch requests carries media resolution `ultra_high`;
  before, Google dropped `original` and sent the box-fitted page at `high`. The shared
  `common/image_presets.py` sets the Google section accordingly and adds
  `native_render_unbounded`, which the local check of native renders now calls;
  ChronoTranscriber, ChronoMiner and AutoExcerpter carry the same copy. The warning that
  a resize profile discards native resolution no longer appears for pages sent unscaled.
- **v1.7.0** (7 November 2026) -- Refreshed dependencies within their current majors:
  `langchain-anthropic` 1.7.10, `langchain-core` 1.7.6, `langchain-google-genai` 4.4.3,
  `langchain-openai` 1.7.4 and `pydantic` 2.14.3 at runtime, and `coverage` 7.17.2,
  `pytest-asyncio` 1.4.1.post1, `ruff` 0.17.4 and `types-PyYAML` 6.0.12.20261103 in the
  dev extra, with each `>=` floor raised to match. No dependency was removed. Major
  upgrades of `anthropic` (2.x), `google-genai` (3.x), `openai` (3.x) and `PyMuPDF`
  (2.x) are held on the current majors.

- **v1.6.0** (6 November 2026) -- `extract`, `repair` and `ranges adjust` take
  `--presence-penalty`, `--frequency-penalty`, `--top-k`, `--min-p` and
  `--repetition-penalty`, settable from `defaults:` like `--temperature`. Unset, a
  request is unchanged. A set value goes to the providers that take it: OpenRouter
  and custom endpoints get all five, Google models that take samplers the penalties
  and `top_k`, Anthropic `top_k` when no thinking is sent; the OpenAI Responses API
  takes none of them. Elsewhere the run warns that the value has no effect, and the
  dry-run view drops it. The shared `common/` modules `provider_requests.py`,
  `spec_view.py` and `standard_options.py` are synced with AutoExcerpter and
  ChronoTranscriber.
- **v1.5.0** (6 November 2026) -- `extract`, `repair` and `ranges adjust` take
  `--openrouter-provider NAME`, which pins the provider that serves OpenRouter model
  requests: each request then carries OpenRouter's routing object `{"order":
  [NAME], "allow_fallbacks": false, "require_parameters": true}` as `provider`, so
  one provider serves the run and a request it cannot serve fails instead of going
  to another provider. The flag is set on the command line only; for other providers
  it has no effect and says so, and the dry-run spec shows it for OpenRouter models.
  Decision-model requests keep OpenRouter's routing. The shared `common/` modules
  `provider_requests.py`, `spec_view.py` and `standard_options.py` are synced
  with AutoExcerpter and ChronoTranscriber.
- **v1.4.2** (6 November 2026) -- Discovery no longer enters `.mabillon` folders,
  in which Mabillon v0.10.0 keeps its working state below an output root it shares
  with ChronoMiner. A recursive extraction over such a root used to take the
  agent's unit files, notes and converted text as inputs.
- **v1.4.1** (5 November 2026) -- A rerun of `extract` after a killed run no longer
  skips the killed run's items for the 10 minutes its leases stay valid. Before the
  run it reads the leases on its items again every 90 seconds; a lease whose expiry
  does not move belongs to a run that has stopped, and the rerun waits until it
  expires and then extracts the item, while an item whose lease is renewed stays
  blocked and exits 1. A leased document without stored chunks is now blocked at
  planning.
- **v1.4.0** (1 November 2026) -- Line-range adjustment keeps boundaries on entry
  starts. While the model asks for more context, the window doubles, up to 64 times its
  first radius on each side. A range whose entry start lies beyond the last window or
  past its end, and whose interior holds no start, is merged into the range before it
  (unit outcome `merged`, at most three per range) instead of keeping a cut inside the
  entry. Merges and deletions wait until every range holds a decision, and a marker
  that matches several lines resolves to a line it begins. The new `--marker-length
  MIN-MAX` (default 5-15) of `ranges adjust` and `extract --chunking adjust` sets the
  marker length the prompt asks for, and shorter markers are rejected and asked for
  again. A heartbeat renews the document leases while ranges are adjusted.
- **v1.3.0** (1 November 2026) -- Refresh the dependencies within their current majors
  and cap `anthropic`, `openai` and PyMuPDF below their next majors. PDF code imports
  `pymupdf` instead of the deprecated `fitz`, whose warning broke the interrupt and
  killed-submit handshakes. A new `error_type_of` in `common/capture.py` keeps stored
  error types at their provider names under the LangChain 1.7 error wrappers, so a
  server error is still recorded as `InternalServerError`. The shared capability table
  adds `gemini-4-argon` and corrects the context limit of `gemini-3.8-flash` and
  `gemini-3.7-flash` to 1,048,576 tokens.
- **v1.2.2** (30 October 2026) -- A complete document no longer takes a
  requested file the store holds no record of as current: such a file is
  rendered, so the overwrite guard records it when it matches the rendering and
  otherwise keeps it with a warning. `ranges generate` fails for a text that
  yields no line range and keeps its stored ranges and file; earlier it deleted
  the stored ranges, wrote no file and reported success. The vendored common
  package matches ChronoTranscriber v1.2.3.
- **v1.2.1** (30 October 2026) -- The vendored common package matches
  ChronoTranscriber v1.2.2: a write that creates, writes, resets or deletes a
  document's units marks every rendered file of the document stale, the
  line-ranges file included, and rendering clears the flag of each file it
  records. A format left out of the run that completed a document, such as the
  CSV after a `--formats json` resume of a partial document, is therefore
  rendered again by the next run that asks for it; earlier it kept the rows of
  the partial run.
- **v1.2.0** (30 October 2026) -- `chronominer classify chunks`, `classify entries`
  and `classify documents` ask a decision model the questions of a classifier file
  about the extraction chunks of input items, the entries of finished documents, or
  each item's leading chunks or first pages, and record the answers in the new
  `classifications` view of `chronominer.sqlite` without changing any extraction.
  Classifiers resolve like schemas from the new `classifiers/` folder, which ships
  `chunk_kind`, `language`, `document_type` and six entry classifiers for the
  example schemas. Chunks are cut as `extract` cuts them without writing to the
  extraction: a stored document keeps its stored line ranges, and `--chunking
  adjust` is refused. Answers with an unchanged fingerprint, input and content are
  reused and recorded again under the run unless `--force`, an item whose stored
  input changed is refused, and entry answers are written under the document's
  lease. The vendored common package matches ChronoTranscriber's shared core:
  `classifiers.py`, `decision_runner.py`, `classify_store.py` (the
  `classifications` component), `images.decision_jpeg`, unleased store writes, the
  classifier options, migrations refused under another run's live lease, and
  malformed decision answers that keep their billed usage. The relevance pre-pass
  now asks through the shared runner, so such usage counts toward the run's totals.
  The tool's store component steps to version 3, whose triggers flag the answers
  about a chunk's entries stale whenever any writer replaces, resets or deletes the
  chunk, and a document's chunk answers when its stored chunk layout changes; an
  older ChronoMiner refuses the stepped store.
- **v1.1.2** (29 October 2026) -- The Pillow requirement is raised to
  13.0, the first release that fixes the FlashPix, TIFF-writer and
  multi-frame loader advisories, so that no install resolves a vulnerable
  Pillow. The lock already held 13.0.0.
- **v1.1.1** (29 October 2026) -- The guided UI asks for the decision-model
  pre-pass of a new extraction after the page images: off, shadow or apply,
  and with the pass on, the decision model, its API and its endpoint. The
  printed command carries the answers as `--decisions`, `--decision-model`,
  `--decision-provider` and `--decision-endpoint`.
- **v1.1.0** (29 October 2026) -- `extract --decisions shadow|apply` adds a
  decision-model pre-pass: OpenAI's `/v1/decisions` or OpenRouter's decision API
  (default `typesafe/jev-1.14`) answers per chunk still to extract whether its text
  or page image holds an entry of the schema's kind, built from the schema's name
  and description or its `decision_question` key. The relevance lands in the new
  `chunk_decisions` table and the `decision_probability` column of `chunks`, which
  also gains `outcome` (store component version 2). `apply` skips chunks below a
  threshold with the outcome `skipped_irrelevant`, but only where
  `decisions.thresholds` holds one for the run's request fingerprint;
  `repair --skipped` extracts such chunks. A skipped chunk is stored and rendered
  as a no-content answer. A pre-pass that fails leaves every chunk to extraction,
  and decision retries keep the timeout and validation budgets. The vendored
  common package matches ChronoTranscriber v1.1.1: it gains `decisions.py`
  (request bodies and typed answers for both dialects), `decision_client.py`,
  `page_types.py`, the shared decision-model options and the `decisions` settings
  schema.
- **v1.0.4** (27 October 2026) -- The capability table knows `gpt-6.1-terra`:
  it takes text and image input and structured outputs like `gpt-6.1-sol`,
  accepts the reasoning efforts none to max, and shares the GPT-6 handling of
  verbosity, Flex and prompt caching. Before, the model resolved as text-only
  and image extraction refused it. The vendored `chronominer/common/` modules
  now meet the Google docstring rules as well, so ruff no longer exempts them;
  the copies stay byte-identical with AutoExcerpter and ChronoTranscriber.
- **v1.0.3** (27 October 2026) -- Documentation patch: ruff now checks
  docstrings against the Google convention (pydocstyle rules `D`, without D105
  and D107; tests, notebooks, scratch and the vendored `chronominer/common/`
  are exempt). The protocol members of the batch, event and extraction
  interfaces gained docstrings, summaries that ran over two lines were split
  into a one-line summary and a body, and the prompt helpers in
  `chronominer/llm/prompt_utils.py` moved from NumPy-style sections to Google
  prose. Behavior is unchanged.
- **v1.0.2** (26 October 2026) -- Security patch: the lockfile moves Pillow to
  13.0.0, which closes the Pillow 12.3.0 advisories, among them the TIFF decoder
  reads GHSA-c6hw-5grf-ff96 and GHSA-q45j-58j2-45rg and the MIC frame-count loop
  GHSA-22hg-r758-rrw9, which scanned page images can reach. Dependency versions
  only; no code changes.
- **v1.0.1** (24 October 2026) -- Security patch: the lockfile moves certifi to
  2026.10.23, which closes GHSA-6q48-6c7w-9gw2, and urllib3 to 2.8.0, which closes
  GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw and GHSA-gh4c-6fx4-qh6g. Dependency versions
  only; no code changes.
- **v1.0.0** (19 October 2026) -- First release. The `chronominer` package has one
  core, `run.py`, with three entry points, `discover`, `plan` and `run` (plus
  `plan_ranges` and `run_ranges` for line ranges); the command line in `cli/` and the
  guided terminal UI in `ui/` both call them, and the core never prints, prompts or
  exits but reports through run events. `spec.py` declares one option table per
  command (`extract`, `ranges generate`, `ranges adjust`, `batch check`,
  `batch cancel`, `repair`, `render`, `drop`), from which the parser, the wizard and
  the help texts are built, so flags and wizard answers yield the same `RunSpec`.
  `settings.py` reads `config/settings.yaml`, a file named by `--settings` or the
  packaged example; its optional `defaults:` block sets run options below the flags.
  `discovery.py` finds the text, image and PDF items of an input, applies `--all`,
  `--select` and `--files`, resolves the `_extract_context` and `_adjust_context`
  sidecars and lays out the output paths. Texts are cut into chunks by token count
  (`auto`), by an editable `{stem}_line_ranges.txt` (`line-ranges`), or by line
  ranges whose boundaries the model first moves to entry boundaries (`adjust`);
  `ranges generate` and `ranges adjust` write that file. A JSON schema from
  `schemas/` and the three prompts in `resources/prompts/` shape each request, and
  `extract/` sends the chunks and parses their entries. Each output folder holds
  `chronominer.sqlite`, which records the runs, every provider attempt verbatim, the
  chunk units and the entries, so an interrupted run resumes from it. Its views
  `entries`, `chunks` and `ranges` are the read contract; leases keep a second run off
  a document in use, `render` rewrites `{stem}_output.json` and the CSV without model
  calls, `drop` deletes stored documents, and `repair` extracts failed chunks again.
  `batch/` submits, checks, waits for, finalizes and cancels batches over one backend
  each for OpenAI, Anthropic and Google. The logic shared with AutoExcerpter and
  ChronoTranscriber is vendored byte-identically in `common/` and pinned by
  `MANIFEST.json`: the run store and SQLite writer (`store.py`, `sqlite.py`), the
  request builder and options (`provider_requests.py`, `request_options.py`), the
  model capability table (`capability_table.py`, `capability_facts.py`,
  `capabilities.py`), image presets and payloads (`image_presets.py`, `images.py`),
  retry and rate limits (`retry.py`, `rate_limit.py`), option tables and the settings
  schema (`options.py`, `standard_options.py`, `settings_schema.py`), the wizard
  (`wizard.py`), the batch backends (`batch_openai.py`, `batch_anthropic.py`,
  `batch_google.py`) and the exit codes and JSON summary (`contract.py`). `ext.py` is
  the extension seam for a local access layer: its hooks `register_args`,
  `settings_blocks`, `wizard_steps`, `startup`, `batch_allowed`, `extra_argv`,
  `key_variables`, `describe_access`, `client_options` and the `attempt` context
  around every model call, whose roles are `extract` and `adjust`, pass everything
  through by default.
