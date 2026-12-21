# Changelog

## 3.0.1 - 2026-12-21

Installs on current Hermes releases, recalls facts from the first few on, and
can limit automatic capture to chosen people. No database change; an upgrade
from 3.0.0 needs no migration.

### Fixed
- **Install on current Hermes.** The exact dependency pins conflicted with
  Hermes' own (`numpy==2.5.4` against `numpy==2.5.5`), so
  `hermes plugins install` could not resolve them. They are now ranges:
  `fastembed>=0.8.0,<0.9`, `numpy>=2.0,<3`, `onnxruntime>=1.19,<2`. The
  versions 3.0.0 pinned still satisfy them.
- **Automatic recall in small stores.** With only a handful of facts the
  right ones were found but not injected: BM25 word weights are close to zero
  in a tiny index, so a fact needed a cosine of about 0.8 to clear the default
  `prefetch_min_match: 0.50`. `match_score` is now divided by the best score
  the index can reach (`store.bm25_reach`). Stores of 140 rows or more,
  superseded facts and episodes included, score exactly as before.

### Added
- **`capture_user_ids`** (default empty = every session, as before): learn
  automatically only from the listed gateway user ids. Everyone else,
  including the CLI, keeps recall, the planner and explicit writes, and
  nothing is extracted from their sessions. While it is set, extraction uses
  only the turns HAM buffered itself, never the host transcript. Recall stays
  shared: anyone who can talk to the agent may be shown stored facts.

### Changed
- `scripts/check-runtime.py` decides by the real embedding probe alone and
  prints the installed versions for information; there is no second version
  list to maintain.
- If you lowered `prefetch_min_match` to work around the small-store problem,
  check it again: under 140 rows the same value now lets more facts through.

## 3.0.0 - 2026-12-12

Durable extraction, fail-closed health checks, an opt-in recall planner,
nightly topic cards, and one place to adapt HAM to your agent. Every new
feature that calls an LLM is off by default.

### Upgrade notes (from 2.2.0)
- **Back up `ham_v2.db` first.** The database keeps its name and is migrated
  to schema version 3 on first open: a `pending_extractions` journal table
  is added, and where a session has several active episode summaries the
  newest stays active and the others become superseded history. Downgrading
  to 2.x afterwards is not supported.
- **New pinned dependencies:** `fastembed==0.8.0`, `numpy==2.5.4`,
  `onnxruntime==1.27.0` (`plugin.yaml` `pip_dependencies`,
  `runtime-requirements.txt`). They need Python 3.12 or newer. Install them
  with `bash scripts/install-runtime-deps.sh`; 2.2.0 declared none.
- **Prompts changed.** Every LLM instruction is now generic English and
  refers to `{owner}` and `{assistant}`. Set `owner_name` /
  `assistant_name`, or replace a prompt with `plugins.ham.prompts`.
- **New config keys:** `owner_name`, `assistant_name`, `prompts`,
  `ack_words`, `extra_stopwords`, `extract_reasoning_effort`,
  `extract_allow_fallback`, `planner_enabled`, `planner_provider`,
  `planner_model`, `planner_timeout`, `cards_enabled`, `cards_path`,
  `cards_min_hits`, `cards_max_chars`, `review_provider`, `review_model`,
  `review_reasoning_effort`. No key was removed or renamed.
- **Boolean config values are parsed strictly.** The strings `"false"`,
  `"no"` and `"off"` now mean false (2.2.0 treated any non-empty string as
  true); unrecognized values fall back to the default.
- **Extraction rejects instead of truncating.** Facts over 400 characters
  and episode summaries over 600 are dropped and reported, not cut.
- **`extract_allow_fallback`** (default `false`) stops the host from
  switching extraction to another provider or model. It takes effect only on
  hosts whose auxiliary client accepts `allow_fallback`; on other hosts the
  host's own fallback policy applies, as in 2.2.0.
- **`hermes ham status`** now loads the embedding model to probe it, and the
  `hermes ham` commands return exit codes (2 = unhealthy or failed).

### Added
- **Extraction journal and integrity.** The turns to extract are written to
  the database before the LLM call, leased across processes and kept on
  failure. `hermes ham replay-pending` retries them and reports the exact
  fact ids each entry added, updated or superseded. One active episode
  summary per session is enforced, also across restarts.
- **Runtime checks.** `hermes ham health`, `status --strict` and
  `reembed --strict` fail closed and report schema version, dependencies,
  embedder state, embedding coverage and pending journal entries.
  `scripts/install-runtime-deps.sh` and `scripts/check-runtime.py` install
  and verify the pinned embedding runtime (offline-first, needs `uv`).
- **`prompts.py`: the customization point.** All four LLM instructions
  (`extract`, `alias`, `planner`, `review`) as templates with `{owner}` and
  `{assistant}`; `plugins.ham.prompts` replaces any of them from config.
  The English word lists live there too and are extended with `ack_words`
  and `extra_stopwords`.
- **Recall query planner** (`planner_enabled`). Before each turn of the
  primary conversation a small LLM call (reasoning off) writes 1-3 search
  queries from the new message and the previous turn; the gated results are
  merged round-robin up to `prefetch_top_k`. Bare acknowledgements skip the
  call. Timeout, error, unusable output or no hits fall back to the plain
  query. `planner_timeout` (default 6 s) is capped at 7 s because the host
  drops a prefetch after 8 s. One log line per turn records status, timings
  and fact ids, never text. In a blind evaluation on 44 conversation turns,
  helpful injected facts rose from 17 to 49.
- **Nightly review and topic cards** (`cards.py`,
  `scripts/ham-nightly-review.py`; you schedule it, see README). Active
  facts are grouped into topics locally; one LLM call per new or changed
  topic writes a topic card (state, decisions, changes, open items,
  contradictions, every line citing fact ids) and proposes housekeeping
  (duplicate / contradiction / outdated / noise). Cards live in a sidecar
  `ham_cards.db`; the HAM database is read-only for the review. Proposals are
  applied only with `--apply-auto`, after a verified backup, and only by
  superseding. Proposals that touch the owner's decisions or preferences are
  never applied; they are listed once in a weekly digest.
- **Topic card injection** (`cards_enabled`). The turn's recall lists vote
  for the card containing their facts; at most one card, before the facts,
  not repeated within 3 turns, no model call.
- `extract_reasoning_effort`, and the extraction route (provider, model,
  reasoning, fallback) in one log line per call.

### Changed
- Extraction candidates come from the head, middle and tail of the
  conversation digest instead of its first 1500 characters.
- A supersede without a valid kind or importance inherits the old fact's.
- Mirrored built-in memory writes redact credential-shaped metadata keys
  and bearer/basic values.
- Memory-flush runs (`platform: flush`) are treated like cron and subagent
  runs: never buffered, never extracted.
- `hermes ham list` pagination has a deterministic id tie-breaker.
- The manifest description no longer claims fully local operation: storage
  and embeddings are local, LLM steps use the model you configure
  (`docs/PRIVACY.md`).
- Tests use fictional English fixtures and run without a Hermes host.

### Fixed
- **Lost turn during extraction.** A turn that finished while the previous
  batch of turns was being written to the journal was removed from the
  buffer together with that batch and never extracted. Only the written
  batch is taken now; if the write fails it is put back in front of turns
  that arrived meanwhile.
- **Model reply in the log.** An unparseable extraction reply was logged
  with its first 200 characters, which can echo conversation or memory
  content. The log now carries only an error category and the length.
- `/reset` journals the buffered turns before starting its background
  extraction, so a process exit can delay extraction but not lose the input.
- A supersede with unchanged text no longer invalidates the fact itself.

## 2.2.0 - 2026-07-12

Doc2query-style search-alias expansion — built, benchmarked, and shipped
**disabled by default** because the measurements did not justify enabling it.

### Added
- Schema v2: `aliases` column on facts, indexed as a second FTS5 column
  (BM25 column weights 2.0 text / 1.0 aliases); automatic, non-destructive
  migration of v1 databases (FTS rebuild, aliases empty).
- `store.set_aliases()` / `facts_missing_aliases()`; embeddings include
  alias text when present; `stats()` reports `aliased`.
- `extract.expand_aliases()`: batched LLM generation of 3-6 search aliases
  per fact (synonyms, cross-language terms, entity variants).
- `hermes ham expand` CLI for backfilling aliases.
- `plugins.ham.alias_expansion` config flag (default `false`) wiring alias
  generation for new facts into the session-end extraction flow.

### Why disabled by default
Measured on the labeled bench across gates and candidate-scan policies:
alias expansion buys at most +0.017-0.029 recall@4 (one extra fact on the
28-case set) and pays for it with precision (0.375 → 0.242-0.300 at
comparable recall) or quiet-turn noise (1.88 → 2.12-2.62 facts/turn).
The v2.1 windowed prefetch query already injects the previous turn's topic
vocabulary — exactly what aliases were meant to supply — making expansion
largely redundant on a small store (about 150 facts) with the default
embedder. Worth re-testing with a stronger embedding model: a stronger dense
lane plus alias-enriched sparse lane may compound where MiniLM cannot.

## 2.1.0 - 2026-07-12

Prefetch-quality release, driven by a labeled benchmark of 28 conversation
turns (the dataset is not distributed; see `bench.py`). Measured v2.0
prefetch on those turns:
recall@4 0.163, precision 0.150, and 3.25 junk facts injected per turn on
turns that needed no memory at all.

### Added
- `bench.py`: recall/precision/clean-noise benchmark harness comparing the
  v2.0 policy against the current one across injection gates.
- `match_score` on search results: query-relatedness only (vector+BM25).
  The injection gate now uses it instead of the total score — recency and
  importance no longer push unrelated facts over the threshold (a fresh,
  important fact used to start at ~0.2 of 0.35 before matching any text).
- Windowed prefetch queries (`build_prefetch_query`): messages under 80 chars
  get the previous turn prepended as topic context — chat messages are often
  short and anaphoric ("delete it", "what about that one?") and carry no
  retrieval signal on their own. Trivial messages with no context skip
  prefetch entirely.
- Injection dedup: facts injected within the last 3 turns of a session are
  not re-injected (before, consecutive turns often repeated the same facts
  verbatim).

### Changed
- Search ranking switched from the ad-hoc weighted sum to Reciprocal Rank
  Fusion (k=60) of the vector and BM25 lanes; the legacy weighted score
  remains as tie-break and diagnostic. On the bench this alone moved
  recall@4 from 0.19 to 0.27.
- Default injection gate `prefetch_min_match: 0.50` (calibrated on the
  bench: the max-recall plateau ends at 0.45; junk on should-be-quiet turns
  halves between 0.45 and 0.50). Net effect vs v2.0: recall@4 0.163 → 0.250,
  precision 0.150 → 0.375, clean-turn noise 3.25 → 1.88 facts/turn.
- Embedding model evaluated and deliberately kept: multilingual-MiniLM is the
  weakest link (median cosine separation relevant-vs-junk is only 0.38 vs
  0.29), but larger models (mpnet, e5-large) did not fit the memory of a
  small machine.

## 2.0.0 - 2026-07-02

Ground-up rewrite as a **native Hermes MemoryProvider plugin**. v1 was a
standalone retrieval engine that was never wired into the agent runtime —
nothing read from it at conversation time and no sessions were written to it.
v2 plugs into the host's memory lifecycle instead. The v1 package remains
available at tag `v1.0.0`.

### Added
- MemoryProvider integration: per-turn hybrid recall injected as
  `<memory-context>`, turn buffering, extraction at session end /
  pre-compress / `/reset`, mirroring of built-in MEMORY.md/USER.md writes.
- Write path with reconciliation: one LLM call per session boundary emits
  explicit `add` / `update` / `supersede` / `noop` operations against the
  nearest existing facts (Mem0-style), so contradictions and duplicates are
  resolved at write time.
- Temporal fact model: `status`, `superseded_by`, `invalidated_at` — facts
  are superseded, never silently deleted; history stays queryable.
- Episode summaries (1 per session) carrying a `session_id` pointer for deep
  transcript recall via the host's `session_search`.
- `ham_memory` agent tool (recall / remember / forget / status) and
  `hermes ham` CLI (status / recall / remember / forget / list /
  consolidate / reembed).
- Deterministic weekly consolidation: near-duplicate merge, importance decay,
  pruning of long-superseded rows. No LLM.
- Diacritics-insensitive FTS (unicode61 `remove_diacritics 2`) and a
  multilingual local embedding model.

### Changed
- Facts, not chunks: no file/skill indexing (v1's corpus was dominated by
  skill-file dumps that crowded out fact recall).
- Single local embedding space (fastembed
  `paraphrase-multilingual-MiniLM-L12-v2`, 384d). No remote embedding APIs,
  no cross-provider vector spaces, no hash-fallback pseudo-vectors — if the
  embedder is unavailable, search degrades to BM25.
- Embeddings stored as BLOBs with brute-force numpy cosine; sqlite-vec
  dropped (its never-reclaimed vector chunks grew v1 databases far beyond
  the size of their text).

### Removed
- Indexer (`ham index`), session hook module, embedding provider fallback
  chain, projection of foreign-dimension vectors, standalone `pyproject`
  packaging.

## 1.0.0 - 2026-04-27

### Added
- Provider-aware vector retrieval guard with per-chunk `embedding_provider` metadata.
- Schema migration v2 for existing databases.
- CLI commands: `list`, `show`, `delete`, `backup`, `doctor`, `migrate`.
- `ham index --dry-run` and repeatable `--exclude` patterns.
- Conservative indexer denylist for secrets, private keys, caches, and DB files.
- GitHub Actions CI for Python 3.10, 3.11, and 3.12.
- LICENSE, docs, and examples for 1.0 usage.

### Changed
- Minimal installs work without external API keys or optional local embedding packages.
- FTS queries are tokenized/quoted and robust against reserved-word syntax errors.
- CLI errors are friendlier for invalid `--since` values.

### Fixed
- Optional FastEmbed is now lazy-loaded.
- `HAM_DB_PATH` is respected by package and CLI usage.
- CLI `remember` and `recall` output now reflects actual return shapes.
