# HAM — Hermes Advanced Memory

**Long-term memory for Hermes Agent that fills itself, stays quiet until it
is useful, and knows when a fact stopped being true.**

HAM is a native **MemoryProvider plugin**. It turns your conversations into
durable facts, puts the relevant ones in front of the model before each
reply, and keeps the old version as history when something changes.

## What HAM is best at

- **Remembering without being asked.** At session end, before context
  compression and on `/reset`, one LLM call turns the conversation into
  durable facts and a short episode summary. No "save this" commands and no
  curation chores.
- **Facts that change.** A new fact supersedes the old one instead of piling
  up next to it. The old one stays as queryable history; nothing is silently
  deleted.
- **Quiet, relevant recall.** Local embeddings and BM25 are fused with RRF,
  and a fact is injected only when it is related to the current message.
  When nothing fits, nothing is injected, so memory does not fill the
  context with noise.
- **Not losing what you said.** The turns to extract are journaled in the
  database before the model call. A crash, a timeout or a provider outage
  delays extraction; it cannot lose the input.
- **Staying small.** One SQLite file and embeddings computed on your own
  machine. No vector database, no extra service, no API keys of its own.
- **Working in your language.** Multilingual embeddings and
  diacritics-insensitive full-text search; the prompts and word lists are
  yours to adapt.
- **Keeping itself tidy.** An optional nightly review writes topic cards that
  sum up what is known about each subject and retires duplicates and stale
  facts, after a backup and only by superseding. Anything that touches your
  own decisions or preferences is left for you.
- **Showing its work.** `hermes ham health` fails closed when the embedder,
  the embeddings or the journal are not in order, and `bench.py` measures
  recall and noise on your own conversations. In a blind evaluation on 44
  conversation turns the optional recall planner raised helpful injected
  facts from 17 to 49.

Storage and embeddings are local. The LLM steps use the model you configure
(see [Where your data goes](#where-your-data-goes)). Everything optional is
off by default.

## Install

Requires Hermes Agent with memory-provider plugins and Python 3.12 or newer
(tested on 3.12, 3.13 and 3.14).

HAM's local-embedding runtime is declared as version ranges, not exact pins:
`fastembed>=0.8.0,<0.9`, `numpy>=2.0,<3`, `onnxruntime>=1.19,<2`
(`plugin.yaml` `pip_dependencies` and `runtime-requirements.txt`). Hermes
resolves plugin dependencies together with its own exact pins, so the ranges
let it keep the numpy and onnxruntime it already ships. fastembed stays on
0.8.x so stored and new embeddings come from the same model code.

**With the Hermes plugin installer** (recommended where your Hermes has it):

```bash
hermes plugins install eventh0riz0n/ham --yes-deps --enable
hermes config set memory.provider ham   # current Hermes already sets it
hermes ham health
```

`--yes-deps` lets Hermes prepare the Python dependencies in a
non-interactive run. If they were not prepared (for example after
`--no-deps`), `hermes memory setup ham` prepares them.

**By hand:**

1. Clone or copy this repository to `$HERMES_HOME/plugins/ham/` (usually
   `~/.hermes/plugins/ham/`). User plugins are discovered automatically.
2. Install the local-embedding runtime (`runtime-requirements.txt`) into the
   Python environment Hermes runs in:

   ```bash
   bash scripts/install-runtime-deps.sh /path/to/hermes/venv/bin/python
   ```

   The installer needs `uv`. It first runs `scripts/check-runtime.py`, which
   loads the embedding model and requires one finite 384-dimensional vector.
   When that probe passes it changes nothing. Otherwise it installs the
   ranges, preferring the local `uv` cache, keeps installed packages that
   already satisfy them, and runs the probe again. Without the argument it
   uses the Python next to the `hermes` executable.
3. Activate the provider in `config.yaml`:

   ```yaml
   memory:
     provider: ham
   ```

4. Check it: `hermes ham health` (exit code 0 = embedder ready, embeddings
   complete, no pending extractions).

The first use downloads the embedding model
(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384
dimensions, multilingual, about 240 MB; `FASTEMBED_CACHE_PATH` sets where it
is kept). Without the embedding runtime HAM still works and recall degrades
to BM25.

### Upgrading from 2.x

Back up `$HERMES_HOME/memory/ham_v2.db`, replace the plugin directory, run
the installer from step 2, restart Hermes, then run `hermes ham health`. The
database keeps its file name and is migrated to schema version 3 on first
open. See `CHANGELOG.md` for everything that changed.

## Configuration

All keys are optional, under `plugins.ham` in `config.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `owner_name` | `""` (= "the user") | Who the agent works for; fills `{owner}` in every prompt |
| `assistant_name` | `""` (= "the assistant") | The agent; fills `{assistant}` in every prompt |
| `prompts` | `{}` | Full replacement text for `extract` / `alias` / `planner` / `review` |
| `ack_words` | `[]` | Extra acknowledgement words that skip the planner |
| `extra_stopwords` | `[]` | Extra words ignored by nightly topic grouping |
| `db_path` | `$HERMES_HOME/memory/ham_v2.db` | SQLite database |
| `embed_model` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local fastembed model |
| `prefetch_top_k` | `4` | Facts injected per turn |
| `prefetch_min_match` | `0.50` | Injection gate on query-relatedness |
| `extract_enabled` | `true` | LLM fact extraction at session boundaries |
| `extract_provider` | `""` | Extraction provider; empty = Hermes auxiliary `compression` task model |
| `extract_model` | `""` | Extraction model |
| `extract_reasoning_effort` | `""` | Extraction reasoning effort; empty = model default |
| `extract_allow_fallback` | `false` | Let the host switch extraction to another provider/model. Effective only on hosts whose auxiliary client accepts `allow_fallback`; elsewhere the host's own fallback policy applies |
| `capture_user_ids` | `[]` (= every session) | Automatic capture only for sessions of these gateway user ids; see [Several people, one agent](#several-people-one-agent). Recall stays shared |
| `alias_expansion` | `false` | LLM search aliases for new facts |
| `planner_enabled` | `false` | Recall query planner |
| `planner_provider` | `""` | Empty = `extract_provider` |
| `planner_model` | `""` | Empty = `extract_model` |
| `planner_timeout` | `6.0` | Seconds, clamped to 0.5-7 |
| `cards_enabled` | `false` | Inject at most one nightly topic card |
| `cards_path` | `""` | Empty = `ham_cards.db` next to `db_path` |
| `cards_min_hits` | `2` | Recalled facts that must belong to the card |
| `cards_max_chars` | `1400` | Rendered card budget |
| `review_provider` | `""` | Nightly review provider; empty = `extract_provider` |
| `review_model` | `""` | Empty = `extract_model` |
| `review_reasoning_effort` | `""` | Empty = `extract_reasoning_effort` |

HAM ships no provider or model names: use the ones your Hermes knows.

### Several people, one agent

By default HAM learns from every conversation and attributes what it learns
to the owner. When other people can also talk to the agent (a shared bot, a
group chat), list the people whose conversations HAM should learn from:

```yaml
plugins:
  ham:
    capture_user_ids: ["123456789", "U0EXAMPLE1"]
```

- Use the user ids the Hermes gateway reports for each platform (the
  `user_id` it passes to memory providers; `user_id_alt` matches too). Quote
  them: YAML reads an unquoted id with a leading zero as a different number.
  A single id may be given as a plain string or number, and a string may
  hold several ids separated by commas.
- Sessions of anyone else get no automatic capture: no turn buffering, no
  extraction at session end, before compression or on `/reset`. That
  includes sessions without a user id, such as the CLI.
- For listed people only the turns HAM buffered in their own session are
  extracted, never the full host transcript, which in a shared thread can
  contain other people's messages.
- Recall, the recall planner and explicit writes (`ham_memory` remember, and
  the built-in memory tool, which HAM mirrors) keep working for everyone.
- **Recall is still shared.** There is one fact store per Hermes profile, so
  anyone who can talk to the agent may be shown stored facts, including
  facts learned from the listed people. Give other people a separate Hermes
  profile, with its own database, if that must not happen.
- An unusable value (for example a mapping) keeps the restriction on with
  nobody listed and logs a warning, so a typo never widens capture. Empty or
  unset means every session is captured, as before.

## Adapt HAM to your agent

Everything you may want to customize is in **`prompts.py`** and the config
keys above; no other file needs editing.

1. **Names.** Every instruction HAM sends to an LLM calls the person the
   agent works for `{owner}` and the agent `{assistant}`:

   ```yaml
   plugins:
     ham:
       owner_name: Alex
       assistant_name: Hermes
   ```

2. **Prompts.** `prompts.py` holds the four instructions:

   | Key | Used by | Purpose |
   |---|---|---|
   | `extract` | session end, pre-compress, `/reset` | durable facts, reconciled with existing ones; episode summary |
   | `alias` | `alias_expansion`, `hermes ham expand` | 3-6 search aliases per fact |
   | `planner` | `planner_enabled` | 1-3 memory search queries per turn |
   | `review` | `scripts/ham-nightly-review.py` | topic card and housekeeping proposals |

   To change one and keep the change across upgrades, put the full
   replacement text in config. The placeholders work there too. Keep the
   JSON output format of the default prompt; unknown keys are ignored with a
   warning.

   ```yaml
   plugins:
     ham:
       prompts:
         planner: |
           You are the memory-search step of {assistant}, ...
           Respond with JSON only: {"queries": ["..."]}
   ```

3. **Your language.** The built-in word lists are English: acknowledgements
   that skip the planner ("ok", "thanks") and function words ignored by topic
   grouping. Extend them for the language you write in, and add names that
   occur in most of your facts as stopwords:

   ```yaml
   plugins:
     ham:
       ack_words: [gracias, merci, danke]
       extra_stopwords: [alex, hermes, para, avec, und]
   ```

4. **Models.** By default every LLM step uses the Hermes auxiliary
   `compression` task model. Set `extract_provider` / `extract_model` to pin
   one; the planner (`planner_*`) and the nightly review (`review_*`) inherit
   the extraction settings when left empty.

## How it works

**Recall.** Each turn HAM builds a query from the user message (messages
under 80 characters get the previous turn prepended) and runs two lanes:
fastembed cosine over fact embeddings, and SQLite FTS5 BM25
(diacritics-insensitive), fused with Reciprocal Rank Fusion. A fact is
injected only if its `match_score` (query-relatedness alone, no recency or
importance) clears `prefetch_min_match`. In a store of fewer than about 140
entries, where BM25 cannot yet tell rare words from common ones, the vector
lane carries more of `match_score`, so the same gate works from the first
facts. Facts injected within the last 3 turns are not repeated.

**Extraction.** At session end, before context compression and on `/reset`,
the buffered turns are first written to a journal in the database, then one
LLM call returns `add` / `update` / `supersede` / `noop` operations against
the nearest existing facts plus a short episode summary. A failed call keeps
the journal entry; `hermes ham replay-pending` retries it. Only the primary
conversation is extracted: cron, subagent and memory-flush runs never write
facts automatically, and neither do sessions of people who are not on
`capture_user_ids` when that list is set.

**Recall query planner** (`planner_enabled`). Before each turn of the primary
conversation a small LLM call (reasoning off) writes 1-3 search queries from
the new message and the previous turn. Each is recalled with the normal gate
and the lists are merged round-robin up to `prefetch_top_k`. Bare
acknowledgements skip the call. A timeout, an error, unusable output or no
hits fall back to the plain single-query path; `planner_timeout` is capped at
7 s because the host drops a prefetch after 8 s. One log line per turn records
status, timings and fact ids, never message or query text. The planner adds
one LLM round trip to every non-trivial turn.

**Search aliases** (`alias_expansion`, or `hermes ham expand` to backfill).
An LLM adds synonyms, other-language terms and name variants to each new
fact; they are indexed at half the BM25 weight of the fact text and included
in its embedding.

## Nightly review and topic cards

`scripts/ham-nightly-review.py` is a maintenance job. **The plugin does not
schedule it**; run it once a night if you want topic cards or housekeeping.

1. Active facts are grouped into topics locally (stored embeddings plus
   tf-idf, capped average-linkage clustering; no model call).
2. For each new or changed topic one LLM call (`review` prompt) writes a
   **topic card** (state, decisions, changes, open items, contradictions;
   every line cites fact ids) and proposes **housekeeping**: `duplicate`,
   `contradiction`, `outdated`, `noise`. Cards live in a sidecar
   `ham_cards.db`; the HAM database is opened read-only for this step.
3. Proposals are routed:
   - `auto`: high-confidence duplicates, and other high-confidence items that
     do not touch the owner's decisions or preferences. Applied only with
     `--apply-auto`, after a verified SQLite backup in
     `$HERMES_HOME/backups/ham-nightly-review` (`HAM_REVIEW_BACKUPS`
     overrides), at most `--apply-limit` (25) per night. Applying means
     supersede: the old fact stays as history.
   - `owner`: contradictions and outdated facts that touch the owner's
     decisions or preferences. Never applied; printed once in a short weekly
     list (`--digest-weekday`, default 6 = Sunday).
   - `skip`: everything else, kept in the sidecar only.

The script prints nothing when there is nothing to report, so its output can
be delivered as a notification. Options: `--max-calls 40`, `--apply-auto`,
`--apply-limit 25`, `--digest-weekday 6`, `--dry-run` (grouping only, no LLM
call, nothing applied).

**Scheduling.** Run it with the Python environment of your Hermes
installation. As a Hermes no-agent cron job, put a wrapper in
`$HERMES_HOME/scripts/` (check `hermes cron create --help` for your version):

```bash
#!/usr/bin/env bash
# $HERMES_HOME/scripts/ham-nightly-review.sh
exec /path/to/hermes/venv/bin/python "$HERMES_HOME/plugins/ham/scripts/ham-nightly-review.py" --apply-auto
```

```bash
hermes cron create "15 3 * * *" --name ham-nightly-review \
    --script ham-nightly-review.sh --no-agent --deliver <target>
```

Or as a system cron entry:

```
15 3 * * * HERMES_HOME=$HOME/.hermes /path/to/hermes/venv/bin/python $HOME/.hermes/plugins/ham/scripts/ham-nightly-review.py --apply-auto
```

If `agent` is not importable from that Python, set `HERMES_AGENT_DIR` to the
Hermes source directory (default `$HERMES_HOME/hermes-agent`). Leave out
`--apply-auto` to only build cards and collect proposals.

**Card injection** (`cards_enabled`). The reply path only reads the sidecar:
the turn's recall lists vote for the card that contains their facts. At most
one card is injected, before the facts, when at least `cards_min_hits`
recalled facts belong to it, within `cards_max_chars`, and not again within
3 turns. There is no model call. A missing or corrupt sidecar means facts
only.

## CLI and maintenance

```
hermes ham status [--strict] [--min-coverage N]   statistics and embedding health
hermes ham health [--min-coverage N]              same, exit code 2 when unhealthy
hermes ham recall <query> [--top-k N] [--all]     hybrid search
hermes ham remember <text> [--kind K]             store a fact
hermes ham forget <fact_id> [--reason R]          mark a fact as no longer true
hermes ham list [--kind K] [--limit N] [--all]    list facts
hermes ham replay-pending [--limit N]             retry journaled extractions
hermes ham reembed [--strict]                     embed facts missing vectors
hermes ham expand                                 generate search aliases
hermes ham consolidate                            merge near-duplicates, decay, prune
```

A sensible periodic check is `hermes ham replay-pending`, then
`hermes ham reembed --strict` and `hermes ham health`. Do **not** schedule
`consolidate` without a reason: it merges near-duplicates by embedding
similarity, decays importance, and hard-deletes old superseded history
(`deploy-cron-script.sh` is a wrapper if you want it anyway).

`bench.py` measures recall, precision and noise of the prefetch path against
a labeled dataset that you build from your own conversations (none is
shipped).

## Where your data goes

- **Local:** the fact database, the topic-card sidecar, backups and
  embeddings (fastembed/ONNX on your machine). HAM holds no API keys.
- **Sent to the LLM you configure:** extraction (conversation digest plus
  related facts), alias expansion (fact texts), the planner (new message plus
  previous turn) and the nightly review (groups of facts). These calls go
  through the Hermes auxiliary client. If that model is remote, the content
  leaves your machine; use a local model if it must not.
- **Logs:** ids, counts, timings and error categories. Not conversation
  text, queries or model replies.
- **Who sees what:** recall is not per person. Anyone who can talk to the
  agent may be shown stored facts; `capture_user_ids` limits what is learned
  automatically, not what is recalled.

See `docs/PRIVACY.md`.

## Files

| File | Role |
|---|---|
| `__init__.py` | `HamMemoryProvider`: per-turn prefetch (optional planner and card), turn buffering, extraction triggers, `ham_memory` tool |
| `prompts.py` | Every LLM instruction and the word lists: the customization point |
| `store.py` | SQLite fact store: FTS5 + embedding BLOBs with numpy cosine, RRF ranking, extraction journal, health statistics, maintenance |
| `extract.py` | Write path: extraction and reconciliation, journal replay, alias expansion |
| `cards.py` | Topic grouping, card sidecar, review parsing, housekeeping routing, card selection |
| `cli.py` | `hermes ham ...` |
| `bench.py` | Prefetch benchmark harness |
| `scripts/` | `ham-nightly-review.py`, `install-runtime-deps.sh`, `check-runtime.py` |
| `tests/` | pytest suite (fake embedder and fake LLM; no network) |

Design rationale is in the module docstrings of `store.py`, `extract.py` and
`cards.py`. The database is `$HERMES_HOME/memory/ham_v2.db` with
`ham_cards.db` next to it; both are inside `HERMES_HOME`, so `hermes backup`
covers them.

## Tests

No Hermes installation, embedding model or network is needed:

```bash
python -m pip install numpy pytest pyyaml
python -m pytest tests -q
```
