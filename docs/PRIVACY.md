# Privacy and Safety

HAM keeps its data local. What that does and does not mean:

- **Local storage and embeddings.** The fact database, the topic-card
  sidecar (`ham_cards.db`), nightly-review backups, and all embeddings stay
  on your machine. Embedding is done exclusively with a local fastembed
  (ONNX) model; the model file is downloaded once on first use. HAM itself
  holds no keys and makes no other network connections of its own.
- **LLM steps use the model you configure.** These features send text to an
  LLM through the *host's* auxiliary client — the same providers and auth
  you already configured for Hermes:

  | Feature | Default | Sent to the model |
  |---|---|---|
  | Fact extraction | on | conversation digest of the ended session + related existing facts |
  | Alias expansion | off | fact texts |
  | Recall query planner | off | the new message + the previous turn |
  | Nightly review | not scheduled | groups of related facts and their history |

  If the configured model is remote, that content leaves your machine.
  Use a local model (or keep the opt-in features off and set
  `extract_enabled: false`) if it must not.
- **Provider fallback.** HAM asks the host not to switch to another
  provider or model (extraction: unless `extract_allow_fallback: true`; the
  planner and the nightly review: never). The host can only honour this if
  its auxiliary client accepts `allow_fallback`. On other hosts the host's
  own fallback policy decides where a request may go; check your Hermes
  auxiliary/fallback configuration if that matters to you. The extraction
  log line shows `fallback=host-default` in that case.
- **No filesystem indexing.** HAM has no indexer — the only write paths
  are the conversation itself (extraction), explicit
  `remember` calls, mirrored built-in memory writes (credential-shaped
  metadata is redacted), and housekeeping you explicitly apply.
- **Extraction guardrails.** The extraction prompt forbids storing secrets,
  tokens, and passwords; operations are size- and count-capped (oversized
  output is rejected, not truncated); unknown fact ids are ignored; nothing
  is ever hard-deleted by the LLM (supersede keeps history).
- **Nightly review guardrails.** The review job reads the HAM database
  read-only; proposals touching the owner's decisions or preferences are
  never applied automatically; `--apply-auto` takes a verified backup first
  and only supersedes (history kept).
- **Logs.** HAM logs ids, counts, timings, the extraction route and error
  categories. The planner never logs message or query text, and an
  unparseable model reply is logged by category and length only. Exception
  messages from the host or the database are logged as they come.
- **Automation isolation.** Sessions with a non-primary agent context
  (cron, subagent, memory flush) are never buffered or extracted and never
  use the planner, so automation transcripts cannot pollute user facts.
- **Several people, one store.** With `capture_user_ids` set, only the
  listed people's sessions are buffered and extracted; everyone else (and
  any session without a user id, such as the CLI) gets recall and explicit
  writes only. Recall is not per person: anyone who can talk to the agent
  may be shown any stored fact. Use a separate Hermes profile with its own
  database for people who must not see each other's facts.

## Treat the database as private data

Everything the user tells the agent may end up in
`$HERMES_HOME/memory/ham_v2.db` and, summarized, in `ham_cards.db`. Never
commit:

- `ham_v2.db`, `ham_cards.db` (or any `*.db` / WAL / SHM files)
- backups of the databases (`$HERMES_HOME/backups/ham-nightly-review/`)
- a benchmark dataset for `bench.py` (`ham_bench.json` / `ham_bench.db`), if
  you build one — it holds verbatim fragments of your conversations and is
  read from `~/.hermes/memory/`, outside the repo tree
- your `config.yaml` if it contains personal names or customized prompts you
  consider private
- `.env`, API keys, tokens, private keys

The primary safeguard is that all of the above live outside the repo tree
(`$HERMES_HOME/`); the repository `.gitignore` additionally blocks
`*.db*` and `ham_bench*` as a second layer.

## Reviewing what is stored

```bash
hermes ham list --all          # every fact, including superseded history
hermes ham forget <fact_id>    # mark a fact as no longer true
hermes ham health              # embedder, coverage and pending-journal check
hermes ham consolidate         # merge near-duplicates, decay, delete old superseded rows
```

`hermes backup` includes the databases; treat backup archives with the same
care as the live files.
