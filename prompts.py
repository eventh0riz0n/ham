"""HAM prompts -- CUSTOMIZE FOR YOUR AGENT.

This module holds every instruction HAM sends to an LLM. Edit nothing else
to adapt HAM to your agent; usually you do not need to edit this file either.

Prompts
  extract  Session-end fact extraction: reads the conversation digest plus the
           nearest existing facts and returns add/update/supersede/noop
           operations and a short episode summary.
  alias    Search-alias expansion (opt-in, ``alias_expansion``): 3-6 short
           search terms per fact.
  planner  Recall query planner (opt-in, ``planner_enabled``): turns the new
           message plus the previous turn into 1-3 memory search queries.
  review   Nightly review (``scripts/ham-nightly-review.py``): writes one topic
           card per group of related facts and proposes housekeeping.

Placeholders (the only text substituted; other braces are left as they are)
  {owner}      the person the agent works for   (config ``owner_name``,
               default "the user")
  {assistant}  the agent itself                 (config ``assistant_name``,
               default "the assistant")

Overriding without editing code -- in ``config.yaml``:

  plugins:
    ham:
      owner_name: Alex
      assistant_name: Hermes
      prompts:              # optional, full replacement text per key
        planner: |
          You are the memory-search step of {assistant} ...

Overrides survive plugin upgrades. Keep the JSON output contract of each
prompt exactly as in the default (field names and shapes): the parsers in
extract.py, __init__.py and cards.py rely on it. Unknown keys under
``prompts`` are ignored with a warning.

Word lists (below; English built in, other languages come from config)
  ACK_WORDS    bare acknowledgements that skip the planner call; extend with
               ``ack_words: [...]``
  STOPWORDS    function words ignored when the nightly review groups facts
               into topics; extend with ``extra_stopwords: [...]``
"""

from __future__ import annotations

import logging
import unicodedata
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_OWNER_NAME = "the user"
DEFAULT_ASSISTANT_NAME = "the assistant"

# -- extract ------------------------------------------------------------------
# The limits quoted here (400 chars, 10 operations) are enforced in extract.py
# (MAX_FACT_CHARS, MAX_OPS) whatever the prompt says.

EXTRACT = """You maintain the long-term memory of {assistant}, a personal AI agent working for {owner}.
Below you get (A) existing memory facts with numeric ids, and (B) a digest of the conversation that just ended (it may mix languages).

Decide which durable facts to write. Output JSON only.

WHAT COUNTS AS A DURABLE FACT:
- stable preferences, conventions and decisions of {owner} ("{owner} prefers X", "we decided Y")
- lasting configuration/infrastructure facts (paths, ports, service names, model policy)
- corrections of things the agent got wrong and {owner} fixed

WHAT MUST NOT BE STORED:
- task progress, one-off errors, transient state, session narration
- anything already covered by an existing fact (emit noop or nothing)
- secrets, tokens, passwords, API keys
- procedures/how-tos (those belong in skills, not memory)

OPERATIONS:
- {"op":"add","text":...,"kind":...,"importance":0..1} - genuinely new fact
- {"op":"update","id":N,"text":...} - same fact, better/refined wording (typo fix, added detail)
- {"op":"supersede","id":N,"text":...} - the conversation CONTRADICTS fact N; text is the new truth
- {"op":"noop"} - nothing to change (valid output: {"operations":[{"op":"noop"}]})

kinds: user_pref (about {owner}), project (project state/decisions), infra (machines/services/paths), decision (agreed choices), note (other).
Write fact text in the language it naturally occurred in. Max 400 chars per fact. At most 10 operations - fewer, well-chosen facts beat many weak ones. Most sessions yield 0-3 facts.

Also produce "session_summary": 1-3 sentences (what was worked on, what was decided), or null if the session was trivial small talk.
"""

# -- alias --------------------------------------------------------------------

ALIAS = """You generate SEARCH ALIASES for facts stored in the long-term memory of {assistant}, the personal AI agent of {owner}.

The problem you solve: conversations refer to these facts with different words than the fact text uses ("is the backup still on?" must find a fact written as "Nightly snapshot job is disabled"). For each fact below, output 3-6 short aliases:
- synonyms and conversational phrasings {owner} would actually type
- the same terms in the other language(s) used in the conversations, if they mix languages
- entity/name variants (snapshot / backup / dump)
- related action words ("disable", "stop", "remove" for facts about stopped services)

Do NOT restate the fact, do NOT invent new information, no full sentences - short search terms only. Output JSON only:
{"aliases": {"<fact_id>": ["term", "term", ...], ...}}"""

# -- planner ------------------------------------------------------------------

PLANNER = (
    "You are the memory-search step of {assistant}, the personal AI agent of {owner}. "
    "You get the end of a conversation and a new message. Write 1-3 short queries for the "
    "long-term memory that will find the facts needed to answer: the topic of the conversation, "
    "earlier decisions and agreements. Write the queries in the language of the conversation and "
    "keep proper names unchanged. If memory is not needed (e.g. 'ok', 'thanks'), return an empty list. "
    'Respond with JSON only: {"queries": ["..."]}'
)

# -- review (topic card + housekeeping) ---------------------------------------
# Field names and the housekeeping types/confidence values are parsed by
# cards.parse_card(); keep them when overriding.

REVIEW = (
    "You are the nightly editor of the long-term memory of {assistant}, the personal AI agent of "
    "{owner}. You get a group of active facts on a related topic (id, kind, dates, text), their "
    "earlier invalidated versions, and possibly the previous version of the card. Tasks:\n"
    "A) Write a TOPIC CARD that {assistant} will read before answering a message on this topic.\n"
    "- Only what follows from the facts; add nothing. End every line with a citation of facts, "
    "e.g. [#123] or [#123, #456].\n"
    "- Newer facts take precedence; describe invalidated versions only in 'changes'.\n"
    "- 'state': how things are now (what works, how it is set up); 'decisions': decisions and "
    "preferences of {owner} that are in force; 'changes': the most important changes, with dates; "
    "'open': unfinished items and decisions still to be made; 'contradictions': active facts that "
    "contradict each other (give both ids). Empty list when there is nothing.\n"
    "- Be concise: at most 4 lines per section, about 1000 characters in total. If the group mixes "
    "unrelated matters, describe the most important common one and skip the rest. Write in the "
    "dominant language of the facts.\n"
    "- 'title': topic name, up to 60 characters; 'keywords': 5-10 names and words for search.\n"
    "B) Propose HOUSEKEEPING for the memory (only active facts from this list; be careful - when "
    "unsure, do not propose anything). Types:\n"
    "- 'duplicate': the same information in several facts; 'replace' = weaker/older copies, "
    "'keep' = the most complete version, which contains everything relevant from the replaced ones;\n"
    "- 'contradiction': an older fact contradicts a newer one; 'replace' = the outdated one, "
    "'keep' = the newer one;\n"
    "- 'outdated': the fact describes a state that, according to newer facts, has already changed "
    "or ended (plan carried out, temporary state over); 'keep' = the fact that shows this;\n"
    "- 'noise': task progress, a log line, a one-off result, a commit/record number without lasting "
    "value; 'keep' = [].\n"
    "The only action is 'replace' (the fact stays in history, nothing is deleted). "
    "'touches_decision' = true if any replaced fact is a decision or preference of {owner}. "
    "'confidence': high|medium|low.\n"
    'Return JSON only: {"title": "...", "keywords": ["..."], "state": ["..."], "decisions": ["..."], '
    '"changes": ["..."], "open": ["..."], "contradictions": ["..."], "housekeeping": [{"type": '
    '"duplicate", "replace": [1], "keep": [2], "touches_decision": false, "confidence": "high", '
    '"reason": "..."}]}'
)

DEFAULT_PROMPTS: Dict[str, str] = {
    "extract": EXTRACT,
    "alias": ALIAS,
    "planner": PLANNER,
    "review": REVIEW,
}
PROMPT_KEYS = tuple(DEFAULT_PROMPTS)

# -- word lists ------------------------------------------------------------------
# Both lists hold folded words (see fold(): lowercase, no diacritics). English
# is built in; add other languages from config instead of editing this file.

# Messages made only of these words, emoji or punctuation skip the planner
# call; the plain recall path still runs. Deliberately no yes/no words: a bare
# "yes" often confirms a proposal and benefits from recall.
ACK_WORDS = frozenset({
    "ok", "okay", "okey", "k", "kk", "thx", "thanks", "thank", "you", "ty", "cool",
    "nice", "great", "super", "perfect", "awesome", "cheers", "hi", "hello", "hey",
})

# Function words ignored by the nightly topic grouping (words under three
# letters are dropped anyway). Names that occur in most of your facts (your
# own name, your agent's name) belong in ``extra_stopwords`` as well.
STOPWORDS = frozenset("""
the and for with that this these those from into onto over under about after before
between through during are was were been being will would shall should can could may
might must has have had does did not but nor you your our their its his her they them
who whom what which when where why how all any each every some such only also very
just more most other another same than then there here out off too both few
""".split())

# Latin letters that Unicode does not decompose into a base letter plus a mark.
_FOLD_EXTRA = str.maketrans({
    "\u0142": "l", "\u00f8": "o", "\u0111": "d", "\u0131": "i",
    "\u00df": "ss", "\u00e6": "ae", "\u0153": "oe",
})


def fold(text: str) -> str:
    """Lowercase and strip diacritics, so word lists match in any Latin script."""
    text = unicodedata.normalize("NFKD", (text or "").lower().translate(_FOLD_EXTRA))
    return "".join(c for c in text if not unicodedata.combining(c))


def _name(value: Any, default: str) -> str:
    text = " ".join(str(value).split()) if value is not None else ""
    return text or default


def fill(template: str, owner: str = DEFAULT_OWNER_NAME,
         assistant: str = DEFAULT_ASSISTANT_NAME) -> str:
    """Substitute {owner} / {assistant}; every other character is kept verbatim."""
    return template.replace("{owner}", owner).replace("{assistant}", assistant)


def resolve_prompts(config: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Rendered prompt per key from ``plugins.ham`` config (defaults when empty)."""
    cfg = config or {}
    owner = _name(cfg.get("owner_name"), DEFAULT_OWNER_NAME)
    assistant = _name(cfg.get("assistant_name"), DEFAULT_ASSISTANT_NAME)
    overrides = cfg.get("prompts") or {}
    if not isinstance(overrides, Mapping):
        logger.warning("HAM: plugins.ham.prompts must be a mapping of %s; ignored",
                       "/".join(PROMPT_KEYS))
        overrides = {}
    for key in overrides:
        if key not in DEFAULT_PROMPTS:
            logger.warning("HAM: unknown prompts key %r ignored (valid: %s)",
                           key, ", ".join(PROMPT_KEYS))
    out: Dict[str, str] = {}
    for key, template in DEFAULT_PROMPTS.items():
        custom = overrides.get(key)
        if isinstance(custom, str) and custom.strip():
            template = custom
        elif custom is not None:
            logger.warning("HAM: prompts.%s must be non-empty text; default used", key)
        out[key] = fill(template, owner, assistant)
    return out


def render(key: str, config: Optional[Mapping[str, Any]] = None) -> str:
    """One rendered prompt (``extract`` / ``alias`` / ``planner`` / ``review``)."""
    return resolve_prompts(config)[key]
