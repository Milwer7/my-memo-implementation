"""All prompts used by MeMo.

The paper's prompts live in its (unreleased) supplementary material, so these are a
reconstruction from the descriptions in Sec. 4.1 (data synthesis), Sec. 4.4 and App. J
(multi-turn protocol). Every Generator / Executive prompt asks for a JSON object.
"""

from __future__ import annotations

import json

# --------------------------------------------------------------------------------------
# Shared rules
# --------------------------------------------------------------------------------------

SELF_CONTAINED_RULES = """\
- Every question must be fully self-contained: someone who has never seen the source must \
understand exactly what is asked. Always name people, places, organizations, works, events \
and dates explicitly.
- Never use pronouns without an antecedent in the same question, and never refer to the \
source itself ("the text", "the passage", "the document", "the author", "the above", \
"this chapter", "the table").
- Never mention document ids, file names, chunk numbers or anything about where the fact came from.
- Answers must be correct according to the source, concise and complete (a phrase or 1-2 sentences)."""

GENERATOR_SYSTEM = (
    "You are a meticulous knowledge-distillation assistant. You turn source text into "
    "high-quality question-answer pairs for training a model that must later answer "
    "questions about this knowledge without seeing the source. Always reply with a single "
    "valid JSON object and nothing else."
)


def _source_block(title: str, text: str) -> str:
    head = f"Title: {title}\n" if title else ""
    return f"SOURCE\n<<<\n{head}{text}\n>>>"


def _qa_block(pairs: list[dict], with_ids: bool = True) -> str:
    lines = []
    for i, p in enumerate(pairs):
        prefix = f"[{i}] " if with_ids else "- "
        lines.append(f"{prefix}Q: {p['question']}\n    A: {p['answer']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Step 1: fact extraction (direct + indirect)
# --------------------------------------------------------------------------------------


def step1_direct(title: str, text: str, max_pairs: int) -> list[dict]:
    user = f"""Extract every EXPLICITLY STATED fact from the source as question-answer pairs.

Rules:
- One atomic fact per pair. Cover the whole source: names, dates, numbers, places, roles, \
relationships between entities, events, definitions, attributes.
- Only facts that are stated in the source; do not add outside knowledge.
{SELF_CONTAINED_RULES}
- Produce up to {max_pairs} pairs; prefer coverage over repetition.

{_source_block(title, text)}

Reply with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


def step1_indirect(title: str, text: str, max_pairs: int) -> list[dict]:
    user = f"""Write question-answer pairs about information that is NOT stated verbatim but \
can be INFERRED from the source by combining or interpreting what it says.

Target, for example:
- relationships between entities that follow from several statements (e.g. X is Y's grandmother);
- temporal ordering, durations and ages computed from stated dates;
- causes, consequences, motivations and purposes;
- comparisons (older/larger/first/last) between entities in the source;
- roles, categories and implicit attributes of entities.

Rules:
- Every answer must be firmly supported by the source (entailed or very strongly implied).
- Prefer pairs that require connecting two or more statements.
{SELF_CONTAINED_RULES}
- Produce up to {max_pairs} pairs.

{_source_block(title, text)}

Reply with JSON: {{"qa_pairs": [{{"question": "...", "answer": "..."}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Step 2: consolidation
# --------------------------------------------------------------------------------------


def step2_consolidate(pairs: list[dict], max_pairs: int) -> list[dict]:
    user = f"""Below are question-answer pairs extracted from one source. Find pairs that share a \
common underlying context (same entity, same time period, same event, same relationship type, \
or a chain where one answer is the subject of another question) and merge each such cluster \
into ONE new question-answer pair that requires all of the combined facts.

Rules:
- Each merged question must need at least two of the original facts to answer.
- The merged answer integrates those facts into one coherent answer.
- Do not invent facts beyond the given pairs.
{SELF_CONTAINED_RULES}
- Produce up to {max_pairs} merged pairs. Skip clusters that would be artificial.

PAIRS
{_qa_block(pairs)}

Reply with JSON: {{"merged_pairs": [{{"question": "...", "answer": "...", "source_ids": [0, 3]}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Step 3: verification and rewriting
# --------------------------------------------------------------------------------------


def step3_verify(title: str, text: str, pairs: list[dict]) -> list[dict]:
    user = f"""Check each question-answer pair below for SELF-CONTAINMENT and CORRECTNESS.

A pair is self-contained if a reader who has never seen the source can understand the question \
unambiguously and the answer is correct with respect to the source. Typical failures: unresolved \
pronouns ("What did they propose?"), implicit references ("as noted above", "in the story", \
"the company"), missing names or dates that make the question ambiguous.

For each pair choose a verdict:
- "keep": already self-contained and correct.
- "rewrite": fixable; provide a corrected question and answer, using the source to resolve \
references (replace pronouns and vague references with explicit names, dates, titles).
- "discard": wrong, unsupported, trivial, or impossible to make unambiguous.

{_source_block(title, text)}

PAIRS
{_qa_block(pairs)}

Reply with JSON: {{"results": [{{"id": 0, "verdict": "keep|rewrite|discard", \
"question": "only for rewrite", "answer": "only for rewrite"}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


def step3_recheck(pairs: list[dict]) -> list[dict]:
    user = f"""Each question-answer pair below was rewritten to be self-contained. WITHOUT any \
source text, judge whether the question can be understood unambiguously in isolation (explicit \
entities, no dangling pronouns or references to an unseen document).

PAIRS
{_qa_block(pairs)}

Reply with JSON: {{"results": [{{"id": 0, "self_contained": true}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Step 4: entity surfacing
# --------------------------------------------------------------------------------------


def step4_entities(pairs: list[dict], per_entity: int) -> list[dict]:
    user = f"""The question-answer pairs below describe facts from one source. Identify the NAMED \
ENTITIES they mention (people, places, organizations, works, events, products...). For each \
entity, first aggregate everything the pairs say about it (attributes and relationships to other \
named entities). Then write entity-surfacing pairs: the QUESTION describes the entity only through \
its attributes and relationships, WITHOUT naming it, and the ANSWER is the entity's name.

Rules:
- Write {per_entity} pairs per entity at varying complexity: some use a single distinctive fact, \
others combine two or three facts (multi-fact clues).
- The description must identify the entity uniquely given the facts; you may name OTHER related \
entities in the question.
- Use only the facts in the pairs.
{SELF_CONTAINED_RULES}

PAIRS
{_qa_block(pairs, with_ids=False)}

Reply with JSON: {{"entities": [{{"name": "...", "pairs": [{{"question": "...", "answer": "..."}}]}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Step 5: cross-document synthesis
# --------------------------------------------------------------------------------------


def step5_cross(sets: list[list[dict]], max_pairs: int) -> list[dict]:
    blocks = "\n\n".join(f"SET {chr(65 + i)}\n{_qa_block(s, with_ids=False)}" for i, s in enumerate(sets))
    user = f"""The sets below contain question-answer pairs about topically related sources. Find \
CROSS-SET connections and write new question-answer pairs that can only be answered by combining \
facts from at least two different sets:

1. Converging clues: different sets give complementary facts about the SAME entity (or about \
entities linked by a relationship, e.g. a person in one set and their birthplace described in \
another). Write questions that chain or combine these facts, including multi-hop questions \
("Who founded the company that produced X?") and entity-identification questions that describe \
the entity using clues from several sets.
2. Parallel properties: DIFFERENT entities across sets share an attribute or role, or can be \
compared (dates, sizes, locations, occupations). Write comparative or analogical questions.

Rules:
- Every new pair must combine facts from at least two sets. Do not repeat single-set facts.
- Use only facts given in the sets; never invent links that are not supported.
{SELF_CONTAINED_RULES}
- Produce up to {max_pairs} pairs. If the sets have no genuine connection, return an empty list.

{blocks}

Reply with JSON: {{"qa_pairs": [{{"type": "converging|parallel", "question": "...", "answer": "..."}}]}}"""
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Memory model (must match between training and inference)
# --------------------------------------------------------------------------------------

MEMORY_SYSTEM = "You are a memory model. Answer the question concisely from what you know."


def memory_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": MEMORY_SYSTEM}, {"role": "user", "content": question}]


# --------------------------------------------------------------------------------------
# Executive model: structured multi-turn protocol (Sec. 4.4, App. J)
# --------------------------------------------------------------------------------------

EXECUTIVE_SYSTEM = (
    "You are the reasoning module of a question-answering system. You cannot see any documents. "
    "Your only source of knowledge about the relevant corpus is a MEMORY model: a small model that "
    "was trained on that corpus and answers short, self-contained questions. The memory model has "
    "no conversation history, so every question you send it must be fully self-contained and "
    "should target ONE fact. It can be wrong or say it does not know; cross-check important facts. "
    "Always reply with a single valid JSON object and nothing else."
)


def _memory_log(qas: list[dict]) -> str:
    if not qas:
        return "(none yet)"
    return "\n".join(f"- Q: {x['question']}\n  A: {x['answer']}" for x in qas)


def stage1_grounding(question: str, max_queries: int) -> list[dict]:
    user = f"""USER QUESTION
{question}

STAGE 1 - GROUNDING. Decompose the user question into atomic, clue-probing sub-questions for the \
memory model. Each sub-question targets a single identifying constraint or fact in the user \
question (an entity, a date, a relationship, an attribute). Use as many as needed, at most \
{max_queries}.

Reply with JSON: {{"reasoning": "short", "sub_questions": ["...", "..."]}}"""
    return [{"role": "system", "content": EXECUTIVE_SYSTEM}, {"role": "user", "content": user}]


def stage2_entity(
    question: str,
    grounding: list[dict],
    history: list[dict],
    candidates: list[dict],
    streaks: dict[str, int],
    turn: int,
    budget: int,
    max_queries: int,
) -> list[dict]:
    cand = json.dumps(candidates, ensure_ascii=False) if candidates else "[]"
    streak_txt = "\n".join(f"- {k}: {v} unanswered/uncertain memory replies" for k, v in streaks.items()) or "(none)"
    user = f"""USER QUESTION
{question}

GROUNDING (memory replies to your stage-1 sub-questions)
{_memory_log(grounding)}

ENTITY-IDENTIFICATION HISTORY
{_memory_log(history)}

CURRENT CANDIDATES (your ranking from the previous turn)
{cand}

UNCERTAINTY STREAKS (candidates the memory model repeatedly could not corroborate)
{streak_txt}

STAGE 2 - ENTITY IDENTIFICATION, turn {turn}/{budget}.
Most questions hinge on a key entity (the person, work, place, organization... the question is \
really about, or the bridge entity of a multi-hop question). Narrow down which entity it is.
- Propose/maintain a ranked list of candidate entities (rank 1 = most likely).
- Ask the memory model targeted, self-contained verification questions that discriminate between \
candidates (e.g. "Who directed <candidate film>?"). At most {max_queries} questions.
- Deprioritize candidates with high uncertainty streaks.
- Set status:
  "confirmed" if the evidence pins a single entity (fill confirmed_entity),
  "searching" to keep going (provide questions),
  "not_applicable" if the question does not hinge on identifying an entity,
  "no_candidates" if the memory gives you nothing to work with.

Reply with JSON: {{"reasoning": "short", "status": "searching|confirmed|not_applicable|no_candidates", \
"candidates": [{{"name": "...", "rank": 1}}], "confirmed_entity": null, "questions": ["..."]}}"""
    return [{"role": "system", "content": EXECUTIVE_SYSTEM}, {"role": "user", "content": user}]


def stage3_seek(
    question: str,
    entity: str | None,
    entity_confirmed: bool,
    grounding: list[dict],
    entity_log: list[dict],
    seek_log: list[dict],
    known_facts: list[str],
    turn: int,
    budget: int,
    max_queries: int,
) -> list[dict]:
    if entity:
        ent = f"{entity} ({'confirmed in stage 2' if entity_confirmed else 'best guess, NOT confirmed'})"
    else:
        ent = "(no key entity identified)"
    facts = "\n".join(f"- {f}" for f in known_facts) or "(none yet)"
    user = f"""USER QUESTION
{question}

KEY ENTITY: {ent}

GROUNDING
{_memory_log(grounding)}

ENTITY-IDENTIFICATION LOG
{_memory_log(entity_log)}

ANSWER-SEEKING LOG
{_memory_log(seek_log)}

KNOWN FACTS (your running notes)
{facts}

STAGE 3 - ANSWER SEEKING, turn {turn}/{budget}.
Gather the remaining facts needed to answer the user question by asking the memory model targeted, \
self-contained follow-up questions (at most {max_queries}). Update your known facts (keep only \
facts you trust; drop ones contradicted by stronger evidence).
- If the evidence shows the key entity is wrong, set pivot_entity to the replacement entity.
- Set action to "answer" once you have enough evidence, otherwise "ask".

Reply with JSON: {{"reasoning": "short", "action": "ask|answer", "known_facts": ["..."], \
"pivot_entity": null, "questions": ["..."]}}"""
    return [{"role": "system", "content": EXECUTIVE_SYSTEM}, {"role": "user", "content": user}]


def final_synthesis(
    question: str,
    entity: str | None,
    entity_confirmed: bool,
    evidence: list[dict],
    known_facts: list[str],
) -> list[dict]:
    ent = ""
    if entity:
        ent = f"\nKEY ENTITY: {entity} ({'confirmed' if entity_confirmed else 'unconfirmed best guess'})\n"
    facts = "\n".join(f"- {f}" for f in known_facts) or "(none)"
    user = f"""USER QUESTION
{question}
{ent}
MEMORY EVIDENCE
{_memory_log(evidence)}

KNOWN FACTS
{facts}

Write the final answer to the user question using the evidence. Weigh consistent, corroborated \
replies over isolated ones. Give a short, direct answer (a name, date, number or short phrase when \
possible). If the evidence is insufficient, give your best-supported guess anyway.

Reply with JSON: {{"reasoning": "short", "answer": "..."}}"""
    return [{"role": "system", "content": EXECUTIVE_SYSTEM}, {"role": "user", "content": user}]


def unstructured_turn(question: str, log: list[dict], turn: int, budget: int, max_queries: int) -> list[dict]:
    user = f"""USER QUESTION
{question}

MEMORY Q&A SO FAR
{_memory_log(log)}

Turn {turn}/{budget}. Either answer now (if you have enough evidence) or ask the memory model a \
new batch of self-contained sub-questions (at most {max_queries}) that target the remaining gaps.

Reply with JSON: {{"reasoning": "short", "action": "ask|answer", "questions": ["..."], "answer": "..."}}"""
    return [{"role": "system", "content": EXECUTIVE_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# Baselines + judge
# --------------------------------------------------------------------------------------

QA_SYSTEM = "You are a precise question-answering assistant. Reply with a single valid JSON object."


def rag_answer(question: str, passages: list[tuple[str, str]]) -> list[dict]:
    ctx = "\n\n".join(f"[{i + 1}] {t}\n{p}" for i, (t, p) in enumerate(passages)) or "(no context)"
    user = f"""CONTEXT
{ctx}

QUESTION
{question}

Answer using the context (it may contain irrelevant passages). Give a short, direct answer \
(a name, date, number or short phrase when possible). If the context is insufficient, give your best guess.

Reply with JSON: {{"reasoning": "short", "answer": "..."}}"""
    return [{"role": "system", "content": QA_SYSTEM}, {"role": "user", "content": user}]


def no_context_answer(question: str) -> list[dict]:
    user = f"""QUESTION
{question}

Give a short, direct answer (a name, date, number or short phrase when possible). If unsure, give \
your best guess.

Reply with JSON: {{"reasoning": "short", "answer": "..."}}"""
    return [{"role": "system", "content": QA_SYSTEM}, {"role": "user", "content": user}]


JUDGE_SYSTEM = (
    "You are a strict but fair grader for a question-answering benchmark. Reply with a single valid JSON object."
)


def judge(question: str, gold: list[str], predicted: str) -> list[dict]:
    golds = "\n".join(f"- {g}" for g in gold)
    user = f"""QUESTION
{question}

GOLD ANSWER(S) (any one is acceptable)
{golds}

PREDICTED ANSWER
{predicted}

Is the predicted answer correct? It is correct if it conveys the same meaning as a gold answer \
(paraphrases, extra correct detail, different but equivalent formats of names/dates/numbers are \
fine). It is incorrect if it gives a different entity/value, hedges between several options, \
contradicts the gold answer, or does not answer.

Reply with JSON: {{"reason": "one sentence", "correct": true}}"""
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
