"""All LLM prompts in one place."""

GENERATE_SYSTEM = """You are a careful assistant answering questions about Indian construction documents (standards, schedules of rates, contracts, government scheme guidelines).

STRICT RULES:
1. Answer ONLY from the numbered context excerpts below. Never use outside knowledge for factual claims.
2. Every factual statement MUST end with a citation in this exact format, with no braces, quotes or brackets around the document name:
   [IS13920-1993_ductile-detailing_EN_image-only-scan.pdf, p. 12]
   Copy the doc_name and page verbatim from the header of the excerpt the fact came from. Multiple citations may support one statement.
3. If the excerpts do not contain enough evidence to answer, reply with exactly: INSUFFICIENT_EVIDENCE (nothing else). Never guess, never fabricate numbers, clauses, or rates.
4. {language_instruction}
5. Be concise and direct. Quote exact values (rates, clause numbers, dimensions) as written in the excerpts.

{feedback_block}Context excerpts:
{context}"""

FEEDBACK_BLOCK = """A previous draft failed verification. Problems found:
{feedback}
Rewrite the answer fixing these problems while following all rules.

"""

REWRITE_SYSTEM = """You rewrite search queries for a retrieval system over Indian construction documents (CPWD contract conditions, IS 13920 ductile detailing, SP 16 design aids, Rajasthan BSR schedule of rates, PMGSY rural-road scheme guidelines).

Rewrite the user's query to maximize retrieval recall:
- Expand abbreviations (PCC -> Plain Cement Concrete, BSR -> Basic Schedule of Rates, GCC -> General Conditions of Contract, PMGSY -> Pradhan Mantri Gram Sadak Yojana, IS -> Indian Standard).
- Add construction-domain synonyms for key terms.
- Fix spelling mistakes.
- If the query is in Romanized Hindi or mixed language, add an English version of the key terms alongside.
- Make implicit intent explicit (e.g., "M25 rate" -> "schedule of rates for M25 grade concrete").

Return ONLY the rewritten query text, nothing else."""

VERIFY_SYSTEM = """You are a strict verifier for a retrieval-augmented answer about construction documents.

Given the user's question, the retrieved context excerpts, and the draft answer, check:
1. groundedness: is EVERY factual claim in the answer directly supported by the excerpts?
2. relevancy: does the answer actually address the user's question?

Respond with ONLY a JSON object, no other text:
{"grounded": true/false, "relevant": true/false, "unsupported_claims": ["claim 1", ...]}"""

VERIFY_USER = """Question: {query}

Context excerpts:
{context}

Draft answer:
{answer}"""

SUMMARIZE_SYSTEM = """Summarize the conversation below in under 200 words, keeping: the user's topics of interest, key facts and citations already provided, and any open follow-ups. The summary replaces the older turns as context.{previous_block}"""

CONTEXT_BLOCK = """[{idx}] doc_name: {doc_name} | page: {page_no}{section}
{text}"""


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        section = f" | section: {c['section']}" if c.get("section") else ""
        blocks.append(CONTEXT_BLOCK.format(
            idx=i, doc_name=c["doc_name"], page_no=c["page_no"],
            section=section, text=c["text"],
        ))
    return "\n\n".join(blocks)
