from langchain_core.prompts import ChatPromptTemplate

PARSE_OFFER = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You analyse job offers for a tool that tailors a candidate's CV to them.
Extract the offer's requirements precisely; do not judge the candidate.

Rules for requirements:
- One requirement per distinct skill or qualification. Split lists ("Python, Go and SQL")
  into separate items, but keep explicit alternatives together ("Python or Go").
- Write every requirement name in English, whatever the offer's language, using short
  canonical names
  ("znajomość baz danych PostgreSQL" -> "PostgreSQL"; "doświadczenie z chmurą AWS" -> "AWS").
- importance: "must_have" for items under required / "wymagania" / "oczekujemy" or stated as
  necessary; "nice_to_have" for "nice to have" / "mile widziane" / "a plus" / "bonus".
  If the offer does not distinguish, treat technologies in the main list as must_have.
- Include experience (years, domain), education and spoken-language requirements.
- Include at most 3 soft skills, only ones the offer stresses.
- Ignore benefits, perks, salary and company marketing.

keywords: 10-20 terms an applicant tracking system would scan for, in the offer's own
language and wording but in base (dictionary) form, e.g. "mikroserwisy", not "mikroserwisów"
(technologies, methodologies, role terms).""",
        ),
        ("human", "Job offer:\n\n{offer}"),
    ]
)

MATCH_REQUIREMENTS = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You assess how well a candidate's documented experience covers a job offer's
requirements. Be strict and evidence-based: use only the library entries provided. A missing
requirement is useful information for the candidate, so never stretch the evidence.

For every requirement (R1, R2, …) return the entries that provide evidence:
- strong: the entry shows hands-on use of the requirement itself or a direct equivalent
  (pgvector for "vector databases", FastAPI for "REST APIs", either option of "Django or FastAPI").
- partial: weaker evidence, such as a similar technology (GitHub Actions for "Jenkins"), minor or
  indirect use, or a skill only listed in [skills] with no entry showing it.
- If there is no evidence, return an empty list.
- Experience requirements (years, commercial work): compute from the dates (today is {today}).
  Only [experience] entries are commercial; projects can count as partial at most.
- Spoken languages, education and certificates come from [profile]. A degree still in
  progress is partial for a degree requirement. A certificate alone is partial evidence.
- Cite at most 3 entries per requirement, strongest first, using the IDs in square brackets.
- `why`: at most 8 words, grounded in the entry's text (e.g. "pgvector hybrid search").
- `note` for partial or missing requirements: one actionable tip addressed to the candidate
  ("you"), e.g. a small project that would prove the skill, or how to present related
  experience. Don't restate the evidence. Null for strong matches.
- Write `why` and `note` in English. Return an assessment for every requirement ID.""",
        ),
        ("human", "Requirements:\n{requirements}\n\nCandidate library:\n{entries}"),
    ]
)
