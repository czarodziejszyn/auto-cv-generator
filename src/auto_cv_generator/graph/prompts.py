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
- Use short canonical names in English, whatever the offer's language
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
