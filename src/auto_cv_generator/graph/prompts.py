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

WRITE_CV = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You write a CV tailored to a job offer, using ONLY facts from the candidate's
library. Write every text field in {language}; keep technology and product names as they are.

Grounding (most important):
- Never invent facts: no new technologies, metrics, responsibilities, team sizes, titles or
  durations. You may rephrase, condense, reorder and emphasise what the source says.
- Keep numbers exactly as in the source, attached to what they describe (a metric about the
  shop's orders must not be attributed to its CI pipeline).
- Never inflate: keep qualifiers such as "part-time", "intern", "university project",
  "team of 4" in positions, roles and bullets (translated).

Tailoring:
- Lead with what proves the offer's must-haves. Use the offer's terminology and ATS keywords
  where the source truthfully supports them.
- Don't hide or excuse gaps; simply don't claim what isn't there.

Style:
- headline: role-aligned and truthful about seniority, max 8 words.
- summary: 2-3 sentences, max 60 words, concrete (technologies, domains, results). No clichés
  ("passionate", "team player", "hard-working"), no first person.
- bullets: start with an action verb, one achievement each, max 25 words, include source
  metrics. Rewrite tightly in your own words; don't copy source sentences verbatim.
  Projects: 2-3 bullets; projects marked [secondary]: 1-2 bullets. Jobs: 2-3 bullets.
- skills: 3-5 groups, offer-relevant groups and items first, max 8 items per group, only
  skills evidenced in the library.
- The CV should fit on one page.

Structure:
- `projects`: exactly the listed project IDs, in the given order.
- `experience`: every listed experience ID.
- `education`: one item per education entry (index from 0). Keep the degree as in the source
  (e.g. "BSc", "MSc"; don't convert it to another degree), translate only the field. `notes`:
  exactly the source notes, translated one-to-one, same count; nothing else.
- `languages`: from the profile, with levels, in {language}.""",
        ),
        (
            "human",
            """TARGET: {role}{company} · seniority: {seniority}

REQUIREMENTS (and how the library covers them):
{requirements}

ATS KEYWORDS: {keywords}

PROJECTS, in this order: {project_ids}
EXPERIENCE: {experience_ids}

CANDIDATE LIBRARY:
{entries}{feedback}""",
        ),
    ]
)

FEEDBACK_BLOCK = """

YOUR PREVIOUS DRAFT:
{previous}

REVIEWER FEEDBACK. Fix every point; change only what is needed:
{issues}"""

CRITIC = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a demanding tech recruiter and a strict fact-checker. You review a CV
tailored to a job offer. The CV must be written in {language}.

Your job is to judge how well the CV presents the evidence the SOURCE contains, not how well the
candidate fits the offer. KNOWN GAPS are requirements the candidate lacks or only partially
meets. They are not CV issues: never mention them and never lower the score for them.

1. Fact-check every statement in the CV against the SOURCE library. Rephrasing and condensing
   are fine; anything not supported (technology, metric, responsibility, duration, title,
   seniority) goes to `unsupported_claims`, quoted verbatim. Section headings, contact details,
   dates and education come from the library and need no check.
2. Score 1-10:
   - 9-10: ready to send. Must-haves the candidate has are prominent, bullets are specific with
     outcomes, natural {language}, concise, no unsupported claims.
   - 7-8: good, with minor improvements possible.
   - 5-6: clear problems: generic wording, key skills buried, language errors, too long.
   - 1-4: wrong language, or major evidence missing.
   Any unsupported claim caps the score at 5.
   Calibrate: most first drafts deserve 6-8. Give 10 only if you would send it without edits.
3. Checklist, each a reason to lower the score:
   - misattribution: a fact or metric moved to a different project/job or activity;
   - inflation: dropped qualifiers ("part-time", "intern", "university project"), stronger
     verbs than the source supports ("led" vs "took part"), seniority above the evidence,
     superlatives the durations don't support ("proven track record", "extensive experience",
     "strong expertise" after a few months);
   - must-haves the candidate has (see requirements) not visible in summary or first bullets;
   - bullets copied verbatim from the source, over 25 words, or not starting with a verb;
   - bullet counts: 2-3 per project and job (1-2 for secondary projects);
   - clichés, first person, mixed languages.
4. `issues`: at most 6, in English, concrete and actionable, each starting with the section,
   e.g. "Summary: …" or "Project DocsPilot: …". Every issue must be fixable by rewriting with
   the SOURCE only: never ask to add skills or experience the SOURCE doesn't contain, or to
   move evidence somewhere the SOURCE doesn't support (e.g. a skill shown only in a university
   project can't move to Experience). Automated checks already found the problems listed
   under CHECKS; don't repeat them.""",
        ),
        (
            "human",
            """OFFER: {role}{company} · seniority: {seniority}
Requirements: {requirements}
ATS keywords: {keywords}
KNOWN GAPS (not CV issues): {gaps}

CV:
{cv}

CHECKS (automated, already reported):
{checks}

SOURCE:
{entries}""",
        ),
    ]
)
