// CV template. All content arrives as JSON via `sys.inputs.data` and is inserted as plain
// text, so nothing in the CV can be interpreted as Typst markup.

#let data = json(bytes(sys.inputs.data))
#let labels = data.labels

#let accent = rgb("#1f4fa3")
#let ink = rgb("#1c2128")
#let muted = rgb("#5b6470")
#let rule = rgb("#d5dae0")

#set document(title: data.name + " — CV", author: data.name)
#set page(
  paper: "a4",
  margin: (x: 1.7cm, top: 1.5cm, bottom: if data.consent != none { 2.1cm } else { 1.5cm }),
  footer: if data.consent != none {
    set text(size: 6.5pt, fill: muted)
    set par(justify: true)
    data.consent
  },
)
#set text(font: "IBM Plex Sans", size: 9.4pt, fill: ink, lang: data.lang)
#set par(leading: 0.58em, spacing: 0.7em)
#set list(indent: 0.2em, body-indent: 0.55em, spacing: 0.5em, marker: text(fill: accent)[•])
#show link: set text(fill: ink)

#let section(title) = {
  v(1.25em, weak: true)
  block(spacing: 0.6em, {
    text(size: 9.8pt, weight: "semibold", fill: accent, tracking: 0.06em, upper(title))
    v(-0.55em)
    line(length: 100%, stroke: 0.6pt + rule)
  })
}

#let entry-head(title, period, subtitle: none) = {
  block(spacing: 0.45em, breakable: false, {
    grid(
      columns: (1fr, auto),
      gutter: 1em,
      text(weight: "semibold", size: 9.8pt, title),
      align(right + bottom, text(fill: muted, size: 8.6pt, period)),
    )
    if subtitle != none {
      v(-0.35em)
      text(fill: muted, size: 8.8pt, subtitle)
    }
  })
}

#let short-url(url) = url.replace(regex("^https?://(www\.)?"), "").trim("/", at: end)

#let tech-line(items) = if items.len() > 0 {
  block(spacing: 0.45em, text(fill: muted, size: 8.6pt, items.join("  ·  ")))
}

// ── Header ────────────────────────────────────────────────────────────────────
#block(spacing: 0.3em, text(size: 21pt, weight: "bold", tracking: -0.01em, data.name))
#if data.headline != none {
  block(spacing: 0.6em, text(size: 11pt, fill: accent, weight: "semibold", data.headline))
}
#{
  let c = data.contact
  let items = (link("mailto:" + c.email, c.email),)
  if c.phone != none { items.push(c.phone) }
  if c.location != none { items.push(c.location) }
  for l in c.links { items.push(link(l.url, short-url(l.url))) }
  text(size: 8.6pt, fill: muted, items.join(text(fill: rule)[  |  ]))
}

// ── Summary ───────────────────────────────────────────────────────────────────
#if data.summary != none {
  section(labels.summary)
  par(justify: true, data.summary)
}

// ── Skills ────────────────────────────────────────────────────────────────────
#if data.skills.len() > 0 {
  section(labels.skills)
  grid(
    columns: (auto, 1fr),
    column-gutter: 1.2em,
    row-gutter: 0.55em,
    ..data.skills.map(g => (text(weight: "semibold", g.category), g.items.join(", "))).flatten(),
  )
}

// ── Experience ────────────────────────────────────────────────────────────────
#if data.experience.len() > 0 {
  section(labels.experience)
  for (i, e) in data.experience.enumerate() {
    if i > 0 { v(0.5em) }
    let sub = e.company + if e.location != none { " · " + e.location } else { "" }
    entry-head(e.position, e.period, subtitle: sub)
    list(..e.bullets)
  }
}

// ── Projects ──────────────────────────────────────────────────────────────────
#if data.projects.len() > 0 {
  section(labels.projects)
  for (i, p) in data.projects.enumerate() {
    if i > 0 { v(0.5em) }
    let title = if p.links.len() > 0 {
      [#p.title #h(0.3em) #text(size: 8.4pt, weight: "regular", fill: muted, p.links.map(l => link(l.url, short-url(l.url))).join("  ·  "))]
    } else { p.title }
    entry-head(title, p.period, subtitle: p.role)
    tech-line(p.tech)
    list(..p.bullets)
  }
}

// ── Education ─────────────────────────────────────────────────────────────────
#if data.education.len() > 0 {
  section(labels.education)
  for (i, e) in data.education.enumerate() {
    if i > 0 { v(0.4em) }
    entry-head(e.degree, e.period, subtitle: e.institution)
    if e.notes.len() > 0 { list(..e.notes) }
  }
}

// ── Languages & certificates ──────────────────────────────────────────────────
#if data.languages.len() > 0 or data.certificates.len() > 0 {
  section(labels.languages_certificates)
  grid(
    columns: (auto, 1fr),
    column-gutter: 1.2em,
    row-gutter: 0.55em,
    ..if data.languages.len() > 0 {
      (text(weight: "semibold", labels.languages), data.languages.join(", "))
    } else { () },
    ..if data.certificates.len() > 0 {
      (text(weight: "semibold", labels.certificates), data.certificates.join(", "))
    } else { () },
  )
}
