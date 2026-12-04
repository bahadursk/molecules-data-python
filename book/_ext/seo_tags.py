"""Search-engine tags for the book website.

Adds to every page:
  * a short, readable <title> ("RDKit I: Drawing ... | Coding Molecules")
  * <meta name="description"> taken from the chapter's opening paragraph
  * Open Graph and Twitter card tags, so shared links show a picture
On the home page it also adds schema.org JSON-LD for both books and the
author, Google Scholar (Highwire) citation tags, and the Google / Bing
site-verification tags when their codes are set in _config.yml.

At the end of the build it writes sitemap.xml next to the pages.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from docutils import nodes

SITE_NAME = "Coding Molecules"
TITLE_SUFFIX = " | Coding Molecules: Python for Chemistry and Science"

HOME_TITLE = (
    "Coding Molecules: Python, Data Science and AI for Chemistry and "
    "Materials Science (free online book)"
)
HOME_DESCRIPTION = (
    "Free interactive book on coding for chemistry: Python for chemists, "
    "scientists and researchers, with cheminformatics, data science and "
    "machine learning, plus runnable code."
)
KEYWORDS = [
    "coding for chemistry", "chemistry coding", "Python for chemistry",
    "Python for chemists", "Python for science", "Python for scientists",
    "Python for research", "scientific programming in Python",
    "scientific computing", "cheminformatics", "RDKit",
    "computational chemistry", "chemical data science",
    "machine learning in chemistry", "machine learning for materials science",
    "materials informatics", "AI in chemistry", "AI drug discovery", "QSAR",
    "molecular property prediction", "Jupyter notebooks", "NumPy", "pandas",
    "SciPy", "scikit-learn", "PyTorch",
]

AUTHOR = {
    "@type": "Person",
    "@id": "https://orcid.org/0000-0002-7098-5429",
    "name": "Dr. Bahadur Sk",
    "givenName": "Bahadur",
    "familyName": "Sk",
    "sameAs": ["https://orcid.org/0000-0002-7098-5429"],
    "affiliation": {
        "@type": "CollegeOrUniversity",
        "name": "Koneru Lakshmaiah Education Foundation (Deemed to be University)",
        "address": {
            "@type": "PostalAddress",
            "addressLocality": "Vaddeswaram, Guntur",
            "addressRegion": "Andhra Pradesh",
            "postalCode": "522302",
            "addressCountry": "IN",
        },
    },
}


def _json_ld(site: str) -> dict:
    author_ref = {"@id": AUTHOR["@id"]}
    book1 = {
        "@type": "Book",
        "@id": site + "#book",
        "name": "Coding Molecules: Python, Data Science and AI for Chemistry and Materials Science",
        "alternateName": "Molecules, Data and Python",
        "author": author_ref,
        "url": site,
        "image": site + "_static/cover.png",
        "inLanguage": "en",
        "datePublished": "2026",
        "description": HOME_DESCRIPTION,
        "keywords": ", ".join(KEYWORDS),
        "genre": ["Chemistry", "Computer programming", "Machine learning"],
        "about": [
            {"@type": "Thing", "name": "Python programming for chemistry"},
            {"@type": "Thing", "name": "Cheminformatics"},
            {"@type": "Thing", "name": "Machine learning in chemistry and materials science"},
            {"@type": "Thing", "name": "Artificial intelligence for drug discovery"},
        ],
        "educationalLevel": "Beginner to advanced",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "isAccessibleForFree": True,
        "sameAs": ["https://doi.org/10.5281/zenodo.24583664"],
        "workExample": [
            {
                "@type": "Book",
                "bookFormat": "https://schema.org/EBook",
                "name": "Coding Molecules (free online edition)",
                "url": site,
                "identifier": {"@type": "PropertyValue", "propertyID": "DOI",
                               "value": "10.5281/zenodo.24583665"},
                "isAccessibleForFree": True,
            },
            {
                "@type": "Book",
                "bookFormat": "https://schema.org/EBook",
                "name": "Coding Molecules (Kindle edition)",
                "url": "https://www.amazon.com/dp/B0HHYGW3KS",
                "identifier": {"@type": "PropertyValue", "propertyID": "ASIN",
                               "value": "B0HHYGW3KS"},
                "publisher": {"@type": "Organization", "name": "Amazon Kindle Direct Publishing"},
            },
            {
                "@type": "Book",
                "bookFormat": "https://schema.org/Paperback",
                "name": "Coding Molecules (paperback)",
                "isbn": "9798146679730",
                "url": "https://www.amazon.com/dp/B0HTCFHF41",
                "publisher": {"@type": "Organization", "name": "Amazon Kindle Direct Publishing"},
            },
        ],
    }
    book2 = {
        "@type": "Book",
        "@id": site + "#first-steps",
        "name": "Molecules, Data and Python: Your First Steps in Chemistry Coding",
        "author": author_ref,
        "bookFormat": "https://schema.org/Paperback",
        "isbn": "9798909113266",
        "inLanguage": "en",
        "publisher": {"@type": "Organization", "name": "Notion Press"},
        "url": "https://notionpress.com/in/read/molecules-data-and-python-your-first-steps-in-chemistry-coding",
        "description": "A gentle first book on coding for chemistry students: "
                       "Python basics through chemical examples.",
        "sameAs": [
            "https://www.amazon.in/dp/B0HS8R4JBP",
            "https://www.amazon.com/dp/B0HS8R4JBP",
            "https://www.flipkart.com/molecules-data-python/p/itme3f54b5a19e37?pid=9798909113266",
        ],
    }
    website = {
        "@type": "WebSite",
        "@id": site + "#website",
        "url": site,
        "name": SITE_NAME,
        "alternateName": ["Molecules, Data and Python", "Coding Molecules book"],
        "author": author_ref,
        "about": {"@id": site + "#book"},
    }
    return {"@context": "https://schema.org", "@graph": [website, book1, book2, AUTHOR]}


def _scholar_tags() -> list[tuple[str, str]]:
    return [
        ("citation_title", "Coding Molecules: Python, Data Science and AI for Chemistry and Materials Science"),
        ("citation_author", "Sk, Bahadur"),
        ("citation_author_institution", "Koneru Lakshmaiah Education Foundation (Deemed to be University)"),
        ("citation_author_orcid", "0000-0002-7098-5429"),
        ("citation_publication_date", "2026"),
        ("citation_publisher", "Zenodo"),
        ("citation_doi", "10.5281/zenodo.24583665"),
        ("citation_isbn", "9798146679730"),
        ("citation_language", "en"),
        ("citation_keywords", "; ".join(KEYWORDS)),
    ]


def _description(doctree: nodes.document, limit: int = 158) -> str:
    """First real paragraph of the page, skipping admonitions and tables."""
    skip = (nodes.Admonition, nodes.table, nodes.raw, nodes.literal_block,
            nodes.figure, nodes.field_list, nodes.topic, nodes.sidebar)

    def hidden(node) -> bool:
        while node is not None:
            if isinstance(node, skip):
                return True
            if isinstance(node, nodes.container) and "cell_output" in node.get("classes", []):
                return True
            node = node.parent
        return False

    for para in doctree.findall(nodes.paragraph):
        if hidden(para.parent):
            continue
        text = re.sub(r"\s+", " ", para.astext()).strip()
        if len(text) < 60:
            continue
        if len(text) > limit:
            text = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
        return text
    return HOME_DESCRIPTION


def _meta(attr: str, key: str, value: str) -> str:
    return f'<meta {attr}="{html.escape(key)}" content="{html.escape(value)}" />\n'


def on_page_context(app, pagename, templatename, context, doctree):
    if doctree is None or app.builder.name not in ("html", "dirhtml"):
        return
    cfg = app.config
    site = cfg.html_baseurl.rstrip("/") + "/"
    url = site + app.builder.get_target_uri(pagename)
    is_home = pagename == app.config.root_doc

    raw_title = re.sub(r"<[^>]+>", "", context.get("title") or "")
    if is_home:
        page_title = HOME_TITLE
        context["seo_title"] = HOME_TITLE
        desc = HOME_DESCRIPTION
    else:
        page_title = re.sub(r"^Chapter\s+\d+:\s*", "", raw_title)
        context["seo_title"] = page_title + TITLE_SUFFIX
        desc = _description(doctree)

    image = site + "_static/social_card.png"
    tags = [_meta("name", "description", desc)]
    tags += [
        _meta("property", "og:type", "website" if is_home else "article"),
        _meta("property", "og:site_name", SITE_NAME),
        _meta("property", "og:title", page_title),
        _meta("property", "og:description", desc),
        _meta("property", "og:url", url),
        _meta("property", "og:image", image),
        _meta("property", "og:image:width", "1200"),
        _meta("property", "og:image:height", "630"),
        _meta("property", "og:image:alt", "Coding Molecules: Python, Data Science and AI for Chemistry and Materials Science, by Dr. Bahadur Sk"),
        _meta("property", "og:locale", "en_US"),
        _meta("name", "twitter:card", "summary_large_image"),
        _meta("name", "twitter:title", page_title),
        _meta("name", "twitter:description", desc),
        _meta("name", "twitter:image", image),
        _meta("name", "author", "Dr. Bahadur Sk"),
    ]
    if is_home:
        if cfg.seo_google_site_verification:
            tags.append(_meta("name", "google-site-verification", cfg.seo_google_site_verification))
        if cfg.seo_bing_site_verification:
            tags.append(_meta("name", "msvalidate.01", cfg.seo_bing_site_verification))
        tags += [_meta("name", k, v) for k, v in _scholar_tags()]
        ld = json.dumps(_json_ld(site), ensure_ascii=False, indent=1).replace("</", "<\\/")
        tags.append(f'<script type="application/ld+json">\n{ld}\n</script>\n')
    context["metatags"] = context.get("metatags", "") + "".join(tags)


def on_build_finished(app, exception):
    if exception or app.builder.name not in ("html", "dirhtml"):
        return
    site = app.config.html_baseurl.rstrip("/") + "/"
    root = app.config.root_doc
    docs = [root] + sorted(d for d in app.env.found_docs if d != root)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for doc in docs:
        loc = site + app.builder.get_target_uri(doc)
        lines.append(f"  <url><loc>{escape(loc)}</loc></url>")
    lines.append("</urlset>")
    Path(app.outdir, "sitemap.xml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup(app):
    app.add_config_value("seo_google_site_verification", "", "html")
    app.add_config_value("seo_bing_site_verification", "", "html")
    app.connect("html-page-context", on_page_context, priority=400)
    app.connect("build-finished", on_build_finished)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
