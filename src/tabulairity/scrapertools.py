import os
import re
from contextlib import contextmanager, suppress
from random import uniform
from time import sleep, monotonic, time
from threading import RLock
from urllib.parse import urlsplit, urljoin, quote
from urllib.robotparser import RobotFileParser
from email.utils import parsedate_to_datetime
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup


# ---------------------------------------------------------------------------
# Soft-error detection
# ---------------------------------------------------------------------------

# Phrases that appear near the top of error/gate pages rather than articles.
# Checked case-insensitively against the first 1500 chars of extracted text.
_SOFT_ERROR_PHRASES = [
    # Bot / JS gates
    "enable javascript",
    "javascript is required",
    "please enable javascript",
    "just a moment",
    "checking your browser",
    "are you human",
    "verify you are human",
    "ddos protection",
    "cloudflare",
    "ray id",
    # Access / auth
    "access denied",
    "403 forbidden",
    "404 not found",
    "page not found",
    "this page does not exist",
    "no longer available",
    "content has been removed",
    # Paywall / subscription
    "subscribe to read",
    "subscription required",
    "subscribers only",
    "sign in to read",
    "register to continue",
    "create a free account",
    "already a subscriber",
    # Rate limiting
    "too many requests",
    "rate limit",
    "slow down",
    # Generic CMS / redirect noise
    "this site uses cookies",
    "we use cookies",
]

# Minimum word count for a page to be considered real article content.
_MIN_WORD_COUNT = 80


def _is_soft_error(text: str) -> tuple[bool, str]:
    """Return (True, reason) if the scraped text looks like an error/gate page."""
    if not text:
        return True, "empty"

    word_count = len(text.split())
    if word_count < _MIN_WORD_COUNT:
        return True, f"too short ({word_count} words)"

    probe = text[:1500].lower()
    for phrase in _SOFT_ERROR_PHRASES:
        if phrase in probe:
            return True, f"soft-error phrase: '{phrase}'"

    return False, ""


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

# Only robots rules and host scheduling state are retained here, never article bodies.
USER_AGENT = (os.environ.get("TABULAIRITY_USER_AGENT", "").strip()
              or "TabulAIrity/1.4 (+https://github.com/SchlittDataSci/TabulAIrity; text extraction)")
# "all": follow robots rules for this crawler's name and for "*" (default).
# "named": follow only rules that name this crawler; generic "*" rules are not applied
#          (crawl delays are still honoured). For current-events news reporting.
ROBOTS_SCOPE = os.environ.get("TABULAIRITY_ROBOTS_SCOPE", "all").strip().lower() or "all"
_robots_cache = {}
_host_locks = {}
_not_before = {}
_policy_delays = {}
_policy_lock = RLock()
_robots_lock = RLock()
_ROBOTS_TTL = 3600
_ROBOTS_FAILURE_TTL = 60


class RobotsDenied(PermissionError):
    """The publisher's robots policy refuses this request (not an HTTP error)."""


class RobotsUnavailable(RobotsDenied):
    """Robots could not be reached; conservatively deny publisher access."""


@dataclass(frozen=True)
class FetchPolicy:
    respect_robots_txt: bool
    # True when a generic "*" robots rule would have refused this fetch and the
    # "named" scope allowed it (so callers can count such fetches).
    generic_robots_override: bool = False


def robotsToken():
    """The crawler's product name, as publishers would name it in robots.txt."""
    return USER_AGENT.split("/", 1)[0].split()[0]


def setCrawlerIdentity(user_agent=None, robots_scope=None):
    """Set the User-Agent sent to publishers and which robots rules apply ("all" or "named")."""
    global USER_AGENT, ROBOTS_SCOPE
    if user_agent is not None:
        user_agent = " ".join(str(user_agent).split())
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*(?:/[^\s]+)?(?: .*)?", user_agent):
            raise ValueError("user_agent must start with a product name, e.g. 'MyCrawler/1.0 (+https://site)'")
        USER_AGENT = user_agent
    if robots_scope is not None:
        if robots_scope not in {"all", "named"}:
            raise ValueError('robots_scope must be "all" or "named"')
        ROBOTS_SCOPE = robots_scope
    return USER_AGENT, ROBOTS_SCOPE


class ArticleText(str):
    """String-compatible article text carrying the crawler policy and page metadata.

    ``published_at`` (ISO 8601 date or date-time) and ``author`` come from the
    page's own metadata (JSON-LD, meta tags, <time>, byline elements) and are
    None when the page does not state them."""
    def __new__(cls, text, *, respect_robots_txt=True, published_at=None, author=None,
                page_type=None, section=None, content_source=None):
        result = super().__new__(cls, text)
        result.fetch_policy = FetchPolicy(respect_robots_txt)
        result.published_at = published_at
        result.author = author
        result.page_type = page_type            # "article", "listing", "profile" or None (page metadata)
        result.section = section                # the page's own section label, e.g. "Health"
        result.content_source = content_source  # "json_ld", "container" or "page" (see pageContent)
        return result


# ---------------------------------------------------------------------------
# Page metadata: publication date and author
# ---------------------------------------------------------------------------
_ARTICLE_TYPES = {"newsarticle", "article", "reportagenewsarticle", "analysisnewsarticle", "blogposting",
                  "opinionnewsarticle", "backgroundnewsarticle", "liveblogposting", "medicalscholarlyarticle",
                  "scholarlyarticle", "report", "webpage"}
_DATE_META = ("article:published_time", "og:article:published_time", "og:published_time", "datepublished",
              "article.published", "publishdate", "publish-date", "publish_date", "pubdate", "date",
              "dc.date", "dc.date.issued", "dcterms.created", "dcterms.issued", "sailthru.date",
              "parsely-pub-date", "cxenseparse:recs:publishtime", "article_date_original", "original-publish-date")
_AUTHOR_META = ("author", "article:author", "og:article:author", "parsely-author", "sailthru.author", "byl",
                "dc.creator", "dcterms.creator", "cxenseparse:author")
_BYLINE_PREFIX = re.compile(r"^\s*(?:by|por|par|von|di|door|de|af|av|przez|tác giả)\s*[:\-]?\s+", re.I)


def _clean_author(value):
    if isinstance(value, dict):
        value = value.get("name") or value.get("alternateName")
    if isinstance(value, list):
        names = [n for n in (_clean_author(v) for v in value) if n]
        return ", ".join(dict.fromkeys(names[:3])) or None
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    value = _BYLINE_PREFIX.sub("", value)
    value = re.split(r"\s+[|•·]\s+|\s{2,}", value)[0].strip(" ,;|-")
    if (not value or len(value) > 120 or "://" in value or "@" in value or value.lower().startswith("www.")
            or not re.search(r"[^\W\d_]", value)):
        return None
    return value


def _parse_date(value):
    """A datetime read as ISO 8601, else by dateutil when it is installed, else None."""
    from datetime import datetime
    with suppress(ValueError):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    with suppress(ValueError, OverflowError, ImportError, TypeError):
        from dateutil import parser as dateparser
        return dateparser.parse(value, fuzzy=False)
    return None


def _clean_date(value):
    """ISO 8601 date or date-time, or None for anything implausible."""
    from datetime import datetime, timezone
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    parsed = _parse_date(value)
    if parsed is None or not 1990 <= parsed.year <= datetime.now(timezone.utc).year + 1:
        return None
    has_time = bool(re.search(r"\d{1,2}:\d{2}", value))
    return parsed.isoformat() if has_time else parsed.date().isoformat()


def _json_ld_objects(soup):
    import json
    for tag in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        try:
            data = json.loads(tag.string or tag.get_text() or "")
        except (ValueError, TypeError):
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                if isinstance(item.get("@graph"), list):
                    stack.extend(item["@graph"])
                yield item


def _page_metadata(soup):
    """(published_at, author) from the page's own metadata; each None when absent."""
    published = author = None
    ranked = []
    for item in _json_ld_objects(soup):
        types = item.get("@type")
        types = {t.lower() for t in (types if isinstance(types, list) else [types]) if isinstance(t, str)}
        if types & _ARTICLE_TYPES:
            ranked.append((0 if types - {"webpage"} else 1, item))
    for _, item in sorted(ranked, key=lambda pair: pair[0]):
        published = published or _clean_date(item.get("datePublished") or item.get("dateCreated"))
        author = author or _clean_author(item.get("author") or item.get("creator"))
    metas = {}
    for tag in soup.find_all("meta"):
        key = (tag.get("property") or tag.get("name") or tag.get("itemprop") or "").strip().lower()
        if key and tag.get("content") and key not in metas:
            metas[key] = tag["content"]
    for key in _DATE_META:
        if published:
            break
        published = _clean_date(metas.get(key))
    for key in _AUTHOR_META:
        if author:
            break
        author = _clean_author(metas.get(key))
    if not published:
        for tag in soup.find_all(attrs={"itemprop": "datePublished"}):
            published = _clean_date(tag.get("datetime") or tag.get("content") or tag.get_text())
            if published:
                break
    if not published:
        times = soup.find_all("time", attrs={"datetime": True})
        preferred = [t for t in times if re.search(r"publish|posted|date", " ".join(t.get("class") or []) +
                                                   " " + (t.parent.get("class") and " ".join(t.parent.get("class")) or ""), re.I)]
        for tag in preferred + times:
            published = _clean_date(tag["datetime"])
            if published:
                break
    if not author:
        candidates = soup.find_all(attrs={"itemprop": "author"}) + soup.find_all("a", rel="author") + \
            soup.find_all(attrs={"class": re.compile(r"(^|[-_ ])(byline|author)([-_ ]|name|$)", re.I)})
        for tag in candidates:
            name = tag.find(attrs={"itemprop": "name"}) if hasattr(tag, "find") else None
            author = _clean_author((name or tag).get_text(" "))
            if author:
                break
    return published, author


# Scripts written without spaces between words: a line counts as prose by its
# characters there, not by its word count.
_NO_SPACE_SCRIPT = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f"
                              "\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f\u0f00-\u0fff]")
_BLOCK_TAGS = ("p", "div", "li", "ul", "ol", "dd", "dt", "tr", "table", "section", "article", "blockquote",
               "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "address", "main")


def _is_prose_line(line):
    """Keep lines of at least four words, or a dozen characters in a no-space script."""
    return len(line.split()) >= 4 or len(_NO_SPACE_SCRIPT.findall(line)) >= 12


def _prose_text(element):
    """Prose lines of an element, blocks and table cells kept apart (mutates the element)."""
    for tag in element.find_all(["td", "th"]):
        tag.insert_after(" | ")
    for tag in element.find_all(_BLOCK_TAGS):
        tag.insert_after("\n")
    for tag in element.find_all("br"):
        tag.replace_with("\n")
    raw_lines = (line.strip().strip("| ").strip() for line in element.get_text().splitlines())
    joined = []
    for line in (line for line in raw_lines if line and _is_prose_line(line)):
        joined.append(" " + line if joined and joined[-1][-1] in ".!?:。！？" else line)
    text = re.sub(r"\n\s*\n", "\n\n", "\n".join(joined)).strip()
    return re.sub(r"([.!?])([A-Z])", r"\1 \2", text)


# ---------------------------------------------------------------------------
# Main content: the article itself, not the page around it
# ---------------------------------------------------------------------------
# Only the page's own type counts: ItemList (related-story carousels) and Person (authors) appear on articles too,
# and an article page without an Article type (a column marked only WebPage) must not be taken for a listing or profile.
_LISTING_TYPES = {"collectionpage", "searchresultspage"}
_PROFILE_TYPES = {"profilepage"}
_MIN_BODY_WORDS = 60     # a bare <article>/<main>, or JSON-LD articleBody
_MIN_MARKED_WORDS = 25   # itemprop=articleBody or an article-body class: the page's own marker
_BODY_CLASS = re.compile(r"(?:article|story|entry|post|news|detail)[-_]{0,2}(?:body|content|text)|^content[-_]?body$", re.I)
_CLUTTER = re.compile(r"(?:^|[-_\s])(?:related|recommend\w*|more-from|trending|popular|most-read|newsletter|"
                      r"subscribe|share|sharing|social|comments?|breadcrumbs?|sidebar|promo\w*|advert\w*|ads?|"
                      r"sponsor\w*|cookie\w*|outbrain|taboola|tags?|read-more|also-read|further-reading|menu|"
                      r"author\w*box|author-?bio|about-?(?:the-?)?author|prev\w*next\w*|post-?nav\w*|pagination)"
                      r"(?:[-_\s]|$)", re.I)


def _attr_text(tag):
    return " ".join(tag.get("class") or []) + " " + str(tag.get("id") or "")


def _words(element):
    return len(element.get_text(" ").split())


def _ld_article_info(soup):
    """(page_type, section, articleBody) from the page's JSON-LD."""
    articles, types = [], set()
    for item in _json_ld_objects(soup):
        kinds = item.get("@type")
        kinds = {t.lower() for t in (kinds if isinstance(kinds, list) else [kinds]) if isinstance(t, str)}
        types |= kinds
        if kinds & (_ARTICLE_TYPES - {"webpage"}):
            articles.append(item)
    page_type = ("article" if articles else "listing" if types & _LISTING_TYPES
                 else "profile" if types & _PROFILE_TYPES else None)
    section = body = None
    for item in articles:
        value = item.get("articleSection")
        value = next((v for v in value if isinstance(v, str)), None) if isinstance(value, list) else value
        section = section or (value.strip() if isinstance(value, str) and value.strip() else None)
        text = item.get("articleBody")
        if isinstance(text, str) and len(text.split()) > len((body or "").split()):
            body = text
    return page_type, section, body


_HEADLINE_STOP = frozenset("the and for with from that this into over after amid says said are was were has have its "
                           "how why what who".split())


def _headline_words(text):
    return {w for w in re.findall(r"[^\W\d_]{3,}", str(text or "").lower()) if w not in _HEADLINE_STOP}


def _page_headline(soup):
    """The page's own headline: JSON-LD headline, og:title, <title> without the site name, or <h1>."""
    for item in _json_ld_objects(soup):
        if isinstance(item.get("headline"), str) and item["headline"].strip():
            return item["headline"]
    meta = soup.find("meta", attrs={"property": "og:title"}) or soup.find("meta", attrs={"name": "twitter:title"})
    if meta and (meta.get("content") or "").strip():
        return meta["content"]
    if soup.title and soup.title.get_text(strip=True):
        parts = re.split(r"\s+[|–—-]\s+", soup.title.get_text(" ", strip=True))
        return max(parts, key=len)
    h1 = soup.find("h1")
    return h1.get_text(" ", strip=True) if h1 else None


def _matches_headline(candidate, wanted):
    """At least 60% of the headline's words in the candidate's headings or its opening text."""
    if not wanted:
        return False
    heads = " ".join(h.get_text(" ") for h in candidate.find_all(["h1", "h2"])[:3])
    found = _headline_words(heads + " " + candidate.get_text(" ")[:600])
    return len(wanted & found) >= 0.6 * len(wanted)


def _page_description(soup):
    """The page's standfirst as its metadata gives it: JSON-LD description, og:description or meta description."""
    for item in _json_ld_objects(soup):
        kinds = item.get("@type")
        kinds = {t.lower() for t in (kinds if isinstance(kinds, list) else [kinds]) if isinstance(t, str)}
        if kinds & (_ARTICLE_TYPES - {"webpage"}) and isinstance(item.get("description"), str):
            return item["description"]
    for attrs in ({"property": "og:description"}, {"name": "description"}, {"name": "twitter:description"}):
        meta = soup.find("meta", attrs=attrs)
        if meta and (meta.get("content") or "").strip():
            return meta["content"]
    return None


def _with_standfirst(text, standfirst):
    """Put the standfirst first when the article text lacks it and it is about the same thing
    (at least three, and a quarter, of its words of four or more letters appear in the text). It
    often carries key figures the body does not repeat; a generic site blurb shares no words."""
    import html as _html
    dek = str(standfirst or "")
    for _ in range(3):                         # some pages encode entities twice ("&amp;#7889;")
        unescaped = _html.unescape(dek)
        if unescaped == dek:
            break
        dek = unescaped
    dek = " ".join(dek.split())
    if len(dek.split()) < 8:
        return text
    flat = " ".join(text.split())
    middle = dek[len(dek) // 2 - 20: len(dek) // 2 + 20]
    if middle and middle in flat:
        return text
    words = {w for w in re.findall(r"[^\W\d_]{4,}", dek.lower())}
    shared = len(words & set(re.findall(r"[^\W\d_]{4,}", flat.lower())))
    if shared < 3 or shared < 0.25 * len(words):
        return text
    return dek + "\n\n" + text


def _paragraphs_as_one(candidates):
    """Sites that mark every paragraph (<p class="article__body">) give many one-paragraph
    candidates: siblings like that are read as their shared parent. Candidates holding their
    own paragraphs (a whole article) are never merged. Page order is kept."""
    single = lambda t: t.name == "p" or not t.find("p")
    groups, order = {}, []
    for candidate in candidates:
        parent = candidate.parent
        key = id(parent) if parent is not None and single(candidate) else id(candidate)
        if key not in groups:
            groups[key] = [parent if key == id(parent) else candidate, []]
            order.append(key)
        groups[key][1].append(candidate)
    merged = [groups[k][0] if len(groups[k][1]) >= 2 else groups[k][1][0] for k in order]
    return [c for c in merged if not any(a in merged for a in c.parents)]


def pageContent(soup):
    """The article's own text and what the page says it is. Does not modify ``soup``.

    Returns {"text", "source", "page_type", "section"}. ``source`` is "json_ld" when the
    page's JSON-LD articleBody is substantial, "container" when the page marks up the
    article (itemprop=articleBody, an article-body class, <article>, <main>), with related
    stories, share bars, newsletters and the like removed, and "page" otherwise: the whole
    page minus header, footer, navigation and asides, as before. ``page_type`` is
    "article", "listing" (tag, search or collection pages), "profile" or None.
    """
    import html as _html
    page_type, section, body = _ld_article_info(soup)
    wanted = _headline_words(_page_headline(soup))
    standfirst = _page_description(soup)
    if section is None:
        meta = soup.find("meta", attrs={"property": "article:section"}) or soup.find("meta", attrs={"name": "article:section"})
        section = (meta.get("content") or "").strip() or None if meta else None
    work = BeautifulSoup(str(soup), "html.parser")
    for tag in work(["script", "style", "header", "footer", "nav", "aside", "template", "noscript", "svg"]):
        tag.decompose()
    # (candidates, minimum words): the page's own article markers are trusted down to a short
    # notice; a bare <article> or <main> must hold a real article to replace the whole page.
    tiers = [(work.find_all(attrs={"itemprop": "articleBody"}), _MIN_MARKED_WORDS),
             ([t for t in work.find_all(True) if _BODY_CLASS.search(_attr_text(t).strip())], _MIN_MARKED_WORDS),
             (work.find_all("article"), _MIN_BODY_WORDS),
             (work.find_all("main") + work.find_all(attrs={"role": "main"}), _MIN_BODY_WORDS)]
    chosen = None
    for tier, minimum in tiers:
        tier = _paragraphs_as_one(tier)
        qualifying = []                       # in page order
        for candidate in tier:
            total = _words(candidate)
            clutter = [d for d in candidate.find_all(True) if _CLUTTER.search(_attr_text(d))
                       and _words(d) < 0.5 * total]
            outer = [d for d in clutter if not any(a in clutter for a in d.parents)]
            words = total - sum(_words(d) for d in outer)
            if words >= minimum:
                qualifying.append((words, candidate, outer))
        if qualifying:
            # Pages that load the next stories below the current one carry several full
            # articles: take the one matching the page's own headline, else the first.
            matched = [q for q in qualifying if _matches_headline(q[1], wanted)]
            words, best, outer = (matched or qualifying)[0]
            for d in outer:
                d.decompose()
            chosen = (words, _prose_text(best))
            break
    body_words = len(body.split()) if body else 0
    # JSON-LD articleBody wins when substantial and not a teaser of a longer visible article.
    if body_words >= _MIN_BODY_WORDS and (chosen is None or body_words >= 0.6 * chosen[0]):
        text = BeautifulSoup(_html.unescape(body), "html.parser").get_text("\n")
        text = "\n".join(" ".join(line.split()) for line in text.splitlines())
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        result = dict(text=_with_standfirst(text, standfirst), source="json_ld", page_type=page_type, section=section)
    elif chosen is not None:
        result = dict(text=_with_standfirst(chosen[1], standfirst), source="container", page_type=page_type,
                      section=section)
    else:
        result = dict(text=_prose_text(work.body or work), source="page", page_type=page_type, section=section)
    return result


def validateRobotsOption(value):
    # Deliberately do not coerce "false", 0, or None into an operator override.
    if type(value) is not bool:
        raise ValueError('respect_robots_txt must be a boolean')
    return value


def _origin(url):
    parts = urlsplit(url)
    if parts.scheme.lower() not in {'http', 'https'} or not parts.netloc:
        raise ValueError('Expected an HTTP(S) URL')
    return parts.scheme.lower() + '://' + parts.netloc.lower()


def _host_lock(origin):
    with _policy_lock:
        return _host_locks.setdefault(origin, RLock())


def _send_request(url, *, publisher, stream_body):
    return requests.get(url, headers={'User-Agent': USER_AGENT},
                        timeout=(5, 10), allow_redirects=False, stream=(not publisher or stream_body))


def _request(url, *, publisher=False, stream_body=False, request_handler=None):
    origin = _origin(url)
    if request_handler is not None:
        return request_handler(
            url, publisher=publisher, crawl_delay=_policy_delays.get(origin, 0),
            send=lambda: _send_request(url, publisher=publisher, stream_body=stream_body),
        )
    with _host_lock(origin):
        wait = max(0, _not_before.get(origin, 0) - monotonic())
        if wait:
            sleep(wait)
        if publisher:
            sleep(uniform(0.5, 1.5))  # Same ordinary throttling for both policies.
        response = _send_request(url, publisher=publisher, stream_body=stream_body)
        _not_before[origin]=monotonic()+_policy_delays.get(origin,0)
        retry = response.headers.get('Retry-After')
        if retry:
            try:
                delay = max(0, int(retry))
            except ValueError:
                try:
                    delay = max(0, parsedate_to_datetime(retry).timestamp() - time())
                except (ValueError, TypeError, OverflowError):
                    delay = 0
            _not_before[origin] = monotonic() + delay
        return response


def _normalise_robots_path(path):
    # Decode only unreserved percent-encoded ASCII; reserved octets stay encoded.
    def octet(match):
        code = int(match[1], 16)
        char = chr(code)
        return char if char.isascii() and (char.isalnum() or char in '-._~') else '%' + match[1].upper()
    return quote(re.sub(r'%([0-9a-fA-F]{2})', octet, path), safe="/%:@!$&'()*+,;=?-._~")


class _RobotsParser(RobotFileParser):
    """Use urllib parsing, with RFC 9309 longest-match/group/wildcard rules.

    Older supported Python robotparser versions use first-match semantics.
    Keep that implementation detail from changing access decisions by runtime.
    """
    def parse(self, lines):
        lines = list(lines)
        super().parse(lines)
        self._groups = []
        agents, rules = [], []
        for line in lines:
            line = line.split('#', 1)[0].strip()
            if ':' not in line:
                continue
            field, value = (part.strip() for part in line.split(':', 1))
            field = field.lower()
            if field == 'user-agent':
                if rules:
                    self._groups.append((agents, rules))
                    agents, rules = [], []
                agents.append(value.lower())
            elif field in {'allow', 'disallow'} and agents and value:
                rules.append((_normalise_robots_path(value), field == 'allow'))
        if agents:
            self._groups.append((agents, rules))

    def can_fetch(self, useragent, url, named_only=False):
        token = useragent.split('/')[0].lower()
        specific = [rules for agents, rules in self._groups if token in agents]
        if named_only and not specific:
            return True
        groups = specific or [rules for agents, rules in self._groups if '*' in agents]
        parts = urlsplit(url)
        target = _normalise_robots_path((parts.path or '/') + ('?' + parts.query if parts.query else ''))
        matches = []
        for rules in groups:
            for path, allowed in rules:
                anchored = path.endswith('$')
                pattern = path[:-1] if anchored else path
                regex = '^' + '.*'.join(re.escape(piece) for piece in pattern.split('*'))
                if re.search(regex + ('$' if anchored else ''), target):
                    matches.append((len(pattern.replace('*', '').encode('utf-8')), allowed))
        # Most specific rule wins; Allow wins a specificity tie.
        return max(matches)[1] if matches else True


def checkRobots(url, *, before_request=None, request_handler=None):
    """Check separately cached rules; never fetch the publisher page here.

    Missing/other 4xx rules allow access, 401/403 deny conservatively, and
    429/5xx/network failures deny temporarily. Follow up to five redirects
    for robots itself, applying the rules to the original authority.
    """
    origin = _origin(url)
    with _robots_lock:
        entry = _robots_cache.get(origin)
        if entry is None or entry[0] <= monotonic():
            parser = _RobotsParser(origin + '/robots.txt')
            rules_url = origin + '/robots.txt'
            unavailable = False
            response = None
            try:
                for hop in range(6):
                    if before_request is not None: before_request(rules_url)
                    response = _request(rules_url, request_handler=request_handler)
                    status = response.status_code
                    if status in {301, 302, 303, 307, 308}:
                        target = response.headers.get('Location')
                        response.close()
                        if not target or hop == 5:
                            unavailable = True
                            break
                        rules_url = urljoin(rules_url, target)
                        continue
                    if status in {401, 403}:
                        parser.parse(['User-agent: *', 'Disallow: /'])
                    elif status == 429 or status >= 500:
                        unavailable = True
                    elif 400 <= status < 500:
                        parser.parse(['User-agent: *', 'Allow: /'])
                    elif 200 <= status < 300:
                        # Bound rules size. Article bodies never enter this store.
                        chunks, size = [], 0
                        for chunk in response.iter_content(chunk_size=8192):
                            chunks.append(chunk[:512_000 - size])
                            size += len(chunk)
                            if size >= 512_000:
                                break
                        parser.parse(b''.join(chunks).decode('utf-8', errors='replace').splitlines())
                    else:
                        unavailable = True
                    response.close()
                    break
            except (requests.exceptions.RequestException, ValueError):
                unavailable = True
            finally:
                if response is not None:
                    response.close()
            entry = (monotonic() + (_ROBOTS_FAILURE_TTL if unavailable else _ROBOTS_TTL),
                     parser, unavailable)
            _robots_cache[origin] = entry
    if entry[2]:
        raise RobotsUnavailable('Robots policy unavailable')
    token = robotsToken()
    named = ROBOTS_SCOPE == "named"
    if not entry[1].can_fetch(token, url, named_only=named):
        raise RobotsDenied('Robots policy denied request')
    override = named and not entry[1].can_fetch(token, url)
    delay=entry[1].crawl_delay(token) or entry[1].crawl_delay('*') or 0
    rate=entry[1].request_rate(token) or entry[1].request_rate('*')
    if rate and rate.requests>0: delay=max(delay,rate.seconds/rate.requests)
    _policy_delays[origin]=float(delay)
    return FetchPolicy(True, override)


@contextmanager
def _closed_on_error(response):
    """Close ``response`` if the block raises, then let the error continue."""
    try:
        yield response
    except BaseException:
        response.close()
        raise


def fetchPage(url, *, respect_robots_txt=True, maxDownloadBytes=None,
              before_request=None, after_response=None, request_handler=None):
    """Fetch HTML, checking each publisher redirect before requesting it.

    An optional request_handler(url, *, publisher, crawl_delay, send) takes
    control of each HTTP attempt, including robots and redirects. Call send()
    for the configured HTTP request and return its response to the caller.
    The handler owns pacing in this mode and can stop the walk with its own
    exception. It must close a response if it raises after calling send().
    """
    validateRobotsOption(respect_robots_txt)
    if maxDownloadBytes is not None and (type(maxDownloadBytes) is not int or maxDownloadBytes<=0):
        raise ValueError('maxDownloadBytes must be a positive integer')
    override = False
    for hop in range(11):
        if before_request is not None:
            before_request(url)
        if respect_robots_txt:
            options = {}
            if before_request is not None:
                options['before_request'] = before_request
            if request_handler is not None:
                options['request_handler'] = request_handler
            policy = checkRobots(url, **options)
            override = override or bool(getattr(policy, 'generic_robots_override', False))
        response = _request(url, publisher=True, stream_body=maxDownloadBytes is not None,
                            request_handler=request_handler)
        if after_response is not None:
            try: after_response(response)
            except BaseException:
                response.close()
                raise
        if response.status_code in {301, 302, 303, 307, 308}:
            target = response.headers.get('Location')
            response.close()
            if not target or hop == 10:
                raise requests.exceptions.TooManyRedirects('Publisher redirect limit')
            url = urljoin(url, target)
            _origin(url)
            continue
        with _closed_on_error(response):
            response.raise_for_status()
        if maxDownloadBytes is not None:
            try:
                response._validated_text=_bounded_page_text(response,maxDownloadBytes)
                if not response._validated_text:
                    raise ArticleDownloadRejected('Article rejected by download guard')
            except BaseException:
                response.close()
                raise
        response.fetch_policy = FetchPolicy(respect_robots_txt, override)
        return response


class ArticleDownloadRejected(ValueError):
    """Fixed diagnostic; never contains rejected source bytes."""


_BOMS = ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16"))


def pageHtml(response):
    """The page decoded by its real character set, never by Requests' ISO-8859-1 guess for
    pages whose header states none: a byte-order mark, else the header's charset, else the
    page's own <meta charset>, else UTF-8 when the bytes are valid UTF-8, else the encoding
    Requests detects from the bytes, else Windows-1252."""
    raw = getattr(response, "content", None)
    if not isinstance(raw, (bytes, bytearray)):
        return getattr(response, "text", "") or ""        # no raw bytes available: as before
    raw = bytes(raw)
    for mark, codec in _BOMS:
        if raw.startswith(mark):
            return raw.decode(codec, errors="replace")
    candidates = []
    stated = re.search(r"charset=[\"']?([\w.:-]+)", response.headers.get("Content-Type", ""), re.I)
    if stated:
        candidates.append(stated.group(1))
    declared = re.search(rb"<meta[^>]+charset=[\"']?([\w.:-]+)", raw[:4096], re.I)
    if declared:
        candidates.append(declared.group(1).decode("ascii", "ignore"))
    try:
        detected = [response.apparent_encoding] if hasattr(response, "apparent_encoding") else []
    except Exception:
        detected = []
    for codec in candidates + ["utf-8"] + [d for d in detected if d] + ["cp1252"]:
        try:
            return raw.decode(codec)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _bounded_page_text(response, max_bytes):
    """Check headers and bounded raw bytes before Requests decodes a page."""
    import logging
    logger = logging.getLogger(__name__)

    def reject(reason):
        logger.warning("Article download rejected: %s", reason)
        return ""

    if not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("maxDownloadBytes must be a positive integer")
    mime = response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
    if (mime in {'application/pdf', 'application/x-pdf', 'application/zip',
                 'application/x-zip-compressed', 'application/gzip', 'application/x-gzip',
                 'application/x-rar-compressed', 'application/x-7z-compressed',
                 'application/postscript', 'application/msword', 'application/vnd.ms-excel',
                 'application/vnd.ms-powerpoint'}
            or mime.startswith(('image/', 'audio/', 'video/', 'font/',
                                'application/vnd.openxmlformats-officedocument.'))):
        return reject('non-text content type: ' + mime)
    try:
        declared = int(response.headers.get('Content-Length', ''))
    except (TypeError, ValueError):
        declared = None
    if declared is not None and declared > max_bytes:
        return reject(f'declared size exceeds {max_bytes} bytes')

    body = bytearray()
    signatures = (b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff', b'GIF87a', b'GIF89a',
                  b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08', b'\x1f\x8b',
                  b'Rar!', b'7z\xbc\xaf\x27\x1c', b'\x7fELF', b'\xd0\xcf\x11\xe0')
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        if len(body) + len(chunk) > max_bytes:
            return reject(f'download exceeds {max_bytes} bytes')
        body.extend(chunk)
        if len(body) - len(chunk) < 1024:
            probe = bytes(body[:1024])
            stripped = probe.lstrip(b' \t\r\n\v\f')
            if stripped.startswith(b'\xef\xbb\xbf'):
                stripped = stripped[3:].lstrip(b' \t\r\n\v\f')
            if stripped.startswith(b'%PDF-'):
                return reject('raw PDF header')
            if probe.startswith(signatures):
                return reject('binary file signature')
            # Preserve UTF-16/32 HTML with a genuine text BOM. Other embedded
            # NUL bytes indicate binary data, matching the cached-text check.
            if b'\x00' in probe and not probe.startswith((b'\xff\xfe', b'\xfe\xff', b'\x00\x00\xfe\xff')):
                return reject('binary NUL bytes')
            if not probe.startswith((b'\xff\xfe', b'\xfe\xff', b'\x00\x00\xfe\xff')):
                controls = sum(c < 32 and c not in (9, 10, 13) for c in probe)
                if controls >= 8 and controls / len(probe) > 0.005:
                    return reject('binary control bytes')
    # Preserve Requests' original charset and apparent-encoding behaviour.
    # iter_content already expands transfer compression; the cap covers those
    # expanded bytes too. No .text access occurs before the checks above.
    response._content = bytes(body)
    response._content_consumed = True
    return pageHtml(response)


def scrapePageText(url: str, maxLen: int = 100_000, *, maxDownloadBytes=None, respect_robots_txt: bool = True) -> str:
    """Return clean article text, with policy refusals raised distinctly.

    Ordinary publisher/network errors and soft-error pages retain the legacy
    empty-string result. Effective robots policy is exposed on fetch_policy.
    """
    validateRobotsOption(respect_robots_txt)
    try:
        response = fetchPage(url, respect_robots_txt=respect_robots_txt, maxDownloadBytes=maxDownloadBytes)
        override = bool(getattr(getattr(response, 'fetch_policy', None), 'generic_robots_override', False))
        try:
            html = response._validated_text if hasattr(response,'_validated_text') else pageHtml(response)
        finally:
            response.close()
    except (requests.exceptions.RequestException, ArticleDownloadRejected):
        return ArticleText('', respect_robots_txt=respect_robots_txt)

    try:
        soup = BeautifulSoup(html, "html.parser")
        published_at, author = _page_metadata(soup)   # read before header/script removal
        content = pageContent(soup)
        text = content["text"]

    except Exception:
        return ArticleText('', respect_robots_txt=respect_robots_txt)

    is_error, _ = _is_soft_error(text)
    if is_error:
        return ArticleText('', respect_robots_txt=respect_robots_txt)

    article = ArticleText(text[:maxLen], respect_robots_txt=respect_robots_txt,
                          published_at=published_at, author=author, page_type=content["page_type"],
                          section=content["section"], content_source=content["source"])
    article.fetch_policy = FetchPolicy(respect_robots_txt, override)
    article.final_url = response.url
    return article


# Public name for callers that parse HTML themselves (e.g. the OSIN collector).
pageMetadata = _page_metadata
