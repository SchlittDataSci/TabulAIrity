"""Google Alerts feeds and Google Sheets input/output for TabulAIrity."""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context

import feedparser
import gspread
import pandas as pd

from . import core as tb


#########################################
#                                       #
#     GALERTS RSS FEED UTILS            #
#                                       #
#########################################


_ALERT_REDIRECT_PREFIX = 'https://www.google.com/url?rct=j&sa=t&url='
_FEED_FIELDS = ('title', 'published', 'updated', 'summary')
_MARKUP = re.compile(r'<.*?>')
_UNUSABLE_PAGE_MARKERS = ('Error:', ' 404 ', ' 429 ', 'Javascript must be')
_MIN_USABLE_PAGE_CHARS = 200


def getGALink(x):
    """Return the publisher URL wrapped inside a Google Alerts redirect link ``x``."""
    target = x.replace(_ALERT_REDIRECT_PREFIX, '')
    target, _, _ = target.partition('&ct=ga')
    target, _, _ = target.partition('%')
    return target


def stripHTML(x):
    """Remove markup tags from the feed field ``x``."""
    return _MARKUP.sub('', x)


def feedToDf(feedURL):
    """Read one Google Alerts RSS feed into a DataFrame, one row per entry.

    Columns: title, published, updated, summary and url, with markup removed
    from title and summary. A feed with no entries gives an empty frame with
    the same columns.
    """
    records = []
    for entry in feedparser.parse(feedURL).get('entries', []):
        record = {field: entry.get(field) for field in _FEED_FIELDS}
        record['title'] = stripHTML(record['title'])
        record['summary'] = stripHTML(record['summary'])
        record['url'] = getGALink(entry.get('link'))
        records.append(record)
    return pd.DataFrame(records, columns=[*_FEED_FIELDS, 'url'])


def checkViability(pageText):
    """True when scraped page text is long enough and shows no error markers."""
    return (len(pageText) >= _MIN_USABLE_PAGE_CHARS
            and not any(marker in pageText for marker in _UNUSABLE_PAGE_MARKERS))


def _translateAlertColumns(df, columns=('title', 'summary'), workers=8):
    """Translate alert fields concurrently using TabulAIrity's configured translator.

    Preserve autoTranslate's output columns, row order, and failure behavior.
    Shared texts are translated once, avoiding duplicate concurrent cache misses.
    """
    df = df.copy(deep=True)
    pending = {}
    for column in columns:
        language_col = f'{column}_language'
        translated_col = f'{column}_translated'
        df[language_col] = df[column].apply(tb.getLanguage)
        df[translated_col] = df[column]
        for text in df.loc[df[language_col] != tb.targetLanguage, column]:
            pending.setdefault(text, None)

    print(f"[GAlerts] Translation model={tb.translationModel}, "
          f"workers={workers}, unique texts={len(pending)}, "
          f"reasoning={tb.translationExtraParams}")
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(copy_context().run, tb.translateOne, text): text for text in pending}
            for future in as_completed(futures):
                pending[futures[future]] = future.result()  # propagate inference failures

        for column in columns:
            mask = df[f'{column}_language'] != tb.targetLanguage
            df.loc[mask, f'{column}_translated'] = df.loc[mask, column].map(pending)
    return df


def _firstPerKey(df, keys):
    """Collapse rows sharing ``keys``, keeping the first non-null value per column."""
    return df.groupby(keys).first().reset_index()


@tb._cacheControlled
def getGAlerts(alertsDf, *, respect_robots_txt=True, useCache=None, writeCache=None):
    """Collect every feed listed in ``alertsDf['rss feed']`` into one article table.

    Articles are de-duplicated by URL, their titles and summaries translated,
    each page scraped and checked for viability, and repeated headlines from
    the same domain collapsed.
    """
    tb.st.validateRobotsOption(respect_robots_txt)
    feeds = [feedToDf(url).assign(**{'rss feed': url}) for url in alertsDf['rss feed']]
    articles = _firstPerKey(pd.concat(feeds), 'url')
    articles = _translateAlertColumns(articles, workers=8).merge(alertsDf)

    def scrape(url):
        return tb.cachePage(url, respect_robots_txt=respect_robots_txt)

    articles['scraped_text'] = articles['url'].map(scrape)
    articles['viable_page'] = articles['scraped_text'].map(checkViability)
    articles['domain'] = articles['url'].str.split('/', n=3).str.get(2)
    articles = _firstPerKey(articles, ['title', 'domain'])
    return _firstPerKey(articles, 'url')


#########################################
#                                       #
#     GOOGLE SHEETS                     #
#                                       #
#########################################


def _openSpreadsheet(spreadsheetName, config):
    """Authorise with the configured service account and open a spreadsheet by name."""
    client = gspread.service_account(filename=config['g_service_json_path'])
    return client.open(spreadsheetName)


def gSheetToDf(spreadsheetName: str, worksheetName: str, config: dict) -> pd.DataFrame:
    """Read one worksheet of a Google Sheet into a DataFrame.

    The first row supplies the column names. Any failure (missing sheet or
    tab, authentication, network) is reported and an empty DataFrame returned.
    """
    where = f"'{spreadsheetName}' / '{worksheetName}'"
    try:
        records = _openSpreadsheet(spreadsheetName, config).worksheet(worksheetName).get_all_records()
    except gspread.exceptions.SpreadsheetNotFound:
        print(f"[Sheets] Cannot read {where}: spreadsheet not found or not shared "
              f"with the service account.")
    except gspread.exceptions.WorksheetNotFound:
        print(f"[Sheets] Cannot read {where}: no tab with that name.")
    except Exception as exc:
        print(f"[Sheets] Cannot read {where}: {type(exc).__name__}: {exc}")
    else:
        print(f"[Sheets] Read {len(records)} rows from {where}.")
        return pd.DataFrame(records)
    return pd.DataFrame()


def _sheetValues(df):
    """Header row plus data rows, with missing values written as empty cells."""
    body = df.astype(object).where(df.notna(), '')
    return [list(map(str, df.columns))] + body.values.tolist()


def dfToGSheet(df: pd.DataFrame, spreadsheetName: str, worksheetName: str, config: dict):
    """Replace the contents of one worksheet with ``df``, creating the tab if needed.

    Failures are reported rather than raised.
    """
    where = f"'{spreadsheetName}' / '{worksheetName}'"
    values = _sheetValues(df)
    try:
        spreadsheet = _openSpreadsheet(spreadsheetName, config)
        try:
            worksheet = spreadsheet.worksheet(worksheetName)
            worksheet.clear()
        except gspread.exceptions.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(title=worksheetName,
                                                  rows=max(len(values), 1000),
                                                  cols=max(len(df.columns), 50))
        worksheet.update(range_name='A1', values=values)
    except Exception as exc:
        print(f"[Sheets] Cannot write {where}: {type(exc).__name__}: {exc}")
    else:
        print(f"[Sheets] Wrote {len(df)} rows to {where}.")
