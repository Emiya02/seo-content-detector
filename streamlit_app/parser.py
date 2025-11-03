"""HTML parsing utilities for the Streamlit app.

Provides functions to fetch a URL and extract title/body text safely.
"""
from typing import Optional
import requests
from requests.exceptions import RequestException
from bs4 import BeautifulSoup
import re


def scrape_url(url: str, timeout: int = 10) -> Optional[str]:
    """Fetch URL HTML content using requests with a browser-like User-Agent.

    Returns HTML string on success or None on failure.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
                      ' AppleWebKit/537.36 (KHTML, like Gecko)'
                      ' Chrome/117.0.0.0 Safari/537.36'
    }
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    except RequestException:
        return None


def clean_html_to_text(html: str) -> str:
    """Strip scripts/styles and tags and normalize whitespace. Returns plain text."""
    if not isinstance(html, str):
        return ""
    try:
        soup = BeautifulSoup(html, 'html.parser')
        for tag in soup(['script', 'style', 'noscript']):
            tag.decompose()
        text = soup.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    except Exception:
        return ""


def extract_title(html_or_soup) -> str:
    """Extract a page title from HTML text or a BeautifulSoup object."""
    try:
        soup = html_or_soup if isinstance(html_or_soup, BeautifulSoup) else BeautifulSoup(html_or_soup or '', 'html.parser')
        if soup.title and soup.title.string:
            return soup.title.string.strip()
        og = soup.find('meta', property='og:title')
        if og and og.get('content'):
            return og.get('content').strip()
        h1 = soup.find('h1')
        if h1 and h1.get_text():
            return h1.get_text().strip()
    except Exception:
        pass
    return ""


def extract_body_text(html_or_soup) -> str:
    """Extract likely article/main body text, falling back to paragraph text."""
    try:
        soup = html_or_soup if isinstance(html_or_soup, BeautifulSoup) else BeautifulSoup(html_or_soup or '', 'html.parser')
        pieces = []
        for selector in ['article', 'main']:
            for node in soup.find_all(selector):
                text = node.get_text(separator=' ', strip=True)
                if text:
                    pieces.append(text)
        if not pieces:
            for p in soup.find_all('p'):
                text = p.get_text(separator=' ', strip=True)
                if text:
                    pieces.append(text)
        combined = ' '.join(pieces)
        combined = re.sub(r'\s+', ' ', combined).strip()
        return combined
    except Exception:
        return ""
