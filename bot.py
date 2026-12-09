import json
import os
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from google import genai
import requests

SOURCES = [
    {"name": "TV21", "url": "https://mk.tv21.tv/najnovi-vesti/", "lang": "Macedonian"},
    {"name": "Telegrafi MK", "url": "https://telegrafi.com/mk/", "lang": "Albanian"},
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

POSTED_FILE = "posted.json"
FB_PAGE_ID = os.environ["FB_PAGE_ID"]
FB_PAGE_TOKEN = os.environ["FB_PAGE_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

ai_client = genai.Client(api_key=GEMINI_API_KEY)


def load_posted() -> set[str]:
    if not os.path.exists(POSTED_FILE):
        return set()
    with open(POSTED_FILE, "r", encoding="utf-8") as f:
        return set(json.load(f))


def save_posted(posted_urls: set[str]) -> None:
    # Keep the most recent 200 URLs so the file stays small
    recent = list(posted_urls)[-200:]
    with open(POSTED_FILE, "w", encoding="utf-8") as f:
        json.dump(recent, f, indent=2, ensure_ascii=False)


def find_latest_article_url(listing_url: str, domain: str) -> str | None:
    resp = requests.get(listing_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Look for article links on the listing page; adjust selector if site markup changes
    for a in soup.select("article a[href], h2 a[href], h3 a[href]"):
        href = a.get("href", "").strip()
        full_url = urljoin(listing_url, href)
        if domain in full_url and full_url.rstrip("/") != listing_url.rstrip("/"):
            # Skip category/tag/pagination URLs when possible
            if not re.search(r"/(category|tag|page|author)/", full_url):
                return full_url
    return None


def scrape_article(article_url: str) -> dict | None:
    resp = requests.get(article_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    og_title = soup.find("meta", property="og:title")
    h1 = soup.find("h1")
    title = (
        (og_title["content"].strip() if og_title and og_title.get("content") else None)
        or (h1.get_text(strip=True) if h1 else None)
    )

    og_image = soup.find("meta", property="og:image")
    thumbnail_url = og_image["content"].strip() if og_image and og_image.get("content") else None

    if not title or not thumbnail_url:
        return None

    return {
        "title": title,
        "thumbnail_url": thumbnail_url,
        "url": article_url,
    }


def generate_fb_caption(title: str, source_name: str, lang: str, article_url: str) -> str:
    prompt = (
        f"Rewrite this news headline into a crisp, neutral 2-sentence Facebook post in {lang}. "
        f"Avoid clickbait and keep facts accurate.\n\n"
        f"Headline: {title}"
    )
    response = ai_client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )
    body = (response.text or title).strip()
    return f"{body}\n\nSource: {source_name}\n{article_url}"


def post_photo_to_facebook(image_url: str, caption: str) -> None:
    # Download the thumbnail and upload bytes directly so Facebook doesn't block hotlinks
    img_resp = requests.get(image_url, headers=HEADERS, timeout=15)
    img_resp.raise_for_status()

    endpoint = f"https://graph.facebook.com/v21.0/{FB_PAGE_ID}/photos"
    payload = {
        "caption": caption,
        "published": "true",
        "access_token": FB_PAGE_TOKEN,
    }
    files = {
        "source": ("thumbnail.jpg", img_resp.content, "image/jpeg"),
    }
    fb_resp = requests.post(endpoint, data=payload, files=files, timeout=20)
    fb_resp.raise_for_status()


def main() -> None:
    posted = load_posted()
    updated = False

    for src in SOURCES:
        domain = src["url"].split("/")[2]
        latest_url = find_latest_article_url(src["url"], domain)
        if not latest_url or latest_url in posted:
            continue

        article = scrape_article(latest_url)
        if not article:
            continue

        caption = generate_fb_caption(
            title=article["title"],
            source_name=src["name"],
            lang=src["lang"],
            article_url=article["url"],
        )
        post_photo_to_facebook(article["thumbnail_url"], caption)
        posted.add(latest_url)
        updated = True
        print(f"Posted [{src['name']}]: {article['title']}")

    if updated:
        save_posted(posted)


if __name__ == "__main__":
    main()