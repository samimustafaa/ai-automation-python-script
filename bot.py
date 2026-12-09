import io
import json
import os
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import errors

# --- Configuration ---
FB_PAGE_ID = os.environ["FB_PAGE_ID"].strip()
FB_PAGE_TOKEN = os.environ["FB_PAGE_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

POSTED_FILE = "posted.json"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
}

# Current Gemini models ordered from fastest/lowest-load to backup
MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
]

ai_client = genai.Client(api_key=GEMINI_API_KEY)


def load_posted() -> set[str]:
    if not os.path.exists(POSTED_FILE):
        return set()
    try:
        with open(POSTED_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    except (json.JSONDecodeError, OSError):
        return set()


def save_posted(posted: set[str]) -> None:
    # Keep the latest 500 URLs so posted.json stays compact
    trimmed = sorted(posted)[-500:]
    with open(POSTED_FILE, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)


def extract_article_details(url: str, source: str) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[{source}] Failed to fetch article {url}: {e}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    og_title = soup.find("meta", property="og:title")
    og_desc = soup.find("meta", property="og:description")
    og_image = soup.find("meta", property="og:image")

    title = og_title["content"].strip() if og_title and og_title.get("content") else ""
    if not title and soup.title:
        title = soup.title.get_text(strip=True)

    summary = og_desc["content"].strip() if og_desc and og_desc.get("content") else ""
    if not summary:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        summary = " ".join(p for p in paragraphs if len(p) > 40)[:600]

    thumbnail_url = og_image["content"].strip() if og_image and og_image.get("content") else ""
    if thumbnail_url:
        thumbnail_url = urljoin(url, thumbnail_url)

    if not title or not thumbnail_url:
        return None

    return {
        "source": source,
        "title": title,
        "summary": summary,
        "url": url,
        "thumbnail_url": thumbnail_url,
    }


def fetch_latest_articles() -> list[dict]:
    sources = [
        ("TV21", ["https://tv21.tv/sq/", "https://tv21.tv/"]),
        ("Telegrafi", ["https://telegrafi.com/lajme/", "https://telegrafi.com/"]),
    ]
    articles = []

    skip_segments = (
        "/category/", "/tag/", "/author/", "/page/",
        "/video/", "/live/", "/kontakt", "/rreth-nesh",
        "/marketing", "/arkiva", "facebook.com", "instagram.com",
        "youtube.com", "twitter.com", "x.com", "tiktok.com"
    )

    for source_name, candidate_urls in sources:
        soup = None
        active_base = ""

        for base_url in candidate_urls:
            try:
                resp = requests.get(base_url, headers=HEADERS, timeout=20)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    active_base = base_url
                    break
                else:
                    print(f"[{source_name}] {base_url} returned status {resp.status_code}")
            except requests.RequestException as e:
                print(f"[{source_name}] Failed to fetch {base_url}: {e}")

        if not soup:
            continue

        seen_links = []
        for a in soup.find_all("a", href=True):
            href = urljoin(active_base, a["href"].strip()).split("#")[0].split("?")[0]
            if href in seen_links or not href.startswith("http"):
                continue
            if any(seg in href.lower() for seg in skip_segments):
                continue

            if source_name == "TV21" and "tv21.tv/" in href:
                path = href.split("tv21.tv/", 1)[1].strip("/")
                if "/" in path or len(path) > 15:
                    seen_links.append(href)
            elif source_name == "Telegrafi" and "telegrafi.com/" in href:
                path = href.split("telegrafi.com/", 1)[1].strip("/")
                if len(path) > 20 and "-" in path:
                    seen_links.append(href)

            if len(seen_links) >= 8:
                break

        print(f"[{source_name}] Candidate links found: {len(seen_links)}")

        for link in seen_links[:5]:
            details = extract_article_details(link, source_name)
            if details:
                articles.append(details)
                break  # Take the latest valid article per source per run

    return articles


def generate_fb_caption(title: str, summary: str, source: str, url: str) -> str:
    prompt = f"""
Write an engaging, clean Facebook post caption in Albanian for the news page 'VYRO MK'.

Source: {source}
Title: {title}
Summary: {summary}
Article URL: {url}

Rules:
- Summarize the news accurately in 2-3 punchy, journalistic sentences in Albanian.
- Do not invent facts beyond what is provided.
- End with a short call to read more followed by the exact Article URL.
- Add 3-4 relevant Albanian news hashtags at the very bottom.
""".strip()

    last_err = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response.text:
                    print(f"Caption generated using {model_name}")
                    return response.text.strip()
            except (errors.ServerError, errors.APIError) as e:
                last_err = e
                print(f"[{model_name}] Attempt {attempt + 1} failed ({e}); retrying...")
                time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"All Gemini models failed: {last_err}")


def post_photo_to_facebook(image_url: str, caption: str) -> None:
    img_resp = requests.get(image_url, headers=HEADERS, timeout=20)
    img_resp.raise_for_status()

    endpoint = f"https://graph.facebook.com/v21.0/{FB_PAGE_ID}/photos"
    payload = {
        "caption": caption,
        "access_token": FB_PAGE_TOKEN,
    }
    files = {
        "source": ("thumbnail.jpg", io.BytesIO(img_resp.content), "image/jpeg"),
    }

    fb_resp = requests.post(endpoint, data=payload, files=files, timeout=25)
    if not fb_resp.ok:
        print("Facebook API error:", fb_resp.status_code, fb_resp.text)
    fb_resp.raise_for_status()


def main() -> None:
    posted = load_posted()
    articles = fetch_latest_articles()

    if not articles:
        print("No articles fetched.")
        return

    new_posts = 0
    for article in articles:
        if article["url"] in posted:
            print(f"Already posted: {article['url']}")
            continue

        caption = generate_fb_caption(
            title=article["title"],
            summary=article["summary"],
            source=article["source"],
            url=article["url"],
        )
        post_photo_to_facebook(article["thumbnail_url"], caption)

        posted.add(article["url"])
        new_posts += 1
        print(f"Posted [{article['source']}]: {article['title']}")

    if new_posts > 0:
        save_posted(posted)
    else:
        print("No new articles to post.")


if __name__ == "__main__":
    main()