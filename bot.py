import io
import json
import os
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import errors
from PIL import Image

# --- Configuration ---
FB_PAGE_ID = os.environ["FB_PAGE_ID"].strip()
FB_PAGE_TOKEN = os.environ["FB_PAGE_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

POSTED_FILE = "posted.json"
OVERLAY_FILE = "overlay.png"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
}

# All TV21 & Telegrafi feeds to check every 15 minutes
FEEDS = [
    ("TV21", "https://tv21.tv/sq/"),
    ("TV21 Rajoni", "https://tv21.tv/category/rajoni/"),
    ("TV21 Bota", "https://tv21.tv/category/bota/"),
    ("TV21 Sport", "https://tv21.tv/category/sport/"),
    ("Telegrafi Lajme", "https://telegrafi.com/lajme/"),
    ("Telegrafi Kosovë", "https://telegrafi.com/lajme/kosove/"),
    ("Telegrafi Shqipëri", "https://telegrafi.com/lajme/shqiperi/"),
    ("Telegrafi Maqedoni", "https://telegrafi.com/lajme/maqedoni/"),
    ("Telegrafi Bota", "https://telegrafi.com/bote/nga-bota/"),
    ("Telegrafi Ballkan", "https://telegrafi.com/bote/ballkan/"),
]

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
    # Keep the latest 1000 URLs so posted.json stays fast and compact
    trimmed = sorted(posted)[-1000:]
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
        summary = " ".join(p for p in paragraphs if len(p) > 40)[:700]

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


def fetch_latest_articles(posted: set[str]) -> list[dict]:
    articles = []
    queued_urls = set()

    skip_segments = (
        "/tag/", "/author/", "/page/", "/video/", "/live/",
        "/kontakt", "/rreth-nesh", "/marketing", "/arkiva",
        "facebook.com", "instagram.com", "youtube.com",
        "twitter.com", "x.com", "tiktok.com"
    )

    # Prevent scraping the category/feed homepages themselves as articles
    exact_skip_urls = {url.rstrip("/") for _, url in FEEDS} | {
        "https://tv21.tv",
        "https://telegrafi.com",
        "https://telegrafi.com/bote",
    }

    for source_name, feed_url in FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=20)
            if resp.status_code != 200:
                print(f"[{source_name}] {feed_url} returned status {resp.status_code}, skipping.")
                continue
        except requests.RequestException as e:
            print(f"[{source_name}] Failed to fetch {feed_url}: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        seen_links = []

        for a in soup.find_all("a", href=True):
            href = urljoin(feed_url, a["href"].strip()).split("#")[0].split("?")[0]
            clean_href = href.rstrip("/")

            if (
                href in seen_links
                or not href.startswith("http")
                or clean_href in exact_skip_urls
                or any(seg in href.lower() for seg in skip_segments)
            ):
                continue

            if "tv21.tv/" in href:
                path = clean_href.split("tv21.tv/", 1)[1]
                # Exclude category listing links, keep actual article slugs
                if not path.startswith("category/") and ("/" in path or len(path) > 15):
                    seen_links.append(href)
            elif "telegrafi.com/" in href:
                path = clean_href.split("telegrafi.com/", 1)[1]
                if len(path) > 20 and "-" in path:
                    seen_links.append(href)

            if len(seen_links) >= 6:
                break

        print(f"[{source_name}] Candidate links found: {len(seen_links)}")

        # Check the top 3 newest links per category feed
        for link in seen_links[:3]:
            if link in posted or link in queued_urls:
                continue

            details = extract_article_details(link, source_name)
            if details:
                articles.append(details)
                queued_urls.add(link)

    return articles


def generate_fb_caption(title: str, summary: str, source: str) -> str:
    prompt = f"""
Write a high-engagement Facebook post caption in Albanian for the news page 'INFO ZËRI'.

Category/Source: {source}
Title: {title}
Details: {summary}

Strict Rules:
1. DO NOT include any links, URLs, or website addresses anywhere in the text.
2. Start with a bold, attention-grabbing headline line (with 1 relevant news emoji like 🔴, 🚨, ⚡, or ⚽ for sports).
3. Follow with 2-3 clear, punchy journalistic sentences summarizing the key facts accurately in Albanian. Do not invent facts.
4. End the text with a short, natural question to encourage readers to comment and share their opinion (e.g., "Si e komentoni këtë vendim?" or "Çfarë mendoni ju?").
5. On a new line at the very bottom, include these exact hashtags first, followed by 2-3 relevant high-reach hashtags based on the topic (such as #maqedoniaeveriut #shkup #kosova #shqiperia #sport):
#infozeri #lajme #lajmetefundit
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
                    lines = [
                        line for line in response.text.strip().splitlines()
                        if "http://" not in line and "https://" not in line
                    ]
                    print(f"Caption generated using {model_name}")
                    return "\n".join(lines).strip()
            except (errors.ServerError, errors.APIError) as e:
                last_err = e
                print(f"[{model_name}] Attempt {attempt + 1} failed ({e}); retrying...")
                time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"All Gemini models failed: {last_err}")


def apply_brand_overlay(image_bytes: bytes) -> io.BytesIO:
    base_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    if not os.path.exists(OVERLAY_FILE):
        print(f"Warning: {OVERLAY_FILE} not found, uploading original thumbnail.")
        out = io.BytesIO()
        base_img.convert("RGB").save(out, format="JPEG", quality=92)
        out.seek(0)
        return out

    overlay = Image.open(OVERLAY_FILE).convert("RGBA")

    extrema = overlay.getextrema()
    if extrema[3][0] == 255:
        pixels = overlay.getdata()
        new_pixels = [
            (255, 255, 255, 0) if (r > 245 and g > 245 and b > 245) else (r, g, b, a)
            for (r, g, b, a) in pixels
        ]
        overlay.putdata(new_pixels)

    overlay_resized = overlay.resize(base_img.size, Image.Resampling.LANCZOS)
    combined = Image.alpha_composite(base_img, overlay_resized)

    output = io.BytesIO()
    combined.convert("RGB").save(output, format="JPEG", quality=95)
    output.seek(0)
    return output


def post_photo_to_facebook(image_url: str, caption: str) -> None:
    img_resp = requests.get(image_url, headers=HEADERS, timeout=20)
    img_resp.raise_for_status()

    branded_image = apply_brand_overlay(img_resp.content)

    endpoint = f"https://graph.facebook.com/v21.0/{FB_PAGE_ID}/photos"
    payload = {
        "caption": caption,
        "access_token": FB_PAGE_TOKEN,
    }
    files = {
        "source": ("post_branded.jpg", branded_image, "image/jpeg"),
    }

    fb_resp = requests.post(endpoint, data=payload, files=files, timeout=25)
    if not fb_resp.ok:
        print("Facebook API error:", fb_resp.status_code, fb_resp.text)
    fb_resp.raise_for_status()


def main() -> None:
    posted = load_posted()
    articles = fetch_latest_articles(posted)

    if not articles:
        print("No new articles found across any feed.")
        return

    new_posts = 0
    for article in articles:
        try:
            caption = generate_fb_caption(
                title=article["title"],
                summary=article["summary"],
                source=article["source"],
            )
            post_photo_to_facebook(article["thumbnail_url"], caption)

            posted.add(article["url"])
            new_posts += 1
            print(f"Posted [{article['source']}]: {article['title']}")

            # Save after every post so a mid-run error never causes duplicates
            save_posted(posted)
            time.sleep(3)
        except Exception as e:
            print(f"Error posting [{article['source']}] {article['url']}: {e}")

    print(f"Run complete. Total new posts published: {new_posts}")


if __name__ == "__main__":
    main()