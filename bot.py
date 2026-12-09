import io
import json
import os
import re
import textwrap
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import errors
from PIL import Image, ImageDraw, ImageFont

# --- Configuration ---
FB_PAGE_ID = os.environ["FB_PAGE_ID"].strip()
FB_PAGE_TOKEN = os.environ["FB_PAGE_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

POSTED_FILE = "posted.json"
OVERLAY_FILE = "overlay.png"
FALLBACK_BG_FILE = "fallback_bg.png"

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
    trimmed = sorted(posted)[-1000:]
    with open(POSTED_FILE, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, ensure_ascii=False, indent=2)


def is_about_telegrafi(text: str) -> bool:
    """Returns True if the title, summary, or caption mentions Telegrafi."""
    return bool(re.search(r"\btelegrafi\w*\b", text, re.IGNORECASE))


def get_category_label(source: str) -> str:
    """Maps a feed name to a clean uppercase category label placed next to LAJME."""
    s = source.lower()
    if "sport" in s:
        return "SPORT"
    if "rajoni" in s:
        return "RAJON"
    if "bota" in s:
        return "BOTË"
    if "kosov" in s:
        return "KOSOVË"
    if "shqip" in s:
        return "SHQIPËRI"
    if "maqedon" in s:
        return "MAQEDONI"
    if "ballkan" in s:
        return "BALLKAN"
    return "TË FUNDIT"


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
    tw_image = soup.find("meta", attrs={"name": "twitter:image"})

    title = og_title["content"].strip() if og_title and og_title.get("content") else ""
    if not title and soup.title:
        title = soup.title.get_text(strip=True)

    # Strip trailing site branding like " - Telegrafi" or " | TV21"
    clean_title = re.sub(r"\s*[-|]\s*(Telegrafi|TV21).*$", "", title, flags=re.IGNORECASE).strip()

    if not clean_title:
        return None

    summary = og_desc["content"].strip() if og_desc and og_desc.get("content") else ""
    if not summary:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        summary = " ".join(p for p in paragraphs if len(p) > 40)[:700]

    # Skip if the article's actual headline or body is about Telegrafi
    if is_about_telegrafi(clean_title) or is_about_telegrafi(summary):
        print(f"[{source}] Skipping article about Telegrafi: {clean_title}")
        return None

    image_candidates = []
    for meta_tag in (og_image, tw_image):
        if meta_tag and meta_tag.get("content"):
            img_u = urljoin(url, meta_tag["content"].strip())
            if img_u not in image_candidates:
                image_candidates.append(img_u)

    for img in soup.select("article img, .wp-post-image, figure img"):
        src = img.get("src") or img.get("data-src") or img.get("data-lazy-src")
        if src:
            img_u = urljoin(url, src.strip())
            if img_u.startswith("http") and not any(x in img_u.lower() for x in ("logo", "icon", "avatar", ".svg")):
                if img_u not in image_candidates:
                    image_candidates.append(img_u)

    return {
        "source": source,
        "title": clean_title,
        "summary": summary,
        "url": url,
        "image_candidates": image_candidates,
    }


def is_valid_article_url(href: str, exact_skip_urls: set[str], skip_segments: tuple[str, ...]) -> bool:
    clean_href = href.rstrip("/")
    if (
        not href.startswith("http")
        or clean_href in exact_skip_urls
        or any(seg in href.lower() for seg in skip_segments)
    ):
        return False

    parsed = urlparse(clean_href)
    domain = parsed.netloc.lower()
    path = parsed.path.strip("/")

    if not path:
        return False

    if "tv21.tv" in domain:
        if path.startswith("category/") or path in ("sq", "mk", "en"):
            return False
        return "/" in path or len(path) > 15

    if "telegrafi.com" in domain:
        parts = [p for p in path.split("/") if p]
        slug = parts[-1] if parts else ""
        return len(slug) > 20 and slug.count("-") >= 2

    return False


def fetch_latest_articles(posted: set[str]) -> list[dict]:
    articles = []
    queued_urls = set()

    skip_segments = (
        "/tag/", "/author/", "/page/", "/video/", "/live/",
        "/kontakt", "/rreth-nesh", "/marketing", "/arkiva",
        "/epaper", "/horoskopi", "/moti", "/lojera",
        "facebook.com", "instagram.com", "youtube.com",
        "twitter.com", "x.com", "tiktok.com"
    )

    exact_skip_urls = {url.rstrip("/") for _, url in FEEDS} | {
        "https://tv21.tv",
        "https://telegrafi.com",
        "https://telegrafi.com/bote",
        "https://telegrafi.com/sport",
        "https://telegrafi.com/ekonomi",
        "https://telegrafi.com/kulture",
        "https://telegrafi.com/lifestyle",
        "https://telegrafi.com/teknologji",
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

        priority_anchors = soup.select("article a[href], h1 a[href], h2 a[href], h3 a[href], h4 a[href], main a[href]")
        all_anchors = priority_anchors if priority_anchors else soup.find_all("a", href=True)

        for a in all_anchors:
            href = urljoin(feed_url, a["href"].strip()).split("#")[0].split("?")[0]
            if href in seen_links:
                continue

            if is_valid_article_url(href, exact_skip_urls, skip_segments):
                seen_links.append(href)

            if len(seen_links) >= 6:
                break

        print(f"[{source_name}] Candidate articles found: {len(seen_links)}")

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

Title: {title}
Details: {summary}

Strict Rules:
1. DO NOT include any links, URLs, or website addresses anywhere in the text.
2. DO NOT mention "Telegrafi" or "TV21" anywhere in the caption.
3. Start with a bold, attention-grabbing headline line (with 1 relevant news emoji like 🔴, 🚨, ⚡, or ⚽ for sports).
4. Follow with 2-3 clear, punchy journalistic sentences summarizing the key facts accurately in Albanian. Do not invent facts.
5. End the text with a short, natural question to encourage readers to comment and share their opinion (e.g., "Si e komentoni këtë vendim?" or "Çfarë mendoni ju?").
6. On a new line at the very bottom, include these exact hashtags first, followed by 2-3 relevant high-reach hashtags based on the topic (such as #maqedoniaeveriut #shkup #kosova #shqiperia #sport):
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


def _load_font(font_paths: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _format_two_lines(title: str, max_chars_per_line: int = 44) -> list[str]:
    """Wraps a headline into at most 2 clean lines."""
    normalized = " ".join(title.split())
    wrapped = textwrap.wrap(normalized, width=max_chars_per_line)
    if not wrapped:
        return [normalized[:max_chars_per_line]]
    if len(wrapped) == 1:
        return wrapped
    first_line = wrapped[0]
    second_line = " ".join(wrapped[1:])
    if len(second_line) > max_chars_per_line:
        second_line = second_line[: max_chars_per_line - 3].rstrip() + "..."
    return [first_line, second_line]


def generate_fallback_news_card(title: str, source: str) -> io.BytesIO:
    """Uses the uploaded fallback_bg.png template, places the category next to LAJME,
    and renders the article title across 2 lines in the middle directly below LAJME."""
    if os.path.exists(FALLBACK_BG_FILE):
        img = Image.open(FALLBACK_BG_FILE).convert("RGBA")
    else:
        print(f"Warning: {FALLBACK_BG_FILE} not found; creating dark base canvas.")
        img = Image.new("RGBA", (1280, 720), (18, 20, 26, 255))

    w, h = img.size
    draw = ImageDraw.Draw(img)

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arialbd.ttf",
    ]
    bold_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arialbd.ttf",
    ]

    cat_font_size = max(24, int(h * 0.042))
    title_font_size = max(32, int(h * 0.058))
    cat_font = _load_font(font_paths, cat_font_size)
    title_font = _load_font(bold_paths, title_font_size)

    # Position category label right next to the "LAJME" red banner (around x=23% of width, y=20% of height)
    category_text = get_category_label(source)
    cat_x = int(w * 0.235)
    cat_y = int(h * 0.195)

    # Dark pill behind the category text so it stays crisp over the glowing red line
    bbox_cat = draw.textbbox((cat_x, cat_y), category_text, font=cat_font)
    pad_x = int(w * 0.012)
    pad_y = int(h * 0.008)
    draw.rounded_rectangle(
        [bbox_cat[0] - pad_x, bbox_cat[1] - pad_y, bbox_cat[2] + pad_x, bbox_cat[3] + pad_y],
        radius=8,
        fill=(15, 16, 22, 220),
        outline=(225, 30, 38, 255),
        width=2,
    )
    draw.text((cat_x, cat_y), category_text, font=cat_font, fill=(255, 255, 255, 255))

    # Render the article title in 2 lines in the middle directly below "LAJME"
    lines = _format_two_lines(title, max_chars_per_line=42)
    line_spacing = int(title_font_size * 1.28)
    start_x = int(w * 0.075)
    start_y = int(h * 0.34)

    # Subtle dark backdrop strip behind the 2-line headline for high contrast
    max_line_w = max(draw.textbbox((0, 0), line, font=title_font)[2] for line in lines)
    block_h = line_spacing * len(lines) + int(h * 0.03)
    draw.rounded_rectangle(
        [start_x - int(w * 0.015), start_y - int(h * 0.015), min(w - int(w * 0.05), start_x + max_line_w + int(w * 0.02)), start_y + block_h],
        radius=12,
        fill=(10, 12, 16, 175),
    )

    for idx, line in enumerate(lines):
        y_pos = start_y + idx * line_spacing
        # Drop shadow + crisp white text
        draw.text((start_x + 2, y_pos + 2), line, font=title_font, fill=(0, 0, 0, 230))
        draw.text((start_x, y_pos), line, font=title_font, fill=(255, 255, 255, 255))

    output = io.BytesIO()
    img.convert("RGB").save(output, format="JPEG", quality=95)
    output.seek(0)
    return output


def apply_brand_overlay(image_bytes: bytes) -> io.BytesIO:
    base_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    if not os.path.exists(OVERLAY_FILE):
        print(f"Warning: {OVERLAY_FILE} not found, uploading without overlay.")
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


def fetch_or_create_image(article: dict) -> io.BytesIO:
    """Uses the article's fetched thumbnail + overlay.png if available;
    otherwise uses fallback_bg.png with category next to LAJME and 2-line title below it."""
    for img_url in article.get("image_candidates", []):
        try:
            img_resp = requests.get(img_url, headers=HEADERS, timeout=20)
            if img_resp.status_code == 200 and img_resp.content:
                Image.open(io.BytesIO(img_resp.content)).verify()
                return apply_brand_overlay(img_resp.content)
            print(f"[{article['source']}] Image returned status {img_resp.status_code}: {img_url}")
        except Exception as e:
            print(f"[{article['source']}] Image download/verify failed ({e}): {img_url}")

    print(f"[{article['source']}] No valid thumbnail found—generating fallback_bg.png card.")
    return generate_fallback_news_card(article["title"], article["source"])


def post_photo_to_facebook(branded_image: io.BytesIO, caption: str) -> None:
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

            if is_about_telegrafi(caption):
                print(f"Skipped post mentioning Telegrafi in caption: {article['title']}")
                posted.add(article["url"])
                save_posted(posted)
                continue

            branded_image = fetch_or_create_image(article)
            post_photo_to_facebook(branded_image, caption)

            posted.add(article["url"])
            new_posts += 1
            print(f"Posted [{article['source']}]: {article['title']}")

            save_posted(posted)
            time.sleep(3)
        except Exception as e:
            print(f"Error posting [{article['source']}] {article['url']}: {e}")

    print(f"Run complete. Total new posts published: {new_posts}")


if __name__ == "__main__":
    main()