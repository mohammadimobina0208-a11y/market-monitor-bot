import os
from datetime import datetime, timezone
import requests
import feedparser
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_MODEL = "meta-llama/llama-3-8b-instruct"

# Add or remove feeds here
RSS_FEEDS = [
    "https://www.spglobal.com/commodityinsights/en/rss/oil.xml",
    "https://www.spglobal.com/commodityinsights/en/rss/natural-gas.xml",
    "https://www.rigzone.com/news/rss/rigzone_headlines.aspx",
    "https://www.offshore-energy.biz/rss",
    "https://gcaptain.com/feed/",
]

MAX_ARTICLES_PER_FEED = 5
MAX_TOTAL_ARTICLES = 20


def check_env():
    required_vars = {
        "TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN,
        "TELEGRAM_CHAT_ID": TELEGRAM_CHAT_ID,
        "OPENROUTER_API_KEY": OPENROUTER_API_KEY,
    }

    missing = [key for key, value in required_vars.items() if not value]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")


def fetch_feed_articles():
    articles = []
    errors = []

    for feed_url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed_url)

            if parsed.bozo:
                errors.append(f"Feed parse warning: {feed_url}")
                continue

            feed_title = parsed.feed.get("title", feed_url)

            for entry in parsed.entries[:MAX_ARTICLES_PER_FEED]:
                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                summary = entry.get("summary", "").strip()
                published = entry.get("published", "").strip()

                if title:
                    articles.append({
                        "source": feed_title,
                        "title": title,
                        "link": link,
                        "summary": summary,
                        "published": published,
                    })

        except Exception as e:
            errors.append(f"Failed feed {feed_url}: {str(e)}")

    # Deduplicate by title
    seen_titles = set()
    unique_articles = []
    for article in articles:
        key = article["title"].lower()
        if key not in seen_titles:
            seen_titles.add(key)
            unique_articles.append(article)

    return unique_articles[:MAX_TOTAL_ARTICLES], errors


def build_prompt(articles):
    if not articles:
        return "No articles were collected."

    blocks = []
    for article in articles:
        block = (
            f"Source: {article['source']}\n"
            f"Published: {article['published']}\n"
            f"Title: {article['title']}\n"
            f"Summary: {article['summary']}\n"
            f"Link: {article['link']}"
        )
        blocks.append(block)

    articles_text = "\n\n---\n\n".join(blocks)

    prompt = f"""
You are preparing a concise Telegram market briefing based only on the news items provided below.

Focus on:
1. Key developments
2. Main themes
3. Market sentiment: Bullish, Bearish, Neutral, or Mixed
4. Why that sentiment fits
5. The 3 most important headlines
6. Brief implications for oil, freight, energy, or geopolitics when relevant

Rules:
- Use only the provided news
- Do not invent missing data
- Keep it concise and professional
- Format for easy Telegram reading

News items:
{articles_text}
"""
    return prompt.strip()


def summarize(prompt: str) -> str:
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=700,
    )

    return response.choices[0].message.content.strip()


def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "disable_web_page_preview": True
        },
        timeout=30
    )
    response.raise_for_status()


def main():
    check_env()

    articles, errors = fetch_feed_articles()

    if not articles:
        error_text = "Bot ran, but no RSS/news articles were collected."
        if errors:
            error_text += "\n\nErrors:\n" + "\n".join(errors[:10])
        send_telegram_message(error_text)
        return

    prompt = build_prompt(articles)
    summary = summarize(prompt)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    final_message = f"Market News Summary\nRun time: {now}\n\n{summary}"

    if errors:
        final_message += "\n\nWarnings:\n" + "\n".join(f"- {e}" for e in errors[:5])

    chunk_size = 3500
    for i in range(0, len(final_message), chunk_size):
        send_telegram_message(final_message[i:i + chunk_size])


if __name__ == "__main__":
    main()