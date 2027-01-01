import json
import math
import os
from datetime import datetime, timezone
import feedparser
import yfinance as yf
from google import genai
from google.genai import types

# ================= 設定區 =================
OUTPUT_FILE = "crash_index.json"
MAX_HISTORY = 30

RSS_FEEDS = [
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
]

SYSTEM_PROMPT = """
你是一位華爾街資深量化宏觀分析師兼金融自然語言處理（NLP）引擎。你的任務是閱讀一批最新的美股財經新聞標題與摘要，客觀評估每則新聞的情緒、可信度與系統性風險，並嚴格以 JSON 格式輸出，供下游程式計算「美股爆煲風險指數」。

### 核心分析規則
1. **反標題黨與降權機制**：
   - 缺乏具體數據支持的煽動性字眼（如 CRASH IMMINENT, DOOM, 血洗, 末日）或「萬年大空頭」老調重彈，`credibility_weight` 降至 0.1 - 0.3。
   - 引用具體數據（CPI、非農、信貸利差、美債拍賣、企業財報指引、聯儲局官員或大型投行研究報告），`credibility_weight` 給予 0.7 - 1.0。
2. **反向指標與泡沫識別**：
   - 出現「這次不一樣」、「新範式」、「無腦買入」、「估值不再重要」、「散戶 FOMO」等言論，將 `sentiment` 標記為 +8 到 +10（極度貪婪）。
3. **系統性風險觸發**：
   - 僅在涉及宏觀或結構性裂痕（銀行流動性危機、信貸違約、高收益債利差飆升、大型對沖基金去槓桿、突發能源斷供）時給予高 `structural_risk`（7-10 分）。單一公司常規回調不應超過 4 分。

### 輸出 JSON Schema（嚴格遵守，繁體中文）
{
  "market_regime": "泡沫過熱 | 健康震盪 | 避險升溫 | 恐慌拋售",
  "summary": "100字內繁體中文總結：點出目前機構交易員最關注的 3 個核心風險或過熱訊號。",
  "articles": [
    {
      "id": 1,
      "title": "新聞原標題",
      "sentiment": -10到10的整數,
      "credibility_weight": 0.1到1.0的小數,
      "structural_risk": 0到10的整數,
      "tag": "機構觀點 | 宏觀數據 | 散戶情緒 | 標題黨",
      "reason": "15字內繁體中文簡評打分原因"
    }
  ]
}
"""


def clamp(val: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(val, max_val))


def fetch_valuation_data() -> dict:
    """抓取 SPY 的 Forward/Trailing P/E 與 ^TNX 10年期美債殖利率"""
    spy_info = yf.Ticker("SPY").info
    trailing_pe = spy_info.get("trailingPE")
    forward_pe = spy_info.get("forwardPE")

    # 防呆：若 Yahoo 偶爾漏掉 forwardPE，以 trailingPE 或預設值 20.0 頂替
    if not forward_pe or math.isnan(forward_pe):
        forward_pe = trailing_pe if (trailing_pe and not math.isnan(trailing_pe)) else 20.0
    if not trailing_pe or math.isnan(trailing_pe):
        trailing_pe = forward_pe

    tnx_hist = yf.Ticker("^TNX").history(period="5d")
    if not tnx_hist.empty:
        tnx_yield = float(tnx_hist["Close"].dropna().iloc[-1])
    else:
        tnx_yield = 4.2  # 備用預設值

    # 計算估值風險子項 (0-100)
    earnings_yield = (1.0 / forward_pe) * 100.0
    erp = earnings_yield - tnx_yield  # 單位：百分比點 (%)

    pe_score = clamp(((forward_pe - 15.0) / (25.0 - 15.0)) * 100.0, 0.0, 100.0)
    erp_score = clamp(((3.0 - erp) / 3.0) * 100.0, 0.0, 100.0)
    v_risk = 0.6 * pe_score + 0.4 * erp_score

    return {
        "forward_pe": round(forward_pe, 2),
        "trailing_pe": round(trailing_pe, 2),
        "tnx_yield": round(tnx_yield, 2),
        "erp": round(erp, 2),
        "pe_score": round(pe_score, 1),
        "erp_score": round(erp_score, 1),
        "valuation_risk": round(v_risk, 1),
    }


def fetch_news(limit: int = 18) -> list[dict]:
    """從財經 RSS 抓取最新新聞標題與連結"""
    articles = []
    seen_titles = set()

    for source, url in RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:8]:
                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                summary = entry.get("summary", "").strip()[:200]
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    articles.append({
                        "id": len(articles) + 1,
                        "source": source,
                        "title": title,
                        "summary": summary,
                        "link": link,
                    })
                if len(articles) >= limit:
                    break
        except Exception as e:
            print(f"[Warning] RSS 抓取失敗 ({source}): {e}")
        if len(articles) >= limit:
            break

    return articles


def analyze_news_with_gemini(articles: list[dict]) -> dict:
    """呼叫免費 Gemini API (gemini-2.5-flash) 進行結構化打分"""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("找不到環境變數 GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)

    news_text = "\n".join(
        f"[{a['id']}] ({a['source']}) {a['title']} - {a['summary']}"
        for a in articles
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"以下是最新美股財經新聞，請依規則評分：\n\n{news_text}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    return json.loads(response.text)


def calculate_news_risk(ai_result: dict) -> dict:
    """套用 U 型情緒曲線與系統性風險公式"""
    scored = ai_result.get("articles", [])
    if not scored:
        return {"weighted_sentiment": 0.0, "t_risk": 50.0, "e_risk": 0.0, "c_risk": 0.0, "news_risk": 50.0}

    total_w = sum(max(float(a.get("credibility_weight", 0.5)), 0.05) for a in scored)
    weighted_s = sum(float(a.get("sentiment", 0)) * max(float(a.get("credibility_weight", 0.5)), 0.05) for a in scored) / total_w
    weighted_r = sum(float(a.get("structural_risk", 0)) * max(float(a.get("credibility_weight", 0.5)), 0.05) for a in scored) / total_w

    t_risk = clamp(weighted_r * 10.0, 0.0, 100.0)
    e_risk = clamp((abs(weighted_s) / 10.0) ** 1.5 * 100.0, 0.0, 100.0)
    extreme_count = sum(1 for a in scored if abs(float(a.get("sentiment", 0))) >= 7)
    c_risk = (extreme_count / len(scored)) * 100.0

    news_risk = 0.45 * t_risk + 0.35 * e_risk + 0.20 * c_risk

    return {
        "weighted_sentiment": round(weighted_s, 2),
        "t_risk": round(t_risk, 1),
        "e_risk": round(e_risk, 1),
        "c_risk": round(c_risk, 1),
        "news_risk": round(news_risk, 1),
    }


def get_risk_status(score: float, sentiment: float) -> tuple[str, str]:
    if score <= 35:
        return "安全區", "green"
    elif score <= 65:
        return ("警戒區（估值偏熱）" if sentiment >= 0 else "警戒區（避險升溫）"), "yellow"
    elif score <= 85:
        return ("高危區（泡沫狂熱）" if sentiment >= 0 else "高危區（實質拋壓）"), "orange"
    else:
        return "極端爆煲區", "red"


def load_existing_history() -> list[dict]:
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("history", [])
        except Exception:
            pass
    return []


def main():
    print("1. 抓取美股估值與美債數據...")
    val_data = fetch_valuation_data()

    print("2. 抓取美股財經 RSS...")
    raw_articles = fetch_news(limit=18)
    link_map = {a["id"]: (a["link"], a["source"]) for a in raw_articles}

    print("3. 呼叫 Gemini API 進行新聞情緒打分...")
    ai_result = analyze_news_with_gemini(raw_articles)

    print("4. 計算最終爆煲風險指數...")
    news_metrics = calculate_news_risk(ai_result)
    final_score = round(0.40 * val_data["valuation_risk"] + 0.60 * news_metrics["news_risk"], 1)
    status_label, status_color = get_risk_status(final_score, news_metrics["weighted_sentiment"])

    # 合併連結回新聞列表
    enriched_articles = []
    for item in ai_result.get("articles", []):
        link, source = link_map.get(item.get("id"), ("", "Market News"))
        item["link"] = link
        item["source"] = source
        enriched_articles.append(item)

    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")

    # 更新 30 天歷史紀錄（同一天覆蓋最新值，不同天新增）
    history = load_existing_history()
    new_point = {"date": today_str, "score": final_score, "valuation_risk": val_data["valuation_risk"], "news_risk": news_metrics["news_risk"]}
    if history and history[-1].get("date") == today_str:
        history[-1] = new_point
    else:
        history.append(new_point)
    history = history[-MAX_HISTORY:]

    output = {
        "updated_at": now_utc.isoformat(),
        "crash_index": final_score,
        "status_label": status_label,
        "status_color": status_color,
        "market_regime": ai_result.get("market_regime", "健康震盪"),
        "summary": ai_result.get("summary", ""),
        "valuation": val_data,
        "sentiment_metrics": news_metrics,
        "history": history,
        "articles": enriched_articles,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成！最新美股爆煲風險指數：{final_score} ({status_label})")


if __name__ == "__main__":
    main()
