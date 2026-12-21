# NewsGenie – An AI-Powered Information and News Assistant
### Course-End Project 1 – Detailed Technical Report & Submission
*Live verification captured on: `2026-12-20T19:39:24.982783+00:00`*

---

## Executive Summary

**NewsGenie** is a unified AI information and real-time news assistant built with **LangGraph**, **OpenAI (`gpt-4o-mini`)**, **multi-tier real-time news providers (NewsAPI / GNews / Verified Live RSS)**, **dynamic web search (Tavily / DuckDuckGo)**, and **Streamlit**. It solves information overload and misinformation by routing every user prompt through a deterministic state machine that differentiates general queries from real-time news requests, filters unreliable or clickbait sources, maintains multi-turn session memory, and degrades gracefully during API outages or missing credentials.

---

## 1. AI Chatbot Design: Conversation Management & Query Differentiation

### 1.1 Query Differentiation Taxonomy (`classify_query`)
Every user message enters the `classify_query` node, which uses OpenAI structured output (`ClassificationResult`)—with a deterministic rule-based classifier fallback when no LLM key is present—to classify intent, category, and external retrieval needs:

| Intent | Description | Routing Path | Example Prompt |
| :--- | :--- | :--- | :--- |
| **`news`** | Requests for current headlines, breaking updates, or category news | `classify_query -> fetch_news -> verify_and_filter -> generate_response` | *"Give me the latest verified technology news headlines today."* |
| **`general`** | Evergreen explanations, definitions, how-to questions, or greetings | `classify_query -> [optional web_search] -> generate_response` | *"Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations."* |
| **`hybrid`** | Conceptual/analytical questions explicitly combined with live news | `classify_query -> fetch_news -> web_search -> verify_and_filter -> generate_response` | *"How do central bank interest rate decisions affect equity markets, and what is the latest finance news today?"* |
| **`clarify`** | Ambiguous, incomplete, or single-character prompts | `classify_query -> generate_response` (targeted clarification) | *"?"* |

### 1.2 Conversation Management & Session Continuity
- **LangGraph Checkpointing (`MemorySaver`)**: Every conversation is bound to a unique `thread_id` (e.g., `session-a1b2c3d4`). Messages are persisted via `Annotated[list[BaseMessage], add_messages]`, isolating concurrent sessions while allowing seamless follow-up turns.
- **Context-Aware Routing**: The classifier inspects the last 4 messages in the thread to resolve follow-ups (e.g., *"Tell me more about the second story"* or *"Now show me finance"*), while preventing stale news turns from misclassifying subsequent evergreen questions.
- **UI Session Controls**: The Streamlit sidebar supports creating new sessions, switching active sessions, clearing chat history, and exporting full session transcripts (including workflow traces) as JSON.

### 1.3 Misinformation & Source Credibility Guard (`verify_and_filter`)
- **4-Tier Domain Registry**: Publishers are scored from `0.00` to `1.00`: **Tier 1 - Verified** (`>= 0.88`, e.g., Reuters, AP, BBC, CNBC, MarketWatch, TechCrunch, Ars Technica, ESPN), **Tier 2 - Established** (`0.72–0.87`, e.g., Forbes, CBS Sports, Investopedia), **Tier 3 - Unverified** (`0.50–0.71`), and **Flagged - Low** (`< 0.50`, known satire/misinformation domains).
- **Content Heuristics**: Sensationalist/clickbait patterns (e.g., *"you won't believe"*, `!!!`, excessive ALL-CAPS, missing publisher) incur automatic score penalties.
- **Deduplication**: Normalized URL matching and Jaccard title similarity (`>= 0.72`) eliminate duplicate stories while preserving the highest-credibility publisher.

---

## 2. Real-Time News Integration: Live Sample Outputs

The outputs below were captured live from the running NewsGenie LangGraph workflow across **Technology**, **Finance**, and **Sports**, plus **General** and **Hybrid** benchmarks.

### 2.1 Technology News Sample Output
- **Prompt:** `Give me the latest verified technology news headlines today.`
- **Workflow Telemetry:** Intent=`news` | Category=`technology` | Nodes=`classify_query -> fetch_news -> verify_and_filter -> generate_response` | Latency=`7953.2 ms` | Fallback=`False`

**Verified Articles Retrieved:**

| # | Source | Credibility Tier | Score | Headline |
| :--- | :--- | :--- | :--- | :--- |
| 1 | BBC Technology | Tier 1 - Verified | 0.95 | [I asked an AI bot to make my phone calls. Here's what happened](https://www.bbc.co.uk/news/articles/cm0eve81dlxro?at_medium=RSS&at_campaign=rss) |
| 2 | BBC Technology | Tier 1 - Verified | 0.95 | [His stunning exam results sparked suspicions of AI cheating - then he was found dead](https://www.bbc.co.uk/news/articles/cwgklldrp8lko?at_medium=RSS&at_campaign=rss) |
| 3 | BBC Technology | Tier 1 - Verified | 0.95 | [007 will return - James Bond game sequel revealed to be in the works](https://www.bbc.co.uk/news/articles/cxlyllyzmj93o?at_medium=RSS&at_campaign=rss) |
| 4 | BBC Technology | Tier 1 - Verified | 0.95 | [We have never seen this many cyber-attacks. This is why they're happening](https://www.bbc.co.uk/news/articles/cm879zv1v791o?at_medium=RSS&at_campaign=rss) |
| 5 | Ars Technica | Tier 1 - Verified | 0.93 | [PBS station learned “important lessons” after losing access to 50TB of data](https://arstechnica.com/information-technology/2026/12/pbs-station-learned-important-lessons-after-losing-access-to-50tb-of-data/) |
| 6 | Ars Technica | Tier 1 - Verified | 0.93 | [A new era of meaner, stealthier payment card skimming attacks is dawning](https://arstechnica.com/security/2026/12/credit-card-skimmer-attacks-on-e-commerce-sites-are-back-in-a-big-way/) |

**Assistant Synthesized Briefing:**

Here are the latest verified technology news headlines:

- **AI Bots Making Phone Calls**: AI bots are increasingly taking over phone calls for humans, but experts warn of potential risks. [Read more](https://www.bbc.co.uk/news/articles/cm0eve81dlxro?at_medium=RSS&at_campaign=rss) (BBC Technology)

- **Tragic Death Linked to Exam Pressure**: The death of study coach Lee Jin-woo raises concerns about the intense pressure of exams on South Korean students. [Read more](https://www.bbc.co.uk/news/articles/cwgklldrp8lko?at_medium=RSS&at_campaign=rss) (BBC Technology)

- **James Bond Game Sequel Announced**: A sequel to the James Bond game is in development, promising to continue the story from "First Light." [Read more](https://www.bbc.co.uk/news/articles/cxlyllyzmj93o?at_medium=RSS&at_campaign=rss) (BBC Technology)

- **Surge in Cyber-Attacks**: A significant increase in cyber-attacks has been reported, affecting various services and major brands. [Read more](https://www.bbc.co.uk/news/articles/cm879zv1v791o?at_medium=RSS&at_campaign=rss) (BBC Technology)

- **PBS Station Data Loss Incident**: Nine PBS faced a major setback after losing access to 50TB of data due to issues with its cloud service provider. [Read more](https://arstechnica.com/information-technology/2026/12/pbs-station-learned-important-lessons-after-losing-access-to-50tb-of-data/) (Ars Technica)

- **Rise of Payment Card Skimming Attacks**: New stealthier methods of payment card skimming are emerging, with over 100 e-commerce sites reported to be affected recently. [Read more](https://arstechnica.com/security/2026/12/credit-card-skimmer-attacks-on-e-commerce-sites-are-back-in-a-big-way/) (Ars Technica)

These articles highlight key themes such as the growing influence of AI, the pressures faced by students, cybersecurity threats, and the evolving landscape of digital commerce.

### 2.2 Finance News Sample Output
- **Prompt:** `Give me the latest verified finance and stock market news today.`
- **Workflow Telemetry:** Intent=`news` | Category=`finance` | Nodes=`classify_query -> fetch_news -> verify_and_filter -> generate_response` | Latency=`5172.3 ms` | Fallback=`False`

**Verified Articles Retrieved:**

| # | Source | Credibility Tier | Score | Headline |
| :--- | :--- | :--- | :--- | :--- |
| 1 | BBC Business | Tier 1 - Verified | 0.95 | [Iran bans sale of GTA 6 over violence and nudity](https://www.bbc.co.uk/news/articles/ckddd77d0769o?at_medium=RSS&at_campaign=rss) |
| 2 | BBC Business | Tier 1 - Verified | 0.95 | [Cartel of building firms overcharged for schools and hospitals, regulator says](https://www.bbc.co.uk/news/articles/c9n70004py6ko?at_medium=RSS&at_campaign=rss) |
| 3 | BBC Business | Tier 1 - Verified | 0.95 | [Huge demand for Grand Theft Auto VI drives up shop sales](https://www.bbc.co.uk/news/articles/ckvg22dl1nq2o?at_medium=RSS&at_campaign=rss) |
| 4 | BBC Business | Tier 1 - Verified | 0.95 | [Why some cyclists run red lights - and what could stop them](https://www.bbc.co.uk/news/articles/c6kgrr3kxl47o?at_medium=RSS&at_campaign=rss) |
| 5 | CNBC Top News | Tier 1 - Verified | 0.91 | [Dividend investing trounced the S&P 500 this year. Here's your income shopping list for 2027](https://www.cnbc.com/2026/12/20/dividend-stocks-to-watch-2027.html) |
| 6 | CNBC Top News | Tier 1 - Verified | 0.91 | [Senate approves AI chip export control bills amid Nvidia scandal, sends to House](https://www.cnbc.com/2026/12/20/senate-passed-chip-export-control-bills-nvidia-scandal-china.html) |

**Assistant Synthesized Briefing:**

Here are the latest verified finance and stock market news updates:

- **Dividend Investing Outperforms S&P 500**: Dividend-paying stocks have significantly outperformed the S&P 500 this year. Investors are encouraged to consider these stocks for robust returns and steady income in 2027. [Read more here](https://www.cnbc.com/2026/12/20/dividend-stocks-to-watch-2027.html) (CNBC).

- **AI Chip Export Control Bills Passed**: The Senate has approved bills aimed at controlling AI chip exports amid a scandal involving Nvidia. These bills will now move to the House for consideration. [Read more here](https://www.cnbc.com/2026/12/20/senate-passed-chip-export-control-bills-nvidia-scandal-china.html) (CNBC).

These updates highlight key trends in dividend investing and regulatory actions affecting the tech sector, particularly in AI and semiconductor industries. If you need more details or specific information, feel free to ask!

### 2.3 Sports News Sample Output
- **Prompt:** `What are the top verified sports news headlines today?`
- **Workflow Telemetry:** Intent=`news` | Category=`sports` | Nodes=`classify_query -> fetch_news -> verify_and_filter -> generate_response` | Latency=`7724.8 ms` | Fallback=`False`

**Verified Articles Retrieved:**

| # | Source | Credibility Tier | Score | Headline |
| :--- | :--- | :--- | :--- | :--- |
| 1 | BBC Sport | Tier 1 - Verified | 0.95 | [England still 'miles off' despite SA win - Root](https://www.bbc.co.uk/sport/cricket/articles/cmkggw12wrzpo?at_medium=RSS&at_campaign=rss) |
| 2 | BBC Sport | Tier 1 - Verified | 0.95 | [Man Utd bottom of the table at Christmas - what does history tell us?](https://www.bbc.co.uk/sport/football/articles/c6jrrd7gr1d2o?at_medium=RSS&at_campaign=rss) |
| 3 | BBC Sport | Tier 1 - Verified | 0.95 | [Moyes questions desire as Everton's season continues to drift](https://www.bbc.co.uk/sport/football/articles/c6399kvl4re1o?at_medium=RSS&at_campaign=rss) |
| 4 | BBC Sport | Tier 1 - Verified | 0.95 | [Spurs make WSL strides as Man Utd seek forward power](https://www.bbc.co.uk/sport/football/articles/cm7003e48ed6o?at_medium=RSS&at_campaign=rss) |
| 5 | BBC Sport | Tier 1 - Verified | 0.95 | [Another collapse and a worrying injury - Palace rue latest costly finale](https://www.bbc.co.uk/sport/football/articles/c9m22nxnnl0eo?at_medium=RSS&at_campaign=rss) |
| 6 | ESPN | Tier 1 - Verified | 0.93 | [Falcons WR London suffers concussion against Commanders](https://www.espn.com/nfl/story/_/id/50839214/falcons-wr-drake-london-suffers-concussion-commanders) |

**Assistant Synthesized Briefing:**

Here are the top verified sports news headlines today:

- **England's Victory Over South Africa**: Despite winning the first Test in Johannesburg, England captain Joe Root states that the team is still "miles off" from their best performance. [BBC Sport](https://www.bbc.co.uk/sport/cricket/articles/cmkggw12wrzpo?at_medium=RSS&at_campaign=rss)

- **Manchester United at the Bottom**: Manchester United finds themselves at the bottom of the Premier League table this Christmas, raising questions about the implications of this position historically. [BBC Sport](https://www.bbc.co.uk/sport/football/articles/c6jrrd7gr1d2o?at_medium=RSS&at_campaign=rss)

- **Everton's Struggles**: David Moyes has expressed concerns about the desire of his Everton players as they continue to struggle, following a defeat to Nottingham Forest that extends their winless streak. [BBC Sport](https://www.bbc.co.uk/sport/football/articles/c6399kvl4re1o?at_medium=RSS&at_campaign=rss)

- **Tottenham's Progress in WSL**: Tottenham Hotspur is making significant progress in the Women's Super League, closing in on the top three, while Manchester United seeks to bolster their forward line after a recent defeat. [BBC Sport](https://www.bbc.co.uk/sport/football/articles/cm7003e48ed6o?at_medium=RSS&at_campaign=rss)

- **Crystal Palace's Late Collapse**: Crystal Palace faced another late setback, conceding a late equalizer against Sunderland and losing striker Jean-Philippe Mateta to injury. [BBC Sport](https://www.bbc.co.uk/sport/football/articles/c9m22nxnnl0eo?at_medium=RSS&at_campaign=rss)

- **Drake London Injured**: Atlanta Falcons wide receiver Drake London suffered a concussion during the game against the Commanders and was ruled out in the second quarter. [ESPN](https://www.espn.com/nfl/story/_/id/50839214/falcons-wr-drake-london-suffers-concussion-commanders)

These headlines reflect key themes of team struggles, injuries, and significant moments in both football and cricket.

### 2.4 General & Hybrid Query Differentiation Samples
- **General Query:** `Explain how Retrieval-Augmented Generation (RAG) reduces AI hallucinations.` -> Intent=`general`, Path=`classify_query -> generate_response`, Latency=`5555.9 ms`.
- **Hybrid Query:** `How do central bank interest rate decisions affect equity markets, and what is the latest finance news today?` -> Intent=`hybrid`, Path=`classify_query -> fetch_news -> web_search -> verify_and_filter -> generate_response`, Articles=`6`, Web Results=`5`, Latency=`10121.6 ms`.

---

## 3. Workflow, API Integration, Error Handling & Performance Optimization

### 3.1 LangGraph State Machine
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify_query(classify_query)
	fetch_news(fetch_news)
	web_search(web_search)
	verify_and_filter(verify_and_filter)
	handle_fallback(handle_fallback)
	generate_response(generate_response)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify_query;
	classify_query -.-> fetch_news;
	classify_query -.-> generate_response;
	classify_query -.-> web_search;
	fetch_news -.-> handle_fallback;
	fetch_news -.-> verify_and_filter;
	fetch_news -.-> web_search;
	handle_fallback --> generate_response;
	verify_and_filter -.-> generate_response;
	verify_and_filter -.-> handle_fallback;
	web_search -.-> generate_response;
	web_search -.-> handle_fallback;
	web_search -.-> verify_and_filter;
	generate_response --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### 3.2 4-Tier API Integration & Fallback Chain
1. **Tier 1 – Primary Commercial APIs (`NewsAPI.org` / `GNews` / `Tavily`)**: Automatically activated when API keys are configured in `.env`, using an 8-second HTTP timeout and 2x exponential backoff retries.
2. **Tier 2 – Parallel Verified Live RSS Feeds (Zero-Key Real-Time)**: Fetches category-curated Tier-1 feeds in parallel via `ThreadPoolExecutor` and round-robin interleaves publishers for source diversity.
3. **Tier 3 – Dynamic Web-News Fallback (`DuckDuckGo News`)**: Automatically invoked if primary news APIs/RSS fail or return zero matches for a niche topic.
4. **Tier 4 – Safe Degraded Mode (`handle_fallback` + Keyless Synthesis)**: If all external news sources fail or all items are rejected by the misinformation guard, NewsGenie refuses to fabricate headlines and returns transparent recovery guidance. If `OPENAI_API_KEY` is missing, the system degrades cleanly to rule-based classification and structured deterministic synthesis.

### 3.3 Live Verified Fallback Scenarios
- **Scenario A (Simulated Primary News/RSS Outage -> Tier-3 Recovery):** Path=`classify_query -> fetch_news -> verify_and_filter -> generate_response`, Fallback=`True`, Recovered Articles=`6` via `ddg_news_fallback`, Latency=`4351.2 ms`.
- **Scenario B (Simulated Total News + Web Outage -> Tier-4 Safe Fallback):** Path=`classify_query -> fetch_news -> handle_fallback -> generate_response`, Fallback=`True`, Mode=`safe_fallback`, Latency=`1435.8 ms`.

### 3.4 Performance Optimization & Automated Verification
- **TTL Caching**: Thread-safe 300-second in-memory `TTLCache` for news and web search responses cuts repeat query latency to sub-millisecond cache hits and protects against API rate limits.
- **Parallel Feed Fetching**: Concurrent RSS retrieval across 3–4 publishers per category keeps total news fetch latency under ~0.6 seconds.
- **Automated Test Suite**: 12/12 `pytest` tests pass covering query classification, credibility/clickbait filtering, deduplication, TTL cache expiry, hybrid routing, Tier-3 & Tier-4 fallbacks, keyless degradation, and session memory isolation.
