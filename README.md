# AI Food Recommendation for Restaurants

Final project, **020IABMM3 AI for Business and Marketing** (USJ / ESIB).

A point-of-sale (POS) screen for a casual restaurant in Beirut. The waiter takes the order as usual. Pressing **✨ AI Recommend** gives 3–4 dishes chosen for the guest or member at the table, each with the reason why.

The recommendation combines two kinds of AI:

1. **Machine learning on the order history** finds the best safe candidates and the evidence for each one. It looks at:
   - the member's own history
   - guests with similar taste
   - the current weather
   - what is often ordered with the dishes already in the order
   - what is popular at this time of day
2. **A large language model (LLM)** acts like an experienced waiter. It receives those candidates, their evidence and the restaurant's food-pairing guide. It chooses the dishes that go together with the order and explains each one using only the evidence. Its answer is fact-checked before it is shown.

## Run it

Requires Python 3.12. From the project folder (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py      # opens http://localhost:8501
```

- **LLM (optional):** copy `.env.example` to `.env` and add a free `GROQ_API_KEY` (console.groq.com). `GEMINI_API_KEY` is used as a backup. Without a key, the app uses the machine-learning choice only.
- **Tests:** `.venv\Scripts\python -m pytest`
- **Lint:** `.venv\Scripts\ruff check .`
- **Reset the data:** `.venv\Scripts\python -m data.generate`
- **Demo scenarios:** open the sidebar (`>>` top left) and choose **Simulate** to pick any day, hour, temperature and sky.

## How a recommendation is made

```
Waiter presses ✨ AI Recommend
  │  table: guests, member or walk-in, dishes already ordered, allergy, vegetarian, preferences
  ▼
1. Safety filter         dishes with the guest's allergen, or meat for a vegetarian, are removed
2. Machine learning      every remaining dish is scored on evidence from 9,000 past orders  (agent/recommender.py)
                         taste · similar guests · weather lift · often ordered with · popular now · table size
                         + order balance: one main per guest, starters first, no coffee with a main course
3. Retrieval             the matching rules of the food-pairing guide are retrieved          (agent/rag.py)
4. LLM                   chooses 3-4 of the top 10 candidates and explains each with its evidence (agent/ai_chooser.py)
5. Fact check            only candidate ids, one dish per category, no invented numbers,      (agent/check.py)
                         dishes or claims; anything wrong is corrected, an unusable answer falls back to step 2
  ▼
Cards with the dish, the reason and the evidence → "Add to order" → Send → saved to the history (agent/history.py)
```

The panel **🧠 How the AI decided**, under the recommendations, shows:
- the ten candidates with their scores and evidence
- the guide rules that were used
- the exact prompt
- anything the fact check corrected

**Privacy:** the prompt contains no name, phone number, member id or allergy. Unsafe dishes are removed before the LLM step.

## Project structure

```
app.py                  POS screen (Streamlit)
ui.py                   cached data, sidebar settings (time, weather, LLM on/off)
static/pos.css          POS styling
agent/
  context.py            time of day and Beirut weather (Open-Meteo, live or simulated)
  data.py               loads menu, members and orders; allergy and diet check
  basket.py             association rules (often ordered with) and weather lift
  similar_guests.py     collaborative filtering (members with similar taste)
  recommender.py        scores every dish with its evidence; machine-learning choice
  rag.py                TF-IDF retrieval over data/knowledge/*.md
  llm.py                Groq / Gemini client
  ai_chooser.py         LLM chooses and explains the dishes; validation and fallback
  check.py              fact check of every AI text
  history.py            saves sent orders
data/
  generate.py           creates the synthetic dataset
  menu.csv, members.csv, orders.csv, order_items.csv, weather_history.csv
  knowledge/            food-pairing guide, seasonal guide, menu stories, brand voice
tests/                  22 automated tests (safety, personalisation, pairing, fact check, AI validation)
```

## Data

- **Menu, members and orders are synthetic:** 45 dishes, 300 members, 9,000 orders over one year, created by `data/generate.py` with a fixed seed.
- **Members are codes** ("Member 0042", "+961 00 000042"), not real people.
- **The weather is real:** hourly Beirut history from Open-Meteo, 21 Nov 2025 to 20 Nov 2026.
- **Realistic patterns are built into the data**, so the models have something to learn:
  - matching sides
  - cold drinks with meals
  - favourite dishes
  - weather effects
  - bigger tables at weekends

## Limits

- The results depend on synthetic data. A real restaurant would train on its own POS history.
- The LLM step needs internet and an API key, and takes a few seconds. Without it, the machine-learning choice is used.
- Weights of the machine-learning score are set by hand. With real data they could be learned from which suggestions guests accept.

## AI use disclosure

This project was developed with the help of AI coding tools; all code was reviewed, run and tested. In the app, the LLM only chooses among safe candidates and writes short explanations; every recommendation is based on the restaurant's own data and every AI text is checked automatically.
