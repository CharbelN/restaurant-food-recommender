"""Generate the restaurant dataset used by the recommender.

The menu, members and orders are synthetic (fixed random seed, so the result is always the same).
The weather is real: hourly Beirut history from Open-Meteo, downloaded once and saved to
data/weather_history.csv (a seasonal model is used if the service cannot be reached).

Realistic patterns are built in, so there is something to learn:
  - mains come with matching sides (burger -> fries, pizza -> garlic bread, steak -> mashed potatoes)
  - cold drinks with meals; coffee at breakfast or after dessert, never with a main course
  - members have favourite dishes and a favourite drink they order again and again
  - weather changes what people buy: lemonade, jallab and ice cream on hot days,
    lentil soup, sahlab, hot chocolate and knefeh when it is cold or raining
  - groups share starters and platters, weekends bring bigger tables and more desserts
  - some members stop visiting after a few months

Members have no names or real phone numbers, only codes ("Member 0042", "+961 00 000042").

Run from the project folder:  python -m data.generate     (add --refresh-weather to download the weather again)
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from agent.context import MONTHLY_TEMP, condition_for, daypart_for, fetch_history, temp_band_for

SEED = 42
DATA_DIR = Path(__file__).resolve().parent
WEATHER_PATH = DATA_DIR / "weather_history.csv"
N_MEMBERS = 300
N_ORDERS = 9000
START = datetime(2025, 11, 21)
END = datetime(2026, 11, 20, 23, 0)

# item_id, name, category, price (USD), margin (0-1), allergens ("|" separated), tags ("|" separated)
MENU = [
    ("B01", "Shakshuka", "breakfast", 7.5, 0.70, "egg", "breakfast|vegetarian"),
    ("B02", "Manakish Zaatar", "breakfast", 4.0, 0.80, "gluten|sesame", "breakfast|vegetarian"),
    ("B03", "Pancake Stack", "breakfast", 8.0, 0.72, "gluten|egg|dairy", "breakfast|vegetarian|sweet"),
    ("B04", "Avocado Toast", "breakfast", 9.0, 0.65, "gluten", "breakfast|vegan"),
    ("S01", "Hummus", "starter", 5.0, 0.80, "sesame", "vegan|sharing"),
    ("S02", "Fattoush", "starter", 6.0, 0.78, "gluten", "vegan"),
    ("S03", "Chicken Wings", "starter", 8.5, 0.60, "", "sharing|spicy"),
    ("S04", "Mozzarella Sticks", "starter", 7.0, 0.68, "gluten|dairy", "vegetarian|sharing"),
    ("S05", "Lentil Soup", "starter", 5.5, 0.78, "", "vegan|warming|lebanese"),
    ("S06", "Mezze Platter", "starter", 16.0, 0.70, "sesame|gluten", "vegetarian|sharing|platter"),
    ("M01", "Classic Burger", "main", 13.0, 0.62, "gluten|dairy", "burger"),
    ("M02", "Chicken Burger", "main", 12.0, 0.63, "gluten|egg", "burger"),
    ("M03", "Veggie Burger", "main", 12.0, 0.66, "gluten", "burger|vegetarian"),
    ("M04", "Margherita Pizza", "main", 11.0, 0.75, "gluten|dairy", "pizza|vegetarian"),
    ("M05", "Pepperoni Pizza", "main", 13.0, 0.72, "gluten|dairy", "pizza"),
    ("M06", "Penne Arrabbiata", "main", 11.5, 0.76, "gluten", "pasta|vegan|spicy"),
    ("M07", "Fettuccine Alfredo", "main", 13.5, 0.72, "gluten|dairy", "pasta|vegetarian|warming"),
    ("M08", "Grilled Salmon", "main", 21.0, 0.55, "fish", "healthy"),
    ("M09", "Ribeye Steak", "main", 28.0, 0.50, "", "premium"),
    ("M10", "Chicken Caesar Salad", "main", 12.5, 0.68, "gluten|egg|dairy|fish", "healthy|salad|fresh"),
    ("M11", "Shish Taouk Plate", "main", 13.0, 0.65, "dairy", "lebanese"),
    ("M12", "Family Grill Platter", "main", 45.0, 0.58, "dairy", "sharing|platter|lebanese"),
    ("D01", "French Fries", "side", 4.0, 0.85, "", "vegan"),
    ("D02", "Onion Rings", "side", 5.0, 0.82, "gluten", "vegetarian"),
    ("D03", "Garlic Bread", "side", 4.5, 0.83, "gluten|dairy", "vegetarian"),
    ("D04", "Mashed Potatoes", "side", 4.5, 0.80, "dairy", "vegetarian|warming"),
    ("D05", "Side Salad", "side", 4.0, 0.80, "", "vegan|healthy|fresh"),
    ("D06", "Sweet Potato Fries", "side", 5.5, 0.80, "", "vegan"),
    ("R01", "Soft Drink", "drink", 2.5, 0.90, "", "cold"),
    ("R02", "Fresh Lemonade", "drink", 4.0, 0.85, "", "cold|fresh"),
    ("R03", "Iced Latte", "drink", 4.5, 0.80, "dairy", "cold|coffee"),
    ("R04", "Mint Iced Tea", "drink", 3.5, 0.88, "", "cold|fresh"),
    ("R05", "Sparkling Water", "drink", 3.0, 0.85, "", "cold"),
    ("R06", "Fresh Orange Juice", "drink", 4.5, 0.75, "", "cold|fresh|breakfast"),
    ("R07", "Jallab", "drink", 4.0, 0.84, "", "cold|lebanese|fresh"),
    ("E01", "Chocolate Fondant", "dessert", 7.0, 0.75, "gluten|egg|dairy", "sweet|warming"),
    ("E02", "Cheesecake", "dessert", 6.5, 0.74, "gluten|egg|dairy", "sweet"),
    ("E03", "Knefeh", "dessert", 6.0, 0.72, "gluten|dairy", "sweet|lebanese|warming"),
    ("E04", "Fruit Salad", "dessert", 5.0, 0.70, "", "vegan|healthy|fresh"),
    ("E05", "Ice Cream (3 scoops)", "dessert", 5.5, 0.78, "dairy", "sweet|cold"),
    ("C01", "Espresso", "coffee", 2.5, 0.90, "", "hot|coffee"),
    ("C02", "Cappuccino", "coffee", 4.0, 0.85, "dairy", "hot|coffee"),
    ("C03", "Turkish Coffee", "coffee", 3.0, 0.88, "", "hot|coffee|lebanese"),
    ("C04", "Hot Chocolate", "coffee", 4.5, 0.82, "dairy", "hot|sweet|warming"),
    ("C05", "Sahlab", "coffee", 5.0, 0.80, "dairy", "hot|lebanese|warming"),
]

# Drinks served with a meal at lunch and dinner (no coffee, no breakfast juice)
MEAL_DRINKS = ["R01", "R02", "R04", "R05", "R07"]

# How much more (or less) likely a dish is to be chosen in each weather (1 = no effect)
WEATHER_TASTE = {
    "R02": {"hot": 2.2, "warm": 1.4, "mild": 0.8, "cold": 0.4},
    "R07": {"hot": 2.6, "warm": 1.3, "mild": 0.6, "cold": 0.3},
    "R04": {"hot": 1.8, "warm": 1.2, "mild": 0.8, "cold": 0.5},
    "R03": {"hot": 1.6, "warm": 1.2, "mild": 0.9, "cold": 0.5},
    "S05": {"hot": 0.3, "warm": 0.6, "mild": 1.5, "cold": 3.2, "rain": 1.8},
    "M10": {"hot": 1.9, "warm": 1.3, "mild": 0.8, "cold": 0.5},
    "D05": {"hot": 1.5, "warm": 1.2, "cold": 0.7},
    "M07": {"hot": 0.6, "mild": 1.3, "cold": 1.7, "rain": 1.3},
    "D04": {"hot": 0.6, "cold": 1.6, "rain": 1.2},
    "E05": {"hot": 3.0, "warm": 1.7, "mild": 0.6, "cold": 0.2},
    "E04": {"hot": 1.8, "warm": 1.2, "mild": 0.9, "cold": 0.5},
    "E03": {"hot": 0.6, "warm": 0.9, "mild": 1.3, "cold": 1.9, "rain": 1.3},
    "E01": {"hot": 0.6, "mild": 1.2, "cold": 1.6},
    "C04": {"hot": 0.1, "warm": 0.4, "mild": 1.2, "cold": 3.0, "rain": 1.5},
    "C05": {"hot": 0.1, "warm": 0.3, "mild": 1.0, "cold": 3.5, "rain": 1.6},
    "C02": {"hot": 0.6, "cold": 1.4},
}

# Side dish for each kind of main (main or tag -> side probabilities)
SIDE_FOR_MAIN = {
    "burger": [("D01", 0.65), ("D02", 0.25), ("D06", 0.10)],
    "pizza": [("D03", 0.70), ("D05", 0.30)],
    "pasta": [("D03", 0.55), ("D05", 0.45)],
    "M08": [("D05", 0.60), ("D04", 0.40)],
    "M09": [("D04", 0.70), ("D01", 0.30)],
    "M11": [("D01", 0.60), ("D05", 0.40)],
}


def load_weather(refresh: bool = False) -> pd.DataFrame:
    """Hourly Beirut weather: the saved Open-Meteo history, a new download, or a seasonal model offline."""
    if WEATHER_PATH.exists() and not refresh:
        return pd.read_csv(WEATHER_PATH, parse_dates=["time"])
    rows = fetch_history(START.date().isoformat(), END.date().isoformat())
    if rows:
        weather = pd.DataFrame(rows)
        weather["time"] = pd.to_datetime(weather.time)
        weather["source"] = "open-meteo"
        weather.to_csv(WEATHER_PATH, index=False)
        print(f"weather: downloaded {len(weather)} hourly records from Open-Meteo")
        return weather
    print("weather: Open-Meteo not reachable, using the seasonal model")
    times = pd.date_range(START, END, freq="h")
    rng = np.random.default_rng(SEED)
    rain_prob = {12: 0.25, 1: 0.3, 2: 0.25, 3: 0.15, 4: 0.08, 5: 0.03, 10: 0.04, 11: 0.12}
    temps, rain = [], []
    for t in times:
        daily_cycle = 4 * np.sin((t.hour - 9) / 24 * 2 * np.pi)
        temps.append(MONTHLY_TEMP[t.month] + daily_cycle + rng.normal(0, 2))
        rain.append(rng.exponential(1.5) if rng.random() < rain_prob.get(t.month, 0.01) else 0.0)
    return pd.DataFrame({"time": times, "temp_c": np.round(temps, 1), "precipitation": np.round(rain, 1),
                         "weather_code": [61 if r >= 0.2 else 1 for r in rain], "source": "seasonal-model"})


class WeatherLookup:
    def __init__(self, weather: pd.DataFrame):
        self.by_hour = {
            t.to_pydatetime().replace(minute=0, second=0): (float(temp), float(rain or 0), int(code or 0))
            for t, temp, rain, code in zip(weather.time, weather.temp_c, weather.precipitation, weather.weather_code, strict=True)
        }

    def at(self, timestamp: datetime) -> tuple[float, str]:
        temp, rain, code = self.by_hour.get(timestamp.replace(minute=0, second=0), (MONTHLY_TEMP[timestamp.month], 0.0, 1))
        return temp, condition_for(code, rain)


def pick_weighted(options: list[tuple[str, float]]) -> str:
    ids, weights = zip(*options, strict=True)
    return random.choices(ids, weights=weights, k=1)[0]


def taste(item_id: str, band: str, condition: str) -> float:
    effect = WEATHER_TASTE.get(item_id, {})
    weight = effect.get(band, 1.0)
    if condition == "rain":
        weight *= effect.get("rain", 1.0)
    return weight


def sample_item(pool: pd.DataFrame, category: str, band: str, condition: str, only: list[str] | None = None) -> str | None:
    """A dish of one category, weighted by how well it fits the weather."""
    items = pool[pool.category == category].item_id.tolist()
    if only is not None:
        items = [i for i in items if i in only]
    if not items:
        return None
    return random.choices(items, weights=[taste(i, band, condition) for i in items], k=1)[0]


def build_menu() -> pd.DataFrame:
    return pd.DataFrame(MENU, columns=["item_id", "name", "category", "price", "margin", "allergens", "tags"])


def build_members(menu: pd.DataFrame) -> pd.DataFrame:
    mains = menu[menu.category == "main"]
    rows = []
    for i in range(1, N_MEMBERS + 1):
        vegetarian = random.random() < 0.12
        main_pool = mains[mains.tags.str.contains("vegetarian|vegan")] if vegetarian else mains
        main_pool = main_pool[~main_pool.tags.str.contains("platter")]
        allergy = random.choices(["", "gluten", "dairy", "sesame", "fish"], weights=[80, 6, 6, 4, 4])[0]
        if allergy:
            safe_pool = main_pool[~main_pool.allergens.str.contains(allergy)]
            if safe_pool.empty:  # e.g. vegetarian with a gluten allergy: no main left on this menu
                allergy = ""
            else:
                main_pool = safe_pool
        favourites = main_pool.sample(n=min(2, len(main_pool))).item_id.tolist()
        rows.append({
            "member_id": f"MEM{i:04d}",
            "name": f"Member {i:04d}",
            "phone": f"+961 00 {i:06d}",
            "joined": (START - timedelta(days=random.randint(0, 400))).date().isoformat(),
            "vegetarian": vegetarian,
            "allergy": allergy,
            "fav_main_1": favourites[0],
            "fav_main_2": favourites[-1],
            "fav_drink": random.choice(MEAL_DRINKS),
            "lapse_date": (START + timedelta(days=random.randint(90, 300))).date().isoformat() if random.random() < 0.18 else "",
            # not saved, only used to simulate behaviour
            "visit_weight": float(min(np.random.pareto(1.6), 4.0) + 0.2),
            "dessert_averse": random.random() < 0.2,
        })
    return pd.DataFrame(rows)


def random_timestamp() -> datetime:
    day = START + timedelta(days=random.randint(0, (END - START).days))
    weekend = day.weekday() >= 5
    period = random.choices(["breakfast", "lunch", "dinner"], weights=[28 if weekend else 18, 35, 47])[0]
    hour = {"breakfast": random.randint(8, 10), "lunch": random.randint(12, 15), "dinner": random.randint(18, 22)}[period]
    if period == "dinner" and random.random() < 0.3:  # Friday and Saturday nights are busier
        day += timedelta(days=(4 - day.weekday()) % 7 + random.randint(0, 1))
        day = min(day, END.replace(hour=0))
    return day.replace(hour=hour, minute=random.randint(0, 59))


def is_weekend(timestamp: datetime) -> bool:
    return timestamp.weekday() >= 5 or (timestamp.weekday() == 4 and timestamp.hour >= 17)


def eligible(menu: pd.DataFrame, member: pd.Series | None) -> pd.DataFrame:
    """The dishes this member can eat."""
    if member is None:
        return menu
    pool = menu
    if member.vegetarian:
        pool = pool[pool.tags.str.contains("vegetarian|vegan") | ~pool.category.isin(["main", "starter", "breakfast"])]
    if member.allergy:
        pool = pool[~pool.allergens.str.contains(member.allergy)]
    return pool


def build_order_lines(menu: pd.DataFrame, member: pd.Series | None, guests: int, timestamp: datetime,
                      band: str, condition: str) -> list[tuple[str, int]]:
    """(item_id, qty) lines of one order."""
    lines: list[tuple[str, int]] = []
    pool = eligible(menu, member)
    pool_ids = set(pool.item_id)
    part = daypart_for(timestamp.hour)

    def add(item_id: str | None, qty: int) -> None:
        if item_id and item_id in pool_ids:
            lines.append((item_id, qty))

    if part == "breakfast":
        for _ in range(guests):
            add(sample_item(pool, "breakfast", band, condition), 1)
        drink = random.choices(["R06", "R03", "C02", "C03", "C05"],
                               weights=[3, taste("R03", band, condition), 2, 2, taste("C05", band, condition)])[0]
        add(drink, guests)
        return lines

    weekend = is_weekend(timestamp)
    # starters: more likely for groups, and when it is cold (soup)
    starter_prob = {1: 0.15, 2: 0.55}.get(guests, 0.75) + (0.15 if band == "cold" or condition == "rain" else 0)
    if random.random() < starter_prob:
        if guests >= 4 and random.random() < 0.5:
            add("S06", 1)
        else:
            add(sample_item(pool, "starter", band, condition), 1)

    # mains: groups sometimes share the family platter, more often on weekends
    mains_pool = pool[(pool.category == "main") & ~pool.tags.str.contains("platter")]
    diners = guests
    if guests >= 4 and random.random() < (0.45 if weekend else 0.3):
        add("M12", 1)
        diners = guests - 3
    chosen_mains: list[str] = []
    for seat in range(max(diners, 0)):
        if member is not None and seat == 0 and random.random() < 0.65:
            main = member.fav_main_1 if random.random() < 0.7 else member.fav_main_2
        else:
            main = sample_item(mains_pool, "main", band, condition)
        add(main, 1)
        if main:
            chosen_mains.append(main)

    # sides that match the mains
    for main in chosen_mains:
        tags = menu.loc[menu.item_id == main, "tags"].iloc[0]
        key = main if main in SIDE_FOR_MAIN else next((t for t in tags.split("|") if t in SIDE_FOR_MAIN), None)
        if key and random.random() < 0.6:
            add(pick_weighted(SIDE_FOR_MAIN[key]), 1)

    # cold drinks with the meal (almost everyone drinks when it is hot)
    drink_prob = {"hot": 0.92, "warm": 0.82, "mild": 0.72, "cold": 0.6}[band]
    for seat in range(guests):
        if random.random() < drink_prob:
            if member is not None and seat == 0 and random.random() < 0.5:
                add(member.fav_drink, 1)
            else:
                add(sample_item(pool, "drink", band, condition, only=MEAL_DRINKS), 1)

    # dessert, then coffee or a hot drink at the end of the meal
    dessert_prob = (0.33 if part == "dinner" else 0.12) + (0.15 if guests == 2 else 0) + (0.1 if weekend else 0)
    if member is not None and member.dessert_averse:
        dessert_prob *= 0.2
    if random.random() < dessert_prob:
        add(sample_item(pool, "dessert", band, condition), 1 if guests <= 2 else max(1, guests // 2))
    hot_prob = {"hot": 0.08, "warm": 0.18, "mild": 0.32, "cold": 0.5}[band] * (1.0 if part == "dinner" else 0.6)
    if random.random() < hot_prob:
        add(sample_item(pool, "coffee", band, condition), max(1, guests // 2))
    return lines


def merge_lines(lines: list[tuple[str, int]]) -> list[tuple[str, int]]:
    merged: dict[str, int] = {}
    for item_id, qty in lines:
        merged[item_id] = merged.get(item_id, 0) + qty
    return list(merged.items())


def build_orders(menu: pd.DataFrame, members: pd.DataFrame, weather: WeatherLookup) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = dict(zip(menu.item_id, menu.price, strict=True))
    visit_probability = members.visit_weight / members.visit_weight.sum()
    orders, items = [], []
    for n, timestamp in enumerate(sorted(random_timestamp() for _ in range(N_ORDERS)), start=1):
        order_id = f"ORD{n:05d}"
        temp_c, condition = weather.at(timestamp)
        band = temp_band_for(temp_c)
        member = None
        if random.random() < 0.55:
            candidate = members.iloc[np.random.choice(len(members), p=visit_probability)]
            if not (candidate.lapse_date and timestamp.date().isoformat() > candidate.lapse_date):
                member = candidate
        table_sizes = [24, 34, 11, 18, 8, 5] if is_weekend(timestamp) else [30, 37, 10, 14, 5, 4]
        if condition == "rain":  # smaller tables when it rains
            table_sizes = [w * f for w, f in zip(table_sizes, [1.2, 1.1, 1, 0.8, 0.7, 0.6], strict=True)]
        guests = random.choices([1, 2, 3, 4, 5, 6], weights=table_sizes)[0]
        lines = merge_lines(build_order_lines(menu, member, guests, timestamp, band, condition))
        if not lines:
            continue
        orders.append({
            "order_id": order_id,
            "member_id": member.member_id if member is not None else "",
            "timestamp": timestamp.isoformat(timespec="minutes"),
            "daypart": daypart_for(timestamp.hour),
            "weekday": timestamp.strftime("%A"),
            "guests": guests,
            "total": round(sum(prices[i] * q for i, q in lines), 2),
            "temp_c": round(temp_c, 1),
            "temp_band": band,
            "condition": condition,
        })
        items += [{"order_id": order_id, "item_id": i, "qty": q, "source": "staff"} for i, q in lines]
    return pd.DataFrame(orders), pd.DataFrame(items)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    weather = load_weather(refresh="--refresh-weather" in sys.argv)
    menu = build_menu()
    members = build_members(menu)
    orders, order_items = build_orders(menu, members, WeatherLookup(weather))

    menu.to_csv(DATA_DIR / "menu.csv", index=False)
    members.drop(columns=["visit_weight", "dessert_averse"]).to_csv(DATA_DIR / "members.csv", index=False)
    orders.to_csv(DATA_DIR / "orders.csv", index=False)
    order_items.to_csv(DATA_DIR / "order_items.csv", index=False)
    (DATA_DIR / "check_log.csv").unlink(missing_ok=True)

    print(f"menu: {len(menu)} dishes | members: {len(members)} | orders: {len(orders)} | order lines: {len(order_items)}")
    print(f"weather bands: {orders.temp_band.value_counts().to_dict()} | rainy orders: {(orders.condition == 'rain').sum()}")


if __name__ == "__main__":
    main()
