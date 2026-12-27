"""Write the practice data of the tutorial: an invented shop with 60 receipts on 30 days.

Usage: python tools/docs/tutorial_data.py    (the numbers are drawn with a fixed seed, so that the files never change)
"""

import random
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "tutorial" / "data"
PRICES = {"bread": 3, "butter": 4, "milk": 2, "jam": 5, "coffee": 9, "sugar": 2, "tea": 6, "eggs": 4, "rice": 12,
          "fish": 15, "apples": 5, "newspaper": 2}
HABITS = [(["bread", "butter"], 0.45), (["coffee", "sugar"], 0.3), (["fish", "rice"], 0.2), (["milk"], 0.5),
          (["eggs"], 0.25), (["jam"], 0.2), (["tea"], 0.15), (["apples"], 0.25), (["bread"], 0.15)]


def receipts():
    """The receipts: (number, day, {product: quantity})."""
    draw = random.Random(7)
    result = []
    for number in range(1, 61):
        day = (number + 1) // 2
        products = []
        for habit, chance in HABITS:
            if draw.random() < chance:
                products += [product for product in habit if product not in products]
        if day % 7 == 1 and number % 2:                       # every seventh day, with the weekend edition
            products += [product for product in ("newspaper", "coffee") if product not in products]
        if not products:
            products = ["milk"]
        result.append((number, day, {product: draw.choice([1, 1, 1, 2, 3]) for product in products}))
    return result


def main():
    """Write baskets.csv, one receipt per line, and sales.csv, one product per line."""
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    rows = receipts()
    with open(folder / "baskets.csv", "w", encoding="utf-8", newline="\n") as file:
        file.writelines(",".join(products) + "\n" for _, _, products in rows)
    with open(folder / "sales.csv", "w", encoding="utf-8", newline="\n") as file:
        file.write("receipt,day,product,quantity,price\n")
        file.writelines(f"{number},{day},{product},{quantity},{PRICES[product]}\n"
                        for number, day, products in rows for product, quantity in products.items())


if __name__ == "__main__":
    main()
