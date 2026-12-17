"""Product catalogue with food-science parameters used by the data simulator.

Every product is described by the conditions under which its *reference* shelf
life holds, plus the cardinal values (minimum growth temperature, pH and water
activity limits) of the spoilage organisms that typically end its life.

The values are rounded, literature-informed estimates meant to produce realistic
behaviour (e.g. chilled raw chicken lasting about a week, curd outlasting milk,
bread moulding faster in humid storage). They are not a substitute for a
challenge test on a real product.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PACKAGING_FACTORS: dict[str, float] = {
    # Relative spoilage-growth rate versus an air (aerobic) pack.
    "Air": 1.00,
    "Sealed": 0.80,
    "Vacuum": 0.70,
    "MAP": 0.60,  # modified-atmosphere packaging (CO2 / N2)
}

PRESERVATIVE_FACTOR = 0.70  # e.g. sorbate / propionate / nisin at legal levels
ABUSE_TEMP_C = 25.0  # temperature during a cold-chain break


@dataclass(frozen=True)
class Product:
    name: str
    category: str
    ref_temp_c: float  # temperature at which ref_shelf_life_days holds
    ref_shelf_life_days: float
    t_min_c: float  # notional minimum growth temperature (Ratkowsky Tmin)
    ph_mean: float
    ph_sd: float
    ph_min: float
    ph_opt: float
    aw_mean: float
    aw_sd: float
    aw_min: float
    n0_mean: float  # initial load, log10 CFU/g
    n0_sd: float
    spoilage_log: float  # load at which the product is sensorially spoiled
    temp_range_c: tuple[float, float]
    packaging: tuple[str, ...]
    preservative_allowed: bool
    humidity_sensitive: str | None = None  # "dry" -> wilts, "moist" -> moulds
    notes: str = field(default="", compare=False)


PRODUCTS: tuple[Product, ...] = (
    Product(
        "Pasteurized Milk",
        "Dairy",
        4,
        12,
        -4,
        6.70,
        0.08,
        4.5,
        7.0,
        0.995,
        0.002,
        0.94,
        2.5,
        0.5,
        7.0,
        (0, 15),
        ("Air", "Sealed"),
        False,
        notes="Psychrotrophic Pseudomonas spoilage",
    ),
    Product(
        "Paneer",
        "Dairy",
        4,
        7,
        -8,
        5.80,
        0.20,
        4.4,
        7.0,
        0.970,
        0.010,
        0.91,
        3.5,
        0.5,
        7.0,
        (0, 32),
        ("Air", "Vacuum", "MAP"),
        True,
        notes="Fresh acid-heat coagulated cheese, high moisture",
    ),
    Product(
        "Curd (Dahi)",
        "Dairy",
        4,
        14,
        -8,
        4.40,
        0.15,
        3.3,
        5.5,
        0.980,
        0.005,
        0.90,
        2.0,
        0.5,
        6.0,
        (0, 32),
        ("Air", "Sealed"),
        True,
        notes="Yeast & mould spoilage after acidification",
    ),
    Product(
        "Raw Chicken",
        "Meat & Poultry",
        4,
        7,
        -6,
        6.20,
        0.15,
        5.0,
        7.0,
        0.990,
        0.004,
        0.94,
        4.0,
        0.5,
        7.5,
        (-1, 15),
        ("Air", "Vacuum", "MAP"),
        False,
        notes="Pseudomonas spp. dominate aerobically",
    ),
    Product(
        "Minced Mutton",
        "Meat & Poultry",
        4,
        4,
        -5,
        6.00,
        0.15,
        5.0,
        7.0,
        0.990,
        0.004,
        0.94,
        4.5,
        0.5,
        7.5,
        (-1, 15),
        ("Air", "Vacuum", "MAP"),
        False,
        notes="High surface area accelerates spoilage",
    ),
    Product(
        "Fresh Fish (Rohu)",
        "Seafood",
        0,
        11,
        -9,
        6.60,
        0.15,
        5.2,
        7.0,
        0.990,
        0.004,
        0.94,
        3.5,
        0.5,
        7.0,
        (-1, 12),
        ("Air", "Vacuum", "MAP"),
        False,
        notes="Iced storage reference; Shewanella / Pseudomonas",
    ),
    Product(
        "White Bread",
        "Bakery",
        25,
        5,
        2,
        5.60,
        0.20,
        3.5,
        6.5,
        0.950,
        0.010,
        0.80,
        1.5,
        0.5,
        5.0,
        (12, 38),
        ("Air", "Sealed", "MAP"),
        True,
        "moist",
        notes="Mould growth; faster in humid storage",
    ),
    Product(
        "Cooked Rice",
        "Ready-to-Eat",
        4,
        4,
        -6,
        6.50,
        0.20,
        4.8,
        7.0,
        0.970,
        0.010,
        0.91,
        3.0,
        0.5,
        7.0,
        (2, 35),
        ("Air", "Sealed"),
        False,
        notes="Bacillus cereus risk at ambient temperature",
    ),
    Product(
        "Idli/Dosa Batter",
        "Ready-to-Eat",
        4,
        5,
        -6,
        4.60,
        0.20,
        3.6,
        5.8,
        0.970,
        0.010,
        0.90,
        5.5,
        0.4,
        8.5,
        (2, 35),
        ("Air", "Sealed"),
        True,
        notes="Over-fermentation / sourness ends acceptability",
    ),
    Product(
        "Spinach",
        "Fresh Produce",
        4,
        8,
        -8,
        6.30,
        0.20,
        4.5,
        7.0,
        0.990,
        0.003,
        0.94,
        4.5,
        0.5,
        8.0,
        (0, 30),
        ("Air", "MAP"),
        False,
        "dry",
        notes="Wilting at low RH plus soft-rot bacteria",
    ),
    Product(
        "Tomato",
        "Fresh Produce",
        12,
        14,
        2,
        4.30,
        0.15,
        3.5,
        5.5,
        0.990,
        0.003,
        0.92,
        2.5,
        0.5,
        6.5,
        (8, 35),
        ("Air", "MAP"),
        False,
        "dry",
        notes="Reference at ~12 C to avoid chilling injury",
    ),
    Product(
        "Orange Juice (Pasteurized)",
        "Beverages",
        4,
        21,
        -8,
        3.80,
        0.15,
        2.9,
        5.0,
        0.980,
        0.005,
        0.90,
        1.5,
        0.5,
        6.0,
        (0, 30),
        ("Sealed", "Air"),
        True,
        notes="Yeast-driven fermentation spoilage",
    ),
)

PRODUCT_BY_NAME: dict[str, Product] = {p.name: p for p in PRODUCTS}
PRODUCT_NAMES: tuple[str, ...] = tuple(p.name for p in PRODUCTS)
CATEGORIES: tuple[str, ...] = tuple(sorted({p.category for p in PRODUCTS}))


def get_product(name: str) -> Product:
    try:
        return PRODUCT_BY_NAME[name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"Unknown product '{name}'. Choose from: {', '.join(PRODUCT_NAMES)}") from exc
