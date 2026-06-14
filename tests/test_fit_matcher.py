from modules.fit_matcher import (CATEGORY_PROTOTYPES, classify_product, fit_verdict,
                                  niche_fit, select_with_pins)

CATEGORIES = ["Beauty", "Personal Care", "Home Care", "Home & Living",
              "Food & Beverage", "Sports & Lifestyle", "Electronics Accessories"]


def test_fit_verdict_thresholds():
    assert fit_verdict(0.90) == "Strong fit"
    assert fit_verdict(0.66) == "Strong fit"
    assert fit_verdict(0.50) == "Decent fit"
    assert fit_verdict(0.40) == "Decent fit"
    assert fit_verdict(0.20) == "Weak fit"


def test_select_with_pins_keeps_pins_and_fills():
    ranked = ["A", "B", "C", "D", "E", "F", "G", "H"]
    # pin B, nothing rejected -> B first, then best non-pinned
    assert select_with_pins(ranked, ["B"], [], 5) == ["B", "A", "C", "D", "E"]


def test_select_with_pins_skips_rejected():
    ranked = ["A", "B", "C", "D", "E", "F", "G", "H"]
    # pin B, reject A,C,D,E (cycled past) -> B + next best F,G,H
    assert select_with_pins(ranked, ["B"], ["A", "C", "D", "E"], 5) == ["B", "F", "G", "H"]


def test_select_with_pins_no_pins():
    ranked = ["A", "B", "C", "D", "E", "F"]
    assert select_with_pins(ranked, [], [], 3) == ["A", "B", "C"]


def test_classify_product_obvious_cases():
    cat, conf = classify_product("Matte Liquid Lipstick",
                                 "long-wear waterproof lip colour", CATEGORIES)
    assert cat == "Beauty"
    assert 0.0 <= conf <= 1.0
    cat2, _ = classify_product("Stainless Steel Protein Shaker Bottle",
                               "leakproof gym shaker for protein shakes", CATEGORIES)
    assert cat2 == "Sports & Lifestyle"


def test_niche_fit_orders_by_relevance():
    niche = "home gym workouts for small apartments, no equipment"
    related = niche_fit("Resistance Bands Set. Sports & Lifestyle. home workout bands", niche)
    unrelated = niche_fit("Matte Lipstick. Beauty. waterproof lip colour", niche)
    assert related > unrelated


def test_prototypes_cover_categories():
    for c in CATEGORIES:
        assert c in CATEGORY_PROTOTYPES


def test_category_commission_means():
    import pandas as pd
    from modules.fit_matcher import category_commission
    df = pd.DataFrame({"category": ["A", "A", "B"],
                       "commission_rate": [0.10, 0.20, 0.30]})
    cc = category_commission(df)
    assert cc["A"] == 0.15
    assert cc["B"] == 0.30
