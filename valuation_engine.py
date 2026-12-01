# valuation_engine.py
from typing import Dict, Any

BASE_TRADE_IN_VALUES = {
    "iphone 13": 24000,
    "iphone 14": 31000,
    "iphone 15": 42000,
    "samsung s22": 19500,
    "samsung s23": 28000,
    "oneplus 11": 21000,
    "redmi note 12": 6500,
    "vivo v29": 13500
}

def evaluate_trade_in(
    device_model: str,
    screen_condition: str = "minor_scratches",
    body_condition: str = "good",
    battery_above_80: bool = True,
    has_original_charger: bool = True
) -> Dict[str, Any]:
    """Deterministic trade-in valuation engine with rule-based deductions."""
    normalized = device_model.strip().lower()
    base_value = BASE_TRADE_IN_VALUES.get(normalized)

    if not base_value:
        return {
            "eligible": False,
            "device_model": device_model,
            "message": "Device model requires manual in-store inspection for exact buyback quote."
        }

    deductions = []
    final_value = float(base_value)

    # Screen condition rule
    if screen_condition == "minor_scratches":
        deduct = round(base_value * 0.10)
        final_value -= deduct
        deductions.append(f"Minor screen scratches (-₹{deduct})")
    elif screen_condition == "cracked":
        deduct = round(base_value * 0.45)
        final_value -= deduct
        deductions.append(f"Cracked display (-₹{deduct})")

    # Body condition rule
    if body_condition == "dented":
        deduct = round(base_value * 0.12)
        final_value -= deduct
        deductions.append(f"Frame/body dents (-₹{deduct})")

    # Battery & accessories
    if not battery_above_80:
        final_value -= 1500
        deductions.append("Battery health below 80% (-₹1,500)")

    if not has_original_charger:
        final_value -= 800
        deductions.append("Missing original charger/box (-₹800)")

    final_quote = max(1000, round(final_value))

    return {
        "eligible": True,
        "device_model": device_model.title(),
        "base_value": base_value,
        "deductions": deductions,
        "estimated_exchange_value": final_quote,
        "note": "Subject to physical IMEI and diagnostics verification at branch."
    }

if __name__ == "__main__":
    print(evaluate_trade_in("iPhone 13", screen_condition="minor_scratches"))