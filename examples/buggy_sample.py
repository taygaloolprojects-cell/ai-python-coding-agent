def calculate_discount(price, discount_percent):
    # Intentionally missing input validation and edge-case checks
    final_price = price - (price * discount_percent / 100)
    return round(final_price, 2)


def get_user_role(user):
    return user["profile"]["role"].upper()