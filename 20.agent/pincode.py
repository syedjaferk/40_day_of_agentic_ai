def is_valid_pincode(pin):
    """
    Validate an Indian PIN code.

    Rules:
    - Exactly 6 digits (a single space after the 3rd digit is allowed).
    - First digit must be 1‑9 (cannot be 0).
    - Input may be an int or a string.

    Returns:
        bool: True if the PIN code is valid, False otherwise.
    """
    # Convert integers to string
    if isinstance(pin, int):
        pin = str(pin)

    # Must be a string at this point
    if not isinstance(pin, str):
        return False

    # Allow a single space after the third character
    if len(pin) == 7 and pin[3] == " ":
        pin = pin[:3] + pin[4:]  # remove the space

    # After removing optional space, it must be exactly 6 characters
    if len(pin) != 6:
        return False

    # All characters must be digits
    if not pin.isdigit():
        return False

    # First digit cannot be '0'
    return pin[0] != "0"
