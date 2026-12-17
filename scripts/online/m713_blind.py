"""Locked evaluation on three additional procedural rows."""

from m713_route import evaluate

BLIND = [("unseen", 0.93, 7131), ("unseen", 0.96, 7132), ("unseen", 0.99, 7133)]
if __name__ == "__main__":
    evaluate(BLIND, blind=True)
