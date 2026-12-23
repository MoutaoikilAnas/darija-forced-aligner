"""Romanize a Darija sentence with uroman, the way align.py does before alignment.

Usage:
    python romanize_example.py
    python romanize_example.py "your Darija sentence"
"""
import sys
import unicodedata

import uroman as ur

# The 27 characters of the model's vocabulary
MMS_LETTERS = set("aienoutsrmkldghybpwcvjzf'qx")

text = sys.argv[1] if len(sys.argv) > 1 else "الدولار لميريكاني ولاّ مهم ف لعالم كامل"
uroman = ur.Uroman()

words = []
for w in text.split():
    rom = uroman.romanize_string(w, lcode="ary").lower()  # "ary" = Moroccan Darija
    rom = unicodedata.normalize("NFKD", rom).encode("ascii", "ignore").decode("utf-8")
    words.append("".join(c for c in rom if c in MMS_LETTERS))

print("Darija:", text)
print("uroman:", " ".join(words))
