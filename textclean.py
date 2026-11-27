"""Fix PDF extraction artifacts: the 'la' ligature comes out as 'al' or 'a ' in some fonts."""
import re
import unicodedata

# Exact-word fixes only (a blind replace would break real words like مطالب)
FIXES = {
    "اطالعات": "اطلاعات",
    "اطالعاتی": "اطلاعاتی",
    "اطالع": "اطلاع",
    "طالیی": "طلایی",
}


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    for bad, good in FIXES.items():
        text = text.replace(bad, good)
    # "ب التر" / "باالتر" -> "بالاتر"
    text = re.sub(r"ب\s?ا?التر", "بالاتر", text)
    return text