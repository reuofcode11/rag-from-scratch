"""Turn text into search tokens, with light Arabic normalization."""

import re
import unicodedata

STOPWORDS = {
    # English
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
    "and", "or", "it", "its", "this", "that", "these", "those", "with", "as", "by", "from",
    "what", "which", "who", "how", "why", "when", "where", "do", "does", "did", "i", "you",
    "we", "can", "should", "would", "could", "about", "into", "than", "then", "so", "if",
    # Arabic (small list)
    "في", "من", "على", "إلى", "الى", "عن", "ما", "ماذا", "هو", "هي", "هذا", "هذه", "ذلك",
    "هل", "كيف", "لماذا", "متى", "أين", "و", "أو", "مع",
}


ARABIC_LETTERS = re.compile(r"[؀-ۿ]")
ARABIC_MARKS = re.compile(r"[ً-ْـ]")  # diacritics and tatweel
ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "ال", "لل")
# Arabic-Indic and Persian digits become 0-9, so that '٣٠' matches '30'.
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_arabic(word):
    """Light Arabic normalization so that 'الاسترجاع' and 'بالاسترجاع' match 'استرجاع'.

    Removes diacritics, unifies alef and yaa forms, and strips common prefixes.
    """
    word = ARABIC_MARKS.sub("", word)
    word = re.sub("[إأآ]", "ا", word).replace("ى", "ي")
    for prefix in ARABIC_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            return word[len(prefix):]
    return word


def tokenize(text):
    """Lowercase, split into words (Unicode-aware), normalize Arabic and drop stopwords."""
    tokens = []
    # NFKC turns the joined letter forms that some PDFs produce back into plain letters.
    text = unicodedata.normalize("NFKC", text).translate(DIGITS)
    # Diacritics must be removed BEFORE splitting, or they cut a word into pieces.
    for word in re.findall(r"\w+", ARABIC_MARKS.sub("", text.lower())):
        if word in STOPWORDS:
            continue
        if ARABIC_LETTERS.search(word):
            word = normalize_arabic(word)
            if word in STOPWORDS:
                continue
        if len(word) > 1:
            tokens.append(word)
    return tokens
