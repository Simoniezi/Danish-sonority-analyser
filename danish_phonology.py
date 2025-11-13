# danish_phonology.py
"""
Phonological inventories, sonority hierarchies, and simple Danish
phonotactic helpers for orthography and IPA.

This module is imported by danish_sonority_graph.py.
"""

# ------------------------------------------------------------
# Segment inventories & symbols
# ------------------------------------------------------------

# Orthographic vowels (very simple)
ORTH_VOWELS = set("aeiouyæøåAEIOUYÆØÅ")

# IPA vowels for Danish (simplified inventory)
IPA_VOWELS = set("aɑeɛiɪoɔuʊøœyɐɒæ")

# Prosodic / suprasegmental marks
LENGTH_MARKS = set("ː")       # part of nuclear complex
STOD_MARKS = set("ˀ")         # stød (special handling)
STRESS_MARKS = set("ˈˌ")      # stripped before analysis

# Syllabic diacritic (combining) U+0329
SYLLABIC_DIACRITIC = "\u0329"  # ̩

# Non-syllabic diacritic (combining) U+032F, used in [ʊ̯ ɪ̯ ɐ̯]
NONSYLLABIC_DIACRITIC = "\u032F"  # ̯

# Sonorants that can be syllabic (if marked with ̩)
# (glides j, ʋ are intentionally excluded)
SYLLABIC_CONSONANT_BASES = set("mnrl")

# Sonorant consonants in IPA (for stød basis VCson)
# NOTE: We deliberately EXCLUDE semivowels/glides j, ʋ here:
#   - Csonˀ in Danish is typically m, n, ŋ, l, r, ð, etc.
#   - Glides j, ʋ are non-syllabic and not usual stød-bases.
SONORANT_CONSONANTS_IPA = set("mnŋrlð")

# Obstruent consonants (not expected as Cson for stød)
OBSTRUENT_CONSONANTS_IPA = set("ptkbdgfvsʃʒçxʁɕh")


# ------------------------------------------------------------
# Sonority hierarchies
# ------------------------------------------------------------

# IPA sonority hierarchy for Danish (simplified):
# Most sonorous at index 0; NLTK assigns highest numeric values to tier 0.
DANISH_IPA_HIERARCHY = [
    "aɑeɛiɪoɔuʊøœyɐɒæːˀ",    # vowels + length + stød
    "lrjʋ",                  # liquids & glides
    "mnŋ",                   # nasals
    "fvszʃʒçxʁðɕh",          # fricatives
    "ptkbdg",                # plosives
]

# Orthographic sonority hierarchy (coarse)
DANISH_ORTH_HIERARCHY = [
    "aeiouyæøåAEIOUYÆØÅ",  # vowels
    "lrjvwLRJVW",          # liquids & glides
    "mnMN",                # nasals
    "fszhvFSZHV",          # fricatives
    "ptkbdgPTKBDG",        # stops
]


# ------------------------------------------------------------
# Allowed onset clusters (very simplified, for warnings only)
# ------------------------------------------------------------

# IPA onset clusters (strings, not sets of chars)
# Meant for *warnings*, not a complete description.
ALLOWED_IPA_ONSET_CLUSTERS = {
    # single consonants
    "p", "b", "t", "d", "k", "g",
    "f", "v", "s", "h",
    "m", "n",
    "l", "ʁ", "j", "ʋ", "ð",

    # simple clusters with /l/
    "pl", "bl", "kl", "gl", "fl", "sl",

    # clusters with /ʁ/ (r-like)
    "pʁ", "bʁ", "tʁ", "dʁ", "kʁ", "gʁ", "fʁ",

    # s + stop
    "sp", "st", "sk",

    # s + stop + r
    "spʁ", "stʁ", "skʁ",
}

# Orthographic onset clusters (also just for warnings)
ALLOWED_ORTH_ONSET_CLUSTERS = {
    "p", "b", "t", "d", "k", "g",
    "f", "v", "s", "h",
    "m", "n",
    "l", "r", "j", "v",

    "pl", "bl", "kl", "gl", "fl", "sl",
    "pr", "br", "tr", "dr", "kr", "gr", "fr",
    "sp", "st", "sk",
    "spr", "str", "skr",
}


# ------------------------------------------------------------
# Utility: preprocessing IPA (strip stress)
# ------------------------------------------------------------

def preprocess_ipa(word: str, strip_stress: bool = True) -> str:
    """
    Remove suprasegmental stress marks that don't affect sonority
    (ˈ, ˌ), but keep length (ː) and stød (ˀ), which are part of
    the phonological form.
    """
    if not strip_stress:
        return word
    return "".join(ch for ch in word if ch not in STRESS_MARKS)


# ------------------------------------------------------------
# Phonotactic checks (IPA)
# ------------------------------------------------------------

def check_stod_distribution_ipa(word: str) -> list[str]:
    """
    Very simple Danish stød check.

    Rules encoded:
      - Stød basis is either:
          a) Vːˀ (stød on long vowel → stød nuclear)
          b) Csonˀ (stød on sonorant consonant → coda, non-nuclear)
      - We warn if:
          * stød appears on a vowel not clearly long
          * stød appears on a non-sonorant consonant
          * stød appears word-initial
    """
    warnings: list[str] = []
    chars = list(word)
    n = len(chars)

    for i, ch in enumerate(chars):
        if ch not in STOD_MARKS:
            continue

        # stød at word-beginning?
        if i == 0:
            warnings.append("Warning: stød (ˀ) in word-initial position is unexpected.")
            continue

        prev = chars[i - 1]

        # Case 1: stød follows a vowel
        if prev in IPA_VOWELS:
            # Check for long vowel context (Vːˀ or Vˀː-ish)
            long = False

            # ... Vːˀ pattern: vowel, length, stød
            if i >= 2 and chars[i - 1] in LENGTH_MARKS and chars[i - 2] in IPA_VOWELS:
                long = True

            # ... Vˀː pattern (we allow it, just in case someone writes that)
            if i + 1 < n and chars[i + 1] in LENGTH_MARKS:
                long = True

            if not long:
                warnings.append(
                    "Warning: stød (ˀ) appears on a vowel not clearly marked long "
                    "(expected stød-basis Vː or Csonˀ)."
                )
            continue

        # Case 2: stød follows a consonant
        if prev in SONORANT_CONSONANTS_IPA:
            # This is the VCsonˀ pattern → okay, no warning.
            continue

        # Otherwise, stød on an obstruent → suspicious.
        if prev in OBSTRUENT_CONSONANTS_IPA:
            warnings.append(
                "Warning: stød (ˀ) appears on an obstruent (expected stød-basis Vː or Csonˀ)."
            )

    return warnings


def _first_vowel_index_ipa(syll: str) -> int:
    """
    Return index of first IPA vowel in the syllable or -1 if none.
    """
    for i, ch in enumerate(syll):
        if ch in IPA_VOWELS:
            return i
    return -1


def check_syllable_onsets_ipa(syllables: list[str]) -> list[str]:
    """
    Check syllable onsets against a small list of allowed Danish IPA
    onset clusters. Returns human-readable warnings; this does NOT
    change any boundaries, it just flags suspicious SSP-based splits.
    """
    warnings: list[str] = []

    for idx, syll in enumerate(syllables, start=1):
        fv = _first_vowel_index_ipa(syll)
        if fv <= 0:
            # onset empty or no vowel → nothing to check
            continue

        onset = syll[:fv]

        # ignore stress marks inside onset for cluster check
        cluster = "".join(ch for ch in onset if ch not in STRESS_MARKS)

        if cluster and cluster not in ALLOWED_IPA_ONSET_CLUSTERS:
            warnings.append(
                f"Warning: Syllable {idx} has onset '{onset}' "
                f"(simplified cluster '{cluster}') which is unusual in Danish. "
                "SSP-based syllabification may be off here."
            )

    return warnings


def check_danish_phonotactics_ipa(word: str, syllables: list[str]) -> list[str]:
    """
    Combined phonotactic check for IPA inputs:
      - stød distribution (Vːˀ vs Csonˀ)
      - onset cluster sanity checks

    Returns a list of warning strings (possibly empty).
    """
    warnings = []
    warnings.extend(check_stod_distribution_ipa(word))
    warnings.extend(check_syllable_onsets_ipa(syllables))
    return warnings
