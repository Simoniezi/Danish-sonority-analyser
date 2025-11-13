"""
Core analysis for Danish sonority and syllable structure.

This module handles:
 - IPA grapheme clustering
 - syllabification (via NLTK + Danish-specific fixes)
 - onset / nucleus / coda assignment (with syllabic consonants in nucleus)
 - phonotactic warnings

The plotting script should import and call `analyze_word`.
"""

import re
from typing import List, Dict, Any

from nltk.tokenize.sonority_sequencing import SyllableTokenizer

from danish_phonology import (
    IPA_VOWELS,
    SYLLABIC_DIACRITIC,
    NONSYLLABIC_DIACRITIC,
    SYLLABIC_CONSONANT_BASES,
    DANISH_IPA_HIERARCHY,
    DANISH_ORTH_HIERARCHY,
    preprocess_ipa,
    check_danish_phonotactics_ipa,
)


# ------------------------------------------------------------
# IPA grapheme clustering
# ------------------------------------------------------------
def cluster_ipa_segments(s: str) -> List[str]:
    """
    Group base symbols with attached combining marks:
      ː (length)
      ˀ (stød)
      ̩ (syllabic)
      ̯ (non-syllabic)
    """
    COMBINING = {"ː", "ˀ", SYLLABIC_DIACRITIC, NONSYLLABIC_DIACRITIC}

    clusters: List[str] = []
    current = ""

    for ch in s:
        if (not current) or (ch not in COMBINING):
            if current:
                clusters.append(current)
            current = ch
        else:
            current += ch

    if current:
        clusters.append(current)

    return clusters


# ------------------------------------------------------------
# Tokenizer selection
# ------------------------------------------------------------
def get_tokenizer(mode: str) -> SyllableTokenizer:
    if mode == "ipa":
        return SyllableTokenizer(lang="da-ipa", sonority_hierarchy=DANISH_IPA_HIERARCHY)
    else:
        return SyllableTokenizer(lang="da", sonority_hierarchy=DANISH_ORTH_HIERARCHY)


# ------------------------------------------------------------
# Syllable boundaries in cluster space
# ------------------------------------------------------------
def get_syllable_boundaries(
    clusters: List[str], syllables: List[List[str]]
) -> List[int]:
    boundaries: List[int] = []
    pos = 0
    for s in syllables[:-1]:
        pos += len(s)
        boundaries.append(pos)
    return boundaries


# ------------------------------------------------------------
# Onset / nucleus / coda analysis
# ------------------------------------------------------------
def analyze_syllable(syll_clusters: List[str], mode: str) -> List[str]:
    """
    Assign onset/nucleus/coda for a single syllable (list of clusters).

    Rules (IPA mode):
    - syllabic consonants (C̩) are nuclei
    - offglides (V̯) are NEVER nuclei
    - vowels (without ̯) are nuclei
    - long syllabic vowels with stød (Vːˀ) are nuclei
    - a syllable may have onset=Ø or coda=Ø
    """
    n = len(syll_clusters)
    if n == 0:
        return []

    nuclear_indices = set()

    def is_vowel(cl: str) -> bool:
        return cl[0] in IPA_VOWELS

    def is_syllabic_cons(cl: str) -> bool:
        return (cl[0] in SYLLABIC_CONSONANT_BASES) and (SYLLABIC_DIACRITIC in cl)

    def has_length(cl: str) -> bool:
        return "ː" in cl

    def has_stod(cl: str) -> bool:
        return "ˀ" in cl

    # 1. Determine nuclei
    for i, cl in enumerate(syll_clusters):

        # Syllabic consonants → nuclei
        if mode == "ipa" and is_syllabic_cons(cl):
            nuclear_indices.add(i)
            continue

        # Offglides → NEVER nucleus
        if mode == "ipa" and NONSYLLABIC_DIACRITIC in cl:
            continue

        # Vowels (not offglides) → nucleus
        if mode == "ipa" and is_vowel(cl):
            nuclear_indices.add(i)

    # 2. Stød on long vowels that are syllabic
    if mode == "ipa":
        for i, cl in enumerate(syll_clusters):
            if NONSYLLABIC_DIACRITIC in cl:
                continue
            if has_stod(cl) and has_length(cl) and is_vowel(cl):
                nuclear_indices.add(i)

    # 3. Ensure some nucleus exists
    if not nuclear_indices:
        nuclear_indices.add(n // 2)

    # We still assume nuclei are contiguous within a syllable window
    start = min(nuclear_indices)
    end = max(nuclear_indices)

    roles: List[str] = []
    for i in range(n):
        if i < start:
            roles.append("onset")
        elif i > end:
            roles.append("coda")
        else:
            roles.append("nucleus")

    return roles


# ------------------------------------------------------------
# Post-processing: offglide-only syllables and syllabic consonants
# ------------------------------------------------------------
def _merge_offglide_only_syllables(
    syllables: List[List[str]],
) -> List[List[str]]:
    """Merge a syllable that consists of a single offglide (V̯) into the previous syllable."""
    merged: List[List[str]] = []
    for s in syllables:
        if len(s) == 1 and NONSYLLABIC_DIACRITIC in s[0]:
            if merged:
                merged[-1].extend(s)
            else:
                merged.append(s)
        else:
            merged.append(s)
    return merged


def _split_on_syllabic_consonants(
    syllables: List[List[str]], mode: str
) -> List[List[str]]:
    """
    Ensure each syllabic consonant (C̩) is the nucleus of its own syllable.

    Implementation:
    - For each syllable, whenever we encounter C̩ and we already have material
      in the current syllable, we start a new syllable at that point.
    """
    if mode != "ipa":
        return syllables
        

    result: List[List[str]] = []
    for s in syllables:
        current: List[str] = []
        for cl in s:
            if SYLLABIC_DIACRITIC in cl and current:
                # close current syllable, start new one at the syllabic consonant
                result.append(current)
                current = [cl]
            else:
                current.append(cl)
        if current:
            result.append(current)
    return result

def _prefer_sd_onset_over_ls_coda(syllables: List[List[str]]) -> List[List[str]]:
    """
    Fix for the 'felsda' problem:
    If a syllable ends in [... l s] but the next syllable starts with [d],
    prefer splitting as: coda [l], onset [sd], not coda [ls], onset [d].
    """
    result = []
    i = 0
    while i < len(syllables):
        s = syllables[i]
        # We need a following syllable
        if i + 1 < len(syllables):
            nxt = syllables[i + 1]

            # Check if we have:  syllable = [..., 'l', 's'], next syllable = ['d', ...]
            if len(s) >= 2 and s[-2] == "l" and s[-1] == "s" and len(nxt) >= 1 and nxt[0] == "d":
                # Rewrite to: [..., 'l']  /  ['s','d',...]
                new_current = s[:-1]   # drop only final 's'
                new_next = ["s", "d"] + nxt[1:]
                result.append(new_current)
                result.append(new_next)
                i += 2
                continue

        result.append(s)
        i += 1

    return result

# ------------------------------------------------------------
# Full analysis pipeline
# ------------------------------------------------------------
def analyze_word(word: str, mode: str) -> Dict[str, Any]:
    """
    Main analysis entry point.

    Returns a dict with:
        clean           - preprocessed word (IPA stress removal etc.)
        clusters        - list of IPA/orthographic clusters
        base_chars      - list of base characters (for sonority values)
        values          - sonority values (per base char)
        syllables       - list of syllables, each a list of clusters
        boundaries      - syllable boundaries (cluster indices)
        roles           - list of onset/nucleus/coda per cluster
        syllable_struct - list of (onset_str, nucleus_str, coda_str, syllable_str)
        warnings        - list of phonotactic warnings (strings)
    """
    tokenizer = get_tokenizer(mode)

    if mode == "ipa":
        clean = preprocess_ipa(word)
        clusters = cluster_ipa_segments(clean)
        base_string = "".join(c[0] for c in clusters)
    else:
        clean = word
        clusters = list(clean)
        base_string = clean

    # Initial syllabification
    raw_sylls = tokenizer.tokenize(base_string)

    # Map to cluster-based syllables
    syllables: List[List[str]] = []
    i = 0
    for s in raw_sylls:
        L = len(s)
        syll_clusters = clusters[i : i + L]
        syllables.append(syll_clusters)
        i += L

    # Danish-specific fixes
    syllables = _merge_offglide_only_syllables(syllables)
    syllables = _split_on_syllabic_consonants(syllables, mode)
    syllables = _prefer_sd_onset_over_ls_coda(syllables)

    # Sonority values per base char
    base_chars = [c[0] for c in clusters]
    vals = tokenizer.assign_values(base_chars)
    _, values = zip(*vals)

    # Boundaries
    boundaries = get_syllable_boundaries(clusters, syllables)

    # Roles per segment + syllable structural strings
    roles: List[str] = [""] * len(clusters)
    syllable_struct = []
    pos = 0
    for s in syllables:
        r = analyze_syllable(s, mode)
        for j in range(len(s)):
            roles[pos + j] = r[j]
        pos += len(s)

        onset = "".join(seg for seg, rr in zip(s, r) if rr == "onset")
        nucleus = "".join(seg for seg, rr in zip(s, r) if rr == "nucleus")
        coda = "".join(seg for seg, rr in zip(s, r) if rr == "coda")
        syllable_struct.append((onset, nucleus, coda, "".join(s)))

    # Phonotactic warnings
    warnings = []
    if mode == "ipa":
        warnings = check_danish_phonotactics_ipa(
            clean, ["".join(x) for x in syllables]
        )
        for seg, r in zip(clusters, roles):
            if seg == "h" and r == "coda":
                warnings.append("Warning: coda [h] is unexpected in Danish.")

    return {
        "clean": clean,
        "clusters": clusters,
        "base_chars": base_chars,
        "values": list(values),
        "syllables": syllables,
        "boundaries": boundaries,
        "roles": roles,
        "syllable_struct": syllable_struct,
        "warnings": warnings,
    }
