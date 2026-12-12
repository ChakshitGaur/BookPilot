"""Turn Open Library's free-form subject tags into a short list of everyday genres, and tidy descriptions for display."""
import re

# genre -> words that, found in a subject tag, point to it. Checked on the lower-cased tag, as whole words or word starts.
GENRES = {
    "Fantasy": ["fantasy", "dragon", "wizard", "witches", "elves", "magic", "sword and sorcery", "fairy tale"],
    "Science fiction": ["science fiction", "space opera", "dystopia", "extraterrestrial", "time travel", "cyberpunk", "robots", "life on other planets"],
    "Mystery": ["mystery", "detective", "murder", "whodunit", "private investigators", "police"],
    "Thriller": ["thriller", "suspense", "espionage", "spies", "serial murder", "terroris", "conspirac"],
    "Romance": ["romance", "love stories", "man-woman relationships", "courtship"],
    "Horror": ["horror", "ghost", "vampire", "haunted", "occult", "supernatural", "werewolves", "zombies"],
    "Historical fiction": ["historical fiction", "historical romance", "historical mystery"],
    "Classics": ["classic", "english literature", "american literature", "french literature", "russian literature", "literary collections"],
    "Young adult": ["young adult", "teenagers", "teen "],
    "Children": ["juvenile", "children", "picture books", "ages 4", "ages 5", "ages 6", "ages 7", "ages 8", "ages 9", "ages 10"],
    "Humor": ["humor", "humour", "comedy", "satire", "wit and humor"],
    "Biography & memoir": ["biograph", "autobiograph", "memoir", "diaries"],
    "History": ["history", "world war", "civil war", "ancient", "medieval", "revolution"],
    "Science & nature": ["science", "nature", "physics", "biology", "animals", "ecology", "astronomy", "mathematics", "evolution", "universe"],
    "Religion & spirituality": ["religion", "spiritual", "bible", "christian", "buddhis", "meditation", "new age", "prayer", "theology"],
    "Self-help & psychology": ["self-help", "self-actualization", "conduct of life", "psycholog", "success", "motivation", "happiness"],
    "Business & money": ["business", "economics", "management", "investing", "finance", "marketing", "leadership"],
    "Cooking & food": ["cooking", "cookery", "recipes", "food", "diet", "nutrition", "wine"],
    "Travel": ["guidebooks", "description and travel", "voyages and travels", "travel guide", "travel writing", "tourism", "travelers", "travel -"],
    "Health": ["health", "medicine", "fitness", "exercise", "disease", "pregnancy"],
    "Arts & entertainment": ["art ", "arts", "music", "photograph", "film", "painting", "theater", "dance", "architecture"],
    "Poetry & drama": ["poetry", "poems", "drama", "plays", "shakespeare"],
    "Crime & true crime": ["true crime", "criminals", "organized crime", "prisons"],
}


def _pattern(words):
    """Each word must start a word in the tag; a word written with a trailing space must also end one."""
    return re.compile("|".join(r"\b" + re.escape(w.strip()) + (r"\b" if w.endswith(" ") else "") for w in words))


_PATTERNS = {genre: _pattern(words) for genre, words in GENRES.items()}
NONFICTION = {"History", "Science & nature", "Religion & spirituality", "Self-help & psychology", "Business & money", "Cooking & food",
              "Travel", "Health", "Arts & entertainment", "Biography & memoir", "Crime & true crime"}  # "science fiction" is not science
MAX_GENRES = 3
_NOISE = re.compile(r"^(nyt:|new york times|open_syllabus|accessible book|protected daisy|in library|lending library|reading level|large type|overdrive|internet archive|"
                    r"long now|fiction, general$|[a-z]{2,3}:|\d+$)", re.I)


def genres_for(subjects):
    """Up to three genres for a list of subject tags, the best-supported first. [] when nothing fits."""
    tags = [s.lower() for s in subjects if isinstance(s, str)]
    scores = {genre: sum(1 for tag in tags if pattern.search(tag) and not (genre in NONFICTION and "fiction" in tag))
              for genre, pattern in _PATTERNS.items()}
    scores["Travel"] += tags.count("travel")  # the bare tag; "time travel" is not travel
    ranked = sorted((g for g, n in scores.items() if n), key=lambda g: (-scores[g], list(GENRES).index(g)))
    if ranked:  # one stray tag among many is not a genre: ask for two, and for a fair share of what the leading genre has
        need = max(2 if len(tags) >= 10 else 1, -(-scores[ranked[0]] // 5))
        ranked = [g for g in ranked if scores[g] >= need] or ranked[:1]
    found = ranked[:MAX_GENRES]
    if not found and any("fiction" in tag or "novel" in tag for tag in tags):
        found = ["Fiction"]
    return found


def tidy_subjects(subjects, limit=8):
    """The first few subject tags that look like a topic and not a catalogue note."""
    kept, seen = [], set()
    for subject in subjects:
        if not isinstance(subject, str):
            continue
        text = subject.strip()
        if not text or len(text) > 60 or "|" in text or _NOISE.search(text) or text.lower() in seen:
            continue
        seen.add(text.lower())
        kept.append(text)
        if len(kept) == limit:
            break
    return kept


def clean_description(text, limit=700):
    """A short plain-text description: markdown links reduced to their text, source notes and separators cut off."""
    if not isinstance(text, str):
        return None
    text = re.split(r"-{5,}|\n\s*(?:source|see also|contains)\b|\(\[source\]", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\[\d*\]", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 40:
        return None
    if len(text) > limit:
        cut = text[:limit]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        text = cut[:end + 1] if end > limit // 2 else cut.rsplit(" ", 1)[0] + "…"
    return text
