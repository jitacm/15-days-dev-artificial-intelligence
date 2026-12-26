"""Simple whole-word rules for college enquiries."""
import re

FALLBACK = ("I couldn't match that question. Try a different wording "
            "or type menu and choose 2 to see the categories.")


def preprocess_text(text):
    """Replace punctuation with spaces so adjacent words stay separate."""
    return " ".join(tokenize_input(text))


def tokenize_input(text):
    return re.findall(r"[^\W_]+", text.lower())


def match_keywords(tokens, keywords):
    """Count distinct shared words. Repeating a word adds no extra votes."""
    return len(set(tokens).intersection(word.lower() for word in keywords))


def find_best_match(question, entries):
    """Prefer an exact question, then the largest keyword overlap."""
    cleaned = preprocess_text(question)
    tokens = cleaned.split()
    best = None
    highest = 0
    for entry in entries:
        if cleaned == preprocess_text(entry["question"]):
            return entry
        score = match_keywords(tokens, entry["keywords"])
        # Strict comparison keeps the first entry in a tie.
        if score > highest:
            highest = score
            best = entry
    return best


def find_tied_entries(question, entries, best):
    """Return every entry that matches the question as strongly as the best."""
    cleaned = preprocess_text(question)
    if cleaned == preprocess_text(best["question"]):
        return [best]
    tokens = cleaned.split()
    top_score = match_keywords(tokens, best["keywords"])
    return [entry for entry in entries
            if match_keywords(tokens, entry["keywords"]) == top_score]


def get_response(question, entries):
    if not preprocess_text(question):
        return "Please enter a question or type menu to return."
    entry = find_best_match(question, entries)
    if not entry:
        return FALLBACK
    tied = find_tied_entries(question, entries, entry)
    if len(tied) > 1:
        options = " or ".join(f'"{item["question"]}"' for item in tied[:3])
        return f"Did you mean {options}? Please type the full question."
    return entry["response"]


def categories(entries):
    """Keep each category once in file order."""
    return list(dict.fromkeys(entry["category"] for entry in entries))


def sample_questions(entries):
    """Show one example from each of ten different categories."""
    examples = {}
    for entry in entries:
        examples.setdefault(entry["category"], entry["question"])
        if len(examples) == 10:
            break
    return list(examples.values())
