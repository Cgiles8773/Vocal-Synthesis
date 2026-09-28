from src import text_normalization as tn

test_sentences = [
    "Add 3/4 cup of flour.",
    "The meeting is on 3/4/2024 at 3:00 PM.",
    "Dr. Smith lives on Main St. near St. Louis.",
    "The score was 3/4 after the first round.",
    "NASA and the FBI released a statement.",
    "That will be $5.50, or about 50% off.",
    "Henry IV ruled in the 14th century.",
    "Call me at 555-1234, it's urgent!",
    "This is a test. No. Yes. Dr. Hello!.",
]

for sentence in test_sentences:
    print(f"\n{sentence}")
    for tok in tn.tokenize(sentence):
        flag = " <-- AMBIGUOUS" if len(tok.candidates) > 1 else ""
        print(
            f"  {tok.pattern_name:12s} {tok.text!r:20s} candidates={tok.candidates}{flag}"
        )
