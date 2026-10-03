# Maps (heteronym, Penn Treebank tag) -> which cmudict pronunciation to use.
#
# cmudict is the only source of pronunciations: the map stores an index into
# cmudict.dict()[word], never hand-written ARPAbet. Heteronyms that cmudict
# only knows one reading of (house, mouth, affect, ...) aren't mapped and just
# use that single entry; words cmudict lacks entirely (pasty, rerelease) are
# left for the letter-to-sound model.

HETERONYM = ['abstract', 'abuse', 'abuses', 'addict', 'advocate', 'affect', 'affiliate', 'aged', 'aggregate', 'alternate', 'analyses', 'animate', 'appropriate', 'approximate', 'articulate', 'associate', 'attribute', 'august', 'axes', 'bass', 'blessed', 'bologna', 'bow', 'buffet', 'celtic', 'close', 'combine', 'compact', 'compound', 'compress', 'conduct', 'confines', 'conflict', 'conglomerate', 'conjugate', 'conscript', 'console', 'consort', 'construct', 'consummate', 'content', 'contest', 'contract', 'contrast', 'converse', 'convert', 'convict', 'coordinate', 'correlate', 'decrease', 'defect', 'degenerate', 'delegate', 'deliberate', 'desert', 'deviate', 'diagnoses', 'diffuse', 'discard', 'discharge', 'discount', 'document', 'dove', 'duplicate', 'elaborate', 'entrance', 'escort', 'estimate', 'excuse', 'expatriate', 'exploit', 'export', 'expose', 'extract', 'fragment', 'frequent', 'graduate', 'house', 'impact', 'implant', 'implement', 'import', 'incense', 'incline', 'increase', 'increment', 'initiate', 'insert', 'instrument', 'insult', 'interchange', 'intimate', 'intrigue', 'invalid', 'invert', 'invite', 'isolate', 'jesus', 'job', 'laminate', 'lead', 'learned', 'live', 'lives', 'mate', 'minute', 'misuse', 'mobile', 'moderate', 'moped', 'mouth', 'nestle', 'object', 'ornament', 'overthrow', 'pasty', 'perfect', 'perfume', 'permit', 'pervert', 'pigment', 'polish', 'postulate', 'precipitate', 'predicate', 'present', 'produce', 'progress', 'project', 'protest', 'ravel', 'reading', 'read', 'rebel', 'record', 'recount', 'refund', 'refuse', 'reject', 'rerelease', 'resume', 'retard', 'rodeo', 'row', 'sake', 'separate', 'sow', 'subject', 'subordinate', 'supplement', 'suspect', 'syndicate', 'tear', 'transform', 'transplant', 'transport', 'upset', 'uses', 'use', 'wind', 'winds', 'wound']

_PENN_CLASSES = {
    'NN': 'noun', 'NNS': 'noun',
    'NNP': 'proper', 'NNPS': 'proper',
    'VBD': 'verb_past', 'VBN': 'verb_past',
    'VB': 'verb', 'VBP': 'verb', 'VBZ': 'verb', 'VBG': 'verb',
    'JJ': 'adj', 'JJR': 'adj', 'JJS': 'adj',
    'RB': 'adv', 'RBR': 'adv', 'RBS': 'adv',
}

# When a word has no entry for a class, try this one before "default".
_CLASS_FALLBACK = {
    'proper': 'noun',
    'verb_past': 'verb',
}

# word -> {class: index into cmudict.dict()[word], "default": index}
# Comments show cmudict's entries in index order.
HETERONYM_POS_MAP: dict[str, dict[str, int]] = {
    # --- noun/adjective vs. verb (stress shift, -ate, s/z) ---
    'abstract':     {'verb': 0, 'default': 1},     # AE0 B S T R AE1 K T | AE1 B S T R AE2 K T
    'abuse':        {'verb': 1, 'default': 0},     # ...UW1 S | ...UW1 Z
    'abuses':       {'verb': 1, 'default': 0},     # ...UW1 S IH0 Z | ...UW1 Z IH0 Z
    'addict':       {'verb': 0, 'default': 1},     # AH0 D IH1 K T | AE1 D IH2 K T
    'advocate':     {'verb': 1, 'default': 0},     # ...K AH0 T | ...K EY2 T
    'affiliate':    {'verb': 0, 'default': 1},     # ...EY2 T | ...AH0 T
    'aggregate':    {'verb': 2, 'default': 0},     # ...G AH0 T | ...G IH0 T | ...G EY0 T
    'alternate':    {'verb': 1, 'default': 0},     # ...N AH0 T | ...N EY2 T
    'animate':      {'verb': 1, 'default': 0},     # ...M AH0 T | ...M EY2 T
    'appropriate':  {'verb': 1, 'default': 0},     # ...IY0 AH0 T | ...IY0 EY2 T
    'approximate':  {'verb': 1, 'default': 0},     # ...M AH0 T | ...M EY2 T
    'articulate':   {'verb': 0, 'default': 1},     # ...L EY2 T | ...L AH0 T
    'associate':    {'verb': 1, 'default': 0},     # S..AH0 T | S..EY2 T | SH..AH0 T | SH..EY2 T
    'attribute':    {'verb': 1, 'default': 0},     # AE1 T R AH0 B Y UW2 T | AH0 T R IH1 B Y UW2 T
    'buffet':       {'verb': 0, 'default': 1},     # B AH1 F AH0 T (strike) | B AH0 F EY1 (dining)
    'close':        {'verb': 1, 'default': 0},     # K L OW1 S | K L OW1 Z
    'combine':      {'noun': 0, 'default': 1},     # K AA1 M B AY0 N | K AH0 M B AY1 N
    'compact':      {'verb': 1, 'default': 0},     # K AA1 M ... | K AH0 M ...
    'compound':     {'verb': 1, 'default': 0},     # K AA1 M ... | K AH0 M ...
    'compress':     {'verb': 1, 'default': 0},     # K AA1 M ... | K AH0 M ...
    'conduct':      {'verb': 0, 'default': 1},     # K AH0 N D AH1 K T | K AA1 N D AH0 K T
    'confines':     {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'conflict':     {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'conscript':    {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'console':      {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'construct':    {'noun': 1, 'default': 0},     # K AH0 N ... | K AA1 N ...
    'consummate':   {'verb': 1, 'default': 0},     # ...M AH0 T | ...M EY2 T
    'content':      {'adj': 1, 'verb': 1, 'default': 0},  # K AA1 N T EH0 N T | K AH0 N T EH1 N T
    'contest':      {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'contract':     {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'contrast':     {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'converse':     {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'convert':      {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'convict':      {'verb': 1, 'default': 0},     # K AA1 N ... | K AH0 N ...
    'coordinate':   {'verb': 1, 'default': 0},     # ...N AH0 T | ...N EY2 T
    'correlate':    {'noun': 1, 'default': 0},     # ...L EY2 T | ...L AH0 T
    'decrease':     {'noun': 1, 'default': 0},     # D IH0 K R IY1 S | D IY1 K R IY2 S
    'defect':       {'verb': 1, 'default': 0},     # D IY1 F EH0 K T | D IH0 F EH1 K T
    'degenerate':   {'verb': 1, 'default': 0},     # ...ER0 AH0 T | ...ER0 EY2 T
    'delegate':     {'noun': 1, 'default': 0},     # ...G EY2 T | ...G AH0 T
    'deliberate':   {'verb': 1, 'default': 0},     # ...ER0 AH0 T | ...ER0 EY2 T | ...R AH0 T
    'desert':       {'verb': 1, 'default': 0},     # D EH1 Z ER0 T | D IH0 Z ER1 T
    'diffuse':      {'verb': 1, 'default': 0},     # ...UW1 S | ...UW1 Z
    'discharge':    {'noun': 1, 'default': 0},     # D IH0 S CH AA1 R JH | D IH1 S CH AA2 R JH
    'discount':     {'verb': 0, 'default': 1},     # D IH0 S K AW1 N T | D IH1 S K AW0 N T
    'duplicate':    {'verb': 1, 'default': 0},     # ...K AH0 T | ...K EY2 T
    'elaborate':    {'verb': 1, 'default': 0},     # ...B R AH0 T | ...B ER0 EY2 T
    'escort':       {'verb': 0, 'default': 1},     # EH0 S K AO1 R T | EH1 S K AO0 R T
    'estimate':     {'verb': 1, 'default': 0},     # ...M AH0 T | ...M EY2 T
    'excuse':       {'verb': 1, 'default': 0},     # ...UW1 S | ...UW1 Z
    'expatriate':   {'verb': 0, 'default': 1},     # ...IY0 EY2 T | ...IY0 AH0 T
    'exploit':      {'verb': 1, 'default': 0},     # EH1 K S P L OY2 T | EH2 K S P L OY1 T
    'extract':      {'noun': 1, 'default': 0},     # IH0 K S T R AE1 K T | EH1 K S T R AE2 K T
    'frequent':     {'verb': 1, 'default': 0},     # ...W AH0 N T | ...W EH2 N T
    'graduate':     {'verb': 1, 'default': 0},     # ...W AH0 T | ...W EY2 T | ...UW0 W AH0 T | ...UW0 EY2 T
    'impact':       {'verb': 0, 'default': 1},     # IH0 M P AE1 K T | IH1 M P AE0 K T
    'implant':      {'verb': 0, 'default': 1},     # IH0 M P L AE1 N T | IH1 M P L AE2 N T
    'import':       {'verb': 0, 'default': 1},     # IH0 M P AO1 R T | IH1 M P AO0 R T
    'incense':      {'verb': 0, 'default': 1},     # IH0 N S EH1 N S | IH1 N S EH2 N S
    'incline':      {'noun': 1, 'default': 0},     # IH0 N K L AY1 N | IH1 N K L AY0 N
    'increase':     {'noun': 1, 'default': 0},     # IH0 N K R IY1 S | IH1 N K R IY2 S
    'insert':       {'noun': 1, 'default': 0},     # IH0 N S ER1 T | IH1 N S ER2 T
    'insult':       {'noun': 1, 'default': 0},     # IH0 N S AH1 L T | IH1 N S AH2 L T
    'intimate':     {'verb': 1, 'default': 0},     # ...M AH0 T | ...M EY2 T | IH1 N AH0 M AH0 T
    'intrigue':     {'noun': 1, 'default': 0},     # IH0 N T R IY1 G | IH1 N T R IY0 G
    'invalid':      {'adj': 2, 'default': 0},      # IH1 N V AH0 L AH0 D | IH1 N V AH0 L IH0 D | IH0 N V AE1 L AH0 D
    'laminate':     {'verb': 1, 'default': 0},     # ...N AH0 T | ...N EY2 T
    'minute':       {'adj': 1, 'default': 0},      # M IH1 N AH0 T | M AY0 N UW1 T | M AY0 N Y UW1 T
    'misuse':       {'noun': 1, 'default': 0},     # ...UW1 Z | ...UW1 S
    'moderate':     {'verb': 1, 'default': 0},     # ...ER0 AH0 T | ...ER0 EY2 T
    'moped':        {'verb': 0, 'default': 1},     # M OW1 P T | M OW1 P EH0 D
    'object':       {'verb': 1, 'default': 0},     # AA1 B JH EH0 K T | AH0 B JH EH1 K T
    'perfect':      {'verb': 0, 'default': 1},     # P ER0 F EH1 K T | P ER1 F IH2 K T
    'permit':       {'noun': 1, 'default': 0},     # P ER0 M IH1 T | P ER1 M IH2 T
    'pervert':      {'verb': 1, 'default': 0},     # P ER1 V ER0 T | P ER0 V ER1 T
    'postulate':    {'noun': 1, 'default': 0},     # ...L EY2 T | ...L AH0 T
    'predicate':    {'verb': 0, 'default': 1},     # ...K EY2 T | ...K AH0 T
    'present':      {'verb': 1, 'default': 0},     # P R EH1 Z AH0 N T | P R IY0 Z EH1 N T | P ER0 Z EH1 N T
    'produce':      {'noun': 1, 'default': 0},     # P R AH0 D UW1 S | P R OW1 D UW0 S
    'progress':     {'verb': 1, 'default': 0},     # P R AA1 G ... | P R AH0 G ... | P R OW0 G ...
    'project':      {'verb': 1, 'default': 0},     # P R AA1 JH ... | P R AH0 JH ...
    'protest':      {'verb': 1, 'default': 0},     # P R OW1 T EH2 S T | P R AH0 T EH1 S T
    'rebel':        {'verb': 1, 'default': 0},     # R EH1 B AH0 L | R IH0 B EH1 L
    'record':       {'verb': 0, 'default': 1},     # R AH0 K AO1 R D | R EH1 K ER0 D | R IH0 K AO1 R D
    'recount':      {'noun': 1, 'default': 0},     # R IH0 K AW1 N T | R IY2 K AW1 N T
    'refund':       {'noun': 1, 'default': 0},     # R IH0 F AH1 N D | R IY1 F AH2 N D
    'refuse':       {'noun': 1, 'default': 0},     # R AH0 F Y UW1 Z | R EH1 F Y UW2 Z | R IH0 F Y UW1 Z
    'reject':       {'noun': 1, 'default': 0},     # R IH0 JH EH1 K T | R IY1 JH EH0 K T
    'resume':       {'noun': 2, 'default': 0},     # R IH0 Z UW1 M | R IY0 Z UW1 M | R EH1 Z AH0 M EY2
    'separate':     {'verb': 0, 'default': 2},     # ...ER0 EY2 T | ...ER0 IH0 T | ...R AH0 T
    'sow':          {'noun': 0, 'default': 1},     # S AW1 (pig) | S OW1 (plant)
    'subject':      {'verb': 0, 'default': 1},     # S AH0 B JH EH1 K T | S AH1 B JH IH0 K T
    'subordinate':  {'verb': 0, 'default': 1},     # ...N EY2 T | ...N AH0 T
    'supplement':   {'verb': 1, 'default': 0},     # ...M AH0 N T | ...M EH1 N T
    'suspect':      {'verb': 0, 'default': 1},     # S AH0 S P EH1 K T | S AH1 S P EH2 K T
    'syndicate':    {'verb': 1, 'default': 0},     # ...K AH0 T | ...K EY2 T
    'transform':    {'noun': 1, 'default': 0},     # T R AE0 N S F AO1 R M | T R AE1 N S F AO0 R M
    'transport':    {'noun': 1, 'default': 0},     # T R AE0 N S P AO1 R T | T R AE1 N S P AO0 R T
    'upset':        {'noun': 1, 'default': 0},     # AH0 P S EH1 T | AH1 P S EH2 T
    'use':          {'verb': 1, 'default': 0},     # Y UW1 S | Y UW1 Z
    'uses':         {'verb': 2, 'default': 0},     # Y UW1 S AH0 Z | Y UW1 S IH0 Z | Y UW1 Z AH0 Z | Y UW1 Z IH0 Z
    'wind':         {'verb': 0, 'default': 1},     # W AY1 N D | W IH1 N D
    'winds':        {'verb': 1, 'default': 0},     # W IH1 N D Z | W AY1 N D Z

    # --- tense / participle ---
    'aged':         {'noun': 1, 'default': 0},     # EY1 JH D | EY1 JH IH0 D ("the aged")
    'dove':         {'verb': 1, 'default': 0},     # D AH1 V (bird) | D OW1 V (dived)
    'learned':      {'adj': 1, 'default': 0},      # L ER1 N D | L ER1 N IH0 D
    'live':         {'adj': 0, 'adv': 0, 'default': 1},  # L AY1 V | L IH1 V
    'lives':        {'verb': 0, 'default': 1},     # L IH1 V Z | L AY1 V Z
    'read':         {'verb_past': 0, 'default': 1},  # R EH1 D | R IY1 D
    'tear':         {'verb': 0, 'default': 1},     # T EH1 R (rip) | T IH1 R (cry)
    'wound':        {'verb_past': 0, 'default': 1},  # W AW1 N D (wound up) | W UW1 N D (injury)

    # --- proper noun vs. common word ---
    'job':          {'proper': 1, 'default': 0},   # JH AA1 B | JH OW1 B (biblical)
    'nestle':       {'proper': 1, 'default': 0},   # N EH1 S AH0 L | N EH1 S L IY1 (Nestle)
    'polish':       {'proper': 1, 'default': 0},   # P AA1 L IH0 SH | P OW1 L IH0 SH (Poland)
    'ravel':        {'proper': 1, 'default': 0},   # R AE1 V AH0 L | R AH0 V EH1 L (composer)
    'reading':      {'proper': 0, 'default': 1},   # R EH1 D IH0 NG (city) | R IY1 D IH0 NG

    # --- same POS, POS can't decide: most common reading ---
    'august':       {'default': 0},                # AA1 G AH0 S T | AO1 G AH0 S T (both the month)
    'axes':         {'default': 0},                # AE1 K S IH0 Z (ax) | AE1 K S IY0 Z (axis)
    'bass':         {'default': 1},                # B AE1 S (fish) | B EY1 S (music)
    'bow':          {'default': 0},                # B AW1 | B OW1
    'celtic':       {'default': 1},                # S EH1 L T IH0 K (team) | K EH1 L T IH0 K
    'conjugate':    {'default': 1},                # both verb readings
    'document':     {'default': 0},                # both noun readings
    'interchange':  {'default': 0},                # both verb-stressed
    'lead':         {'default': 1},                # L EH1 D (metal) | L IY1 D
    'retard':       {'default': 0},                # both verb-stressed
}


def penn_to_class(tag: str | None) -> str:
    """Collapse a Penn Treebank tag into the coarse class used by HETERONYM_POS_MAP."""
    return _PENN_CLASSES.get(tag, 'other')


def resolve_heteronym_index(word: str, tag: str | None) -> int | None:
    """Index into cmudict.dict()[word] for this word/tag, or None if the word isn't mapped."""
    entry = HETERONYM_POS_MAP.get(word)
    if entry is None:
        return None
    cls = penn_to_class(tag)
    for key in (cls, _CLASS_FALLBACK.get(cls)):
        if key in entry:
            return entry[key]
    return entry['default']
