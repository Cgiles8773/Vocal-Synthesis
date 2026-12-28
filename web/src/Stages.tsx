import { isWord, type SpeakResponse, type Source, type Word } from "./api";

// Plain names for the Penn Treebank tags the POS tagger gives, shown on hover.
const TAG_NAMES: Record<string, string> = {
  CC: "conjunction", CD: "number", DT: "determiner", EX: "existential there", IN: "preposition",
  JJ: "adjective", JJR: "comparative adjective", JJS: "superlative adjective", MD: "modal verb",
  NN: "noun", NNS: "plural noun", NNP: "proper noun", NNPS: "plural proper noun", PDT: "predeterminer",
  POS: "possessive ending", PRP: "pronoun", PRP$: "possessive pronoun", RB: "adverb",
  RBR: "comparative adverb", RBS: "superlative adverb", RP: "particle", TO: "to", UH: "interjection",
  VB: "verb", VBD: "past tense verb", VBG: "verb ending in -ing", VBN: "past participle",
  VBP: "present tense verb", VBZ: "present tense verb (he/she/it)", WDT: "wh-determiner",
  WP: "wh-pronoun", WP$: "possessive wh-pronoun", WRB: "wh-adverb",
};

const SOURCE_NAMES: Record<Source, string> = {
  cmudict: "From the dictionary",
  heteronym: "From the dictionary, reading picked by the tag",
  letter_to_arpabet: "Guessed from the spelling",
};

export function Stages({ response }: { response: SpeakResponse }) {
  const words = response.words.filter(isWord);
  const sources = new Set(words.map((w) => w.source));
  const sounds = response.segments.filter((s) => s.phoneme !== "").length;
  const pauses = response.segments.length - sounds;

  return (
    <ol className="stages">
      <li>
        <h3>Spell everything out</h3>
        <p>
          Numbers, abbreviations and symbols become the words you'd say for them, so “Dr.” becomes
          “doctor” and “$5” becomes “five dollars”. The text is split into sentences, and punctuation is kept
          for pauses.
        </p>
        <p className="normalized">{response.normalized.join(" ")}</p>
      </li>

      <li>
        <h3>Look up how each word sounds</h3>
        <p>
          A part-of-speech tagger labels each word, then its sounds come from the CMU Pronouncing
          Dictionary, written in ARPAbet. Some words are spelled the same but said differently depending on
          their role, like “refuse” the verb (re-FUSE) and the noun (REF-use), and the tag picks the right one. Words the dictionary
          doesn't have are guessed from their spelling. The tagger and the guesser are both hidden Markov
          models trained for this project.
        </p>
        <div className="gloss">
          {words.map((word, i) => (
            <GlossWord key={i} word={word} />
          ))}
        </div>
        <ul className="legend">
          {(Object.keys(SOURCE_NAMES) as Source[])
            .filter((s) => sources.has(s))
            .map((s) => (
              <li key={s} className={`source-${s}`}>
                {SOURCE_NAMES[s]}
              </li>
            ))}
        </ul>
      </li>

      <li>
        <h3>Plan the timing and the melody</h3>
        <p>
          Each sound gets a length, a pitch and a loudness. Stressed syllables (the digit 1 after a vowel)
          are longer, louder and higher. The pitch drifts down over a sentence and rises at the end of a
          question, and punctuation becomes silence. This one has {sounds} sounds and {pauses}{" "}
          {pauses === 1 ? "pause" : "pauses"}, labelled under the voiceprint.
        </p>
        <p className="arpabet">
          {response.arpabet.map((token, i) => (
            <span key={i} className={token.endsWith("1") ? "stressed" : token === "|" ? "boundary" : undefined}>
              {token}
            </span>
          ))}
        </p>
      </li>

      <li>
        <h3>Make the sound</h3>
        <p>
          Nothing here is recorded. A model of the vocal folds makes a buzz (or a hiss, for sounds like S and
          F), and a chain of filters standing in for the throat and mouth shapes it into each sound. The dark
          horizontal bands in the voiceprint are those resonances, called formants. Watch them glide from one
          sound to the next: those glides are most of how you tell one consonant from another.
        </p>
      </li>
    </ol>
  );
}

function GlossWord({ word }: { word: Word }) {
  return (
    <span className={`gloss-word source-${word.source}`} title={SOURCE_NAMES[word.source]}>
      <span className="gloss-text">{word.word}</span>
      <abbr className="gloss-tag" title={TAG_NAMES[word.tag] ?? word.tag}>
        {word.tag}
      </abbr>
      <span className="gloss-phonemes">
        {word.phonemes.map((p, i) => (
          <span key={i} className={p.endsWith("1") ? "stressed" : undefined}>
            {p}
          </span>
        ))}
      </span>
    </span>
  );
}
