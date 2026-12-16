# Word identity and the word effect

This note defines what the lexicon validation measures as a word effect and
how the two datasets are built. The models are in
[PLAN_word_effect_models.md](PLAN_word_effect_models.md), the results in
[word_effect_main_results.md](word_effect_main_results.md).

## Word identity

**Word.** A word is a lexical entry, studied through its phonological form:
a recurring string of phones, realised with variation. Semantics is not the
focus.

**Operationalisation.** A word type is an orthographic label, and all its
sampled tokens belong to the type. Tokens are not filtered or regrouped by
pronunciation, so a type holds all realisations of the word, variants
included. The orthographic label is a proxy for the lexical entry:

- Homographs are negligible. Labels with clearly different phone strings
  turned out to be pronunciation variants (voicing, schwa or -n deletion,
  reduction, assimilation).
- Homophones cover about 4% of the word types (184 of 4,646 labels share
  their most common phone string with another label), mostly inflectional
  differences (*word/wordt*, *bedoeld/bedoelt*) or forms merged by
  n-deletion (*alle/allen*, *bijdrage/bijdragen*). The most common phone
  string per label is only used to detect them. Homophones are not merged:
  merging them would go against the orthographic label as a proxy for the
  lexical entry.

**Control.** A cross-boundary item is a phone string spanning the boundary
between two adjacent words. Its type is the exact phone string, and the
sample matches the words' phone-count distribution. These strings recur in
speech, but not as lexical units, and they carry the processes of a word
boundary, such as final lengthening, assimilation across the boundary and
resyllabification.

## Word effect

**Definition.** The word effect is how much better the tokens of a word go
together than the tokens of a cross-boundary item: the extra coherence of a
word type over a cross-boundary type in the model's representation, with
the other differences between the two datasets held constant. Coherence is
measured per token, against tokens of the same type from other speakers.

**Word advantage.** The plain difference in a coherence score between words
and cross-boundary items. It can include differences between the datasets
that the word effect holds constant, such as recording type.

**What the effect includes.**

- Pronunciation variation counts against words. A word type holds all
  realisations of the word; a cross-boundary type is phone-identical by
  construction.
- Boundary cues are part of the effect. A word is a unit without an
  internal boundary, and the acoustic realisation of a boundary (final
  lengthening, pauses, assimilation, coarticulation) and the phonotactics
  across the boundary are part of what makes a cross-boundary item not a word.
- HuBERT has no stored lexicon. A positive effect means that word units are
  represented more consistently than recurring strings that cross a word
  boundary.

## Dataset construction

Both datasets come from the same material: CGN AWD, Netherlandic Dutch,
components `a,b,e,f,g,h,i,j,k,l,n,o` (not `c,d,m`), tokens of 100-1500 ms.
Every type has exactly 31 tokens. Full rules and commands are in
[lexicon_validation_pipeline.md](lexicon_validation_pipeline.md).

**Words.**

- A token needs at least two phones, a `within_range` duration flag,
  no timing concern and no overlap with another speaker's speech.
  One-phone words are excluded; any syllable count is allowed.
- Excluded is material that is not a clean word token: unreliable
  segmentation (`!`), star codes, markers, filled pauses, unfinished words,
  labels with capitals (mostly names), words missing a shared phone, and
  words touching unreliable material on either side.
- Types with at least 31 eligible tokens are kept, all of them; 31 tokens
  per type are sampled (seed 0).

**Cross-boundary items.**

- A phone string that crosses exactly one boundary between two consecutive
  words of a phrase. The left or right word cannot be fully in the item:
  at least the first phone of the left word and the last phone of the right
  word must be excluded. Furthermore, the item must contain at least one
  phone from each word.
- Not built across unusable or non-lexical words; names may be
  constituents.
- Every phone needs a `within_range` duration flag and no timing concern;
  the span must not overlap another speaker's speech.
- A pause between the two words is a boundary cue and stays in the item;
  `boundary_gap_ms` records it (0 for words). About 12% of word boundaries
  inside phrases have one (median 101 ms).
- The type is the exact phone string. A type needs 31 occurrences; selected
  occurrences never share a source phone, also across types.

**Matching.** Cross-boundary types follow the phone-count distribution of
the word types (each word type counted by its most common pronunciation),
with the same number of types as the words; the sampler may go down to 90%
of that number only when sampling fails.

**Current selection.** Store release 2026-12-08: 4,646 word types and 4,646
cross-boundary types, 31 tokens each (144,026 tokens per dataset). Types of
8 or more phones: 25.4% of word types, 24.8% of cross-boundary types.

## Properties of the control

- Cross-boundary strings identical to a word form are an edge case: 19
  cross-boundary types (0.4%) equal a sampled word type's most common form,
  28 (0.6%) equal some sampled word token, and 163 (3.5%) occur as a whole
  word somewhere in the store. They are mostly 2-3 phones (*kop*, *taal*,
  *kan*, *rijk*).
- Short cross-boundary strings often occur inside words
  (`frequencies/cross_boundary_string_counts.pkl`): 64% of the occurrences
  of 2-phone and 42% of 3-phone types lie within one word. For short items
  the control is therefore partly a familiar word part, which makes the word
  effect conservative there.
- Frequency counts for cross-boundary strings cover all running speech,
  including stretches the sample excludes.
