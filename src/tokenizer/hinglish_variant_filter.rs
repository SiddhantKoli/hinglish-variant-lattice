use super::hinglish_learned_dict::learned_variants;
use super::{Token, TokenFilter, TokenStream, Tokenizer};

/// Budget-constrained Hinglish variant-lattice token filter.
///
/// Roman Hinglish has no single standard spelling: `nahi`, `nahin`, `nhi`
/// and `nai` are the same word. Instead of guessing one canonical spelling,
/// this filter keeps a small weighted lattice of spelling variants per term:
///
/// `V(w) = {(v_1, p_1), ..., (v_B, p_B)}`
///
/// where `B` is the budget: the maximum number of tokens emitted per input
/// term, **including the identity** (`p = 1.0`). Variants are emitted at the
/// same position and offsets as the original token, ordered by descending
/// confidence `p(v|w)`. Tantivy tokens carry no weight, so `p` is used only
/// for ordering and budget truncation here; weighted scoring
/// (`max_v BM25(v, d) * p(v|w)^gamma`) lives in the Python prototype under
/// `hinglish/` in this fork.
///
/// This is original work by Siddhant Koli, built on Tantivy (MIT,
/// quickwit-oss). It is not a claim of first Hinglish search or first
/// normalization; see `hinglish/README.md` for the honest claim, baselines
/// and kill criterion.
///
/// # Example
///
/// ```rust
/// use tantivy::tokenizer::{HinglishVariantFilter, SimpleTokenizer, TextAnalyzer};
///
/// let mut tokenizer = TextAnalyzer::builder(SimpleTokenizer::default())
///     .filter(HinglishVariantFilter::with_budget(2))
///     .build();
/// let mut stream = tokenizer.token_stream("nhi");
/// assert_eq!(stream.next().unwrap().text, "nhi");
/// assert_eq!(stream.next().unwrap().text, "nahi");
/// assert_eq!(stream.next(), None);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HinglishVariantFilter {
    budget: usize,
}

impl Default for HinglishVariantFilter {
    fn default() -> Self {
        Self { budget: 4 }
    }
}

impl HinglishVariantFilter {
    /// Create a filter emitting at most `budget` tokens per term, identity
    /// included. `budget` is clamped to at least 1 (identity only).
    pub fn with_budget(budget: usize) -> Self {
        Self {
            budget: budget.max(1),
        }
    }

    /// Maximum tokens emitted per term, identity included.
    pub fn budget(&self) -> usize {
        self.budget
    }
}

const SHORT_FORMS: &[(&str, &str)] = &[
    ("nhi", "nahi"),
    ("nahin", "nahi"),
    ("nai", "nahi"),
    ("gya", "gaya"),
    ("kyaa", "kya"),
    ("h", "hai"),
    ("bht", "bahut"),
    ("acha", "accha"),
    ("theek", "thik"),
    ("thk", "thik"),
];

const CANON: &[(&str, &str)] = &[
    ("nahin", "nahi"),
    ("nhi", "nahi"),
    ("nai", "nahi"),
    ("acha", "accha"),
    ("barish", "baarish"),
    ("chata", "chhata"),
    ("gana", "gaana"),
    ("gya", "gaya"),
    ("theek", "thik"),
    ("bht", "bahut"),
];

/// Weighted variant lattice `V(w)` including identity `(w, 1.0)` first,
/// capped at `budget` entries total. Mirrors `variant_lattice` in
/// `hinglish/hinglish_search.py`.
pub fn hinglish_variant_lattice(word: &str, budget: usize) -> Vec<(String, f32)> {
    let budget = budget.max(1);
    let w = word.to_lowercase();
    // (variant, confidence, insertion order) for stable tie-breaking.
    let mut cand: Vec<(String, f32, usize)> = Vec::new();
    let add = |cand: &mut Vec<(String, f32, usize)>, v: String, p: f32| {
        if v.is_empty() || v == w {
            return;
        }
        if let Some(existing) = cand.iter_mut().find(|(text, _, _)| *text == v) {
            if p > existing.1 {
                existing.1 = p;
            }
        } else {
            let order = cand.len();
            cand.push((v, p, order));
        }
    };

    for (from, to) in SHORT_FORMS {
        if w == *from {
            add(&mut cand, (*to).to_string(), 0.95);
        }
    }
    // Learned corpus variants (COMI-LINGUA + Aksharantar, p >= 0.85)
    // compete with rule variants for the same budget B.
    for (variant, p) in learned_variants(&w) {
        add(&mut cand, (*variant).to_string(), *p);
    }
    for (from, to) in CANON {
        if w == *from {
            add(&mut cand, (*to).to_string(), 0.9);
        }
    }
    // Vowel length: aa<->a, ee<->i, oo<->u (first occurrence).
    for (a, b, p) in [
        ("aa", "a", 0.8),
        ("a", "aa", 0.55),
        ("ee", "i", 0.75),
        ("i", "ee", 0.45),
        ("oo", "u", 0.7),
        ("u", "oo", 0.4),
    ] {
        if let Some(pos) = w.find(a) {
            add(
                &mut cand,
                format!("{}{}{}", &w[..pos], b, &w[pos + a.len()..]),
                p,
            );
        }
    }
    // h deletion (first h) and h insertion after an initial consonant.
    if let Some(pos) = w.find('h') {
        add(&mut cand, format!("{}{}", &w[..pos], &w[pos + 1..]), 0.65);
    }
    if let Some(first) = w.chars().next() {
        if "bcdfgjkpst".contains(first) && !w[1..].starts_with('h') {
            add(&mut cand, format!("{}h{}", first, &w[1..]), 0.5);
        }
    }
    // Doubled-letter collapse, else expand the first eligible consonant.
    let bytes = w.as_bytes();
    let doubled = (1..bytes.len()).find(|&i| bytes[i] == bytes[i - 1]);
    if let Some(i) = doubled {
        add(&mut cand, format!("{}{}", &w[..i], &w[i + 1..]), 0.7);
    } else if let Some((i, ch)) = w
        .char_indices()
        .find(|(_, ch)| "bcdfglmnprst".contains(*ch))
    {
        add(&mut cand, format!("{}{}{}", &w[..i], ch, &w[i..]), 0.35);
    }
    // z/j, ph/f, v/w, sh/s (first occurrence).
    for (a, b, p) in [
        ("z", "j", 0.6),
        ("j", "z", 0.45),
        ("ph", "f", 0.7),
        ("f", "ph", 0.5),
        ("v", "w", 0.55),
        ("w", "v", 0.55),
        ("sh", "s", 0.6),
    ] {
        if let Some(pos) = w.find(a) {
            add(
                &mut cand,
                format!("{}{}{}", &w[..pos], b, &w[pos + a.len()..]),
                p,
            );
        }
    }
    // Final -n / -a drop.
    if w.ends_with('n') && w.len() > 3 {
        add(&mut cand, w[..w.len() - 1].to_string(), 0.6);
    }
    if w.ends_with('a') && w.len() > 3 {
        add(&mut cand, w[..w.len() - 1].to_string(), 0.35);
    }

    cand.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.2.cmp(&b.2))
    });
    let mut out = vec![(w, 1.0)];
    out.extend(
        cand.into_iter()
            .take(budget - 1)
            .map(|(text, p, _)| (text, p)),
    );
    out
}

impl TokenFilter for HinglishVariantFilter {
    type Tokenizer<T: Tokenizer> = HinglishVariantFilterTokenizer<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> HinglishVariantFilterTokenizer<T> {
        HinglishVariantFilterTokenizer {
            budget: self.budget,
            inner: tokenizer,
            variants: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub struct HinglishVariantFilterTokenizer<T> {
    budget: usize,
    inner: T,
    variants: Vec<Token>,
}

impl<T: Tokenizer> Tokenizer for HinglishVariantFilterTokenizer<T> {
    type TokenStream<'a> = HinglishVariantTokenStream<'a, T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        self.variants.clear();
        HinglishVariantTokenStream {
            budget: self.budget,
            tail: self.inner.token_stream(text),
            variants: &mut self.variants,
        }
    }
}

pub struct HinglishVariantTokenStream<'a, T> {
    budget: usize,
    tail: T,
    variants: &'a mut Vec<Token>,
}

impl<T: TokenStream> TokenStream for HinglishVariantTokenStream<'_, T> {
    fn advance(&mut self) -> bool {
        self.variants.pop();
        if !self.variants.is_empty() {
            return true;
        }
        if !self.tail.advance() {
            return false;
        }
        let token = self.tail.token().clone();
        // Fill in reverse so pop() yields identity first, then variants by
        // descending confidence, all at the original position/offsets.
        for (text, _p) in hinglish_variant_lattice(&token.text, self.budget)
            .into_iter()
            .rev()
        {
            self.variants.push(Token {
                text,
                ..token.clone()
            });
        }
        true
    }

    fn token(&self) -> &Token {
        self.variants.last().unwrap_or_else(|| self.tail.token())
    }

    fn token_mut(&mut self) -> &mut Token {
        self.variants
            .last_mut()
            .unwrap_or_else(|| self.tail.token_mut())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{SimpleTokenizer, TextAnalyzer};

    fn tokens(text: &str, budget: usize) -> Vec<Token> {
        let mut analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(HinglishVariantFilter::with_budget(budget))
            .build();
        let mut stream = analyzer.token_stream(text);
        let mut out = Vec::new();
        stream.process(&mut |token: &Token| out.push(token.clone()));
        out
    }

    #[test]
    fn identity_first_and_short_form_variant() {
        let lattice = hinglish_variant_lattice("nhi", 2);
        assert_eq!(lattice[0], ("nhi".to_string(), 1.0));
        assert_eq!(lattice[1].0, "nahi");
        assert!(lattice[1].1 > 0.9);
    }

    #[test]
    fn budget_one_is_identity_only() {
        assert_eq!(
            hinglish_variant_lattice("nahin", 1),
            vec![("nahin".to_string(), 1.0)]
        );
        assert_eq!(tokens("nhi gaya", 1).len(), 2);
    }

    #[test]
    fn budget_caps_emitted_tokens_per_term() {
        for budget in [1, 2, 4, 8] {
            assert!(hinglish_variant_lattice("baarish", budget).len() <= budget);
            assert!(tokens("baarish", budget).len() <= budget);
        }
    }

    #[test]
    fn vowel_length_variant_found() {
        let variants: Vec<String> = hinglish_variant_lattice("gana", 4)
            .into_iter()
            .map(|(text, _)| text)
            .collect();
        assert!(variants.contains(&"gaana".to_string()), "{variants:?}");
    }

    #[test]
    fn variants_share_position_and_offsets() {
        let toks = tokens("nhi gaya", 2);
        // nhi + nahi share position 0; gaya is position 1.
        assert_eq!(toks[0].text, "nhi");
        assert_eq!(toks[1].text, "nahi");
        assert_eq!(toks[0].position, toks[1].position);
        assert_eq!(toks[0].offset_from, toks[1].offset_from);
        assert_eq!(toks[0].offset_to, toks[1].offset_to);
        assert_eq!(toks[2].position, toks[0].position + 1);
    }

    #[test]
    fn learned_dictionary_variants_present() {
        // Corpus-attested: chahiye -> chaiye/chiye (COMI-LINGUA train).
        let variants: Vec<String> = hinglish_variant_lattice("chahiye", 4)
            .into_iter().map(|(text, _)| text).collect();
        assert!(variants.contains(&"chaiye".to_string()), "{variants:?}");
        assert!(!learned_variants("chahiye").is_empty());
        assert!(learned_variants("zzzzqqqq").is_empty());
    }

    #[test]
    fn learned_dictionary_sorted_for_binary_search() {
        let words: Vec<&str> = super::super::hinglish_learned_dict::LEARNED_VARIANTS
            .iter().map(|(w, _)| *w).collect();
        let mut sorted = words.clone();
        sorted.sort_unstable();
        assert_eq!(words, sorted);
        assert!(words.len() > 6000);
    }

    #[test]
    fn empty_input_emits_nothing() {
        assert!(tokens("", 4).is_empty());
        assert!(tokens("  ", 4).is_empty());
    }
}
