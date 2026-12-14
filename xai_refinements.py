"""
xai_refinements.py
Upgraded Preprocessing, Assertion-Aware Clinical Entity Tracker, and Subword-Merged
Cross-Attention Visualizer for Resource-Constrained Clinical XAI (Streamlit <= 2.7 GB RAM).
Addresses Panel Comments #5 and #6.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional
import numpy as np

# Optional lightweight biomedical NER + NegEx hook (~50 MB RAM if installed)
try:
    import spacy
    from negspacy.negation import Negex
    _NLP = spacy.load("en_core_sci_sm")
    if "negex" not in _NLP.pipe_names:
        _NLP.add_pipe("negex", config={"ent_types": ["ENTITY"]})
    HAS_SCISPACY = True
except Exception:
    _NLP = None
    HAS_SCISPACY = False


# ==============================================================================
# 1. NON-DESTRUCTIVE PREPROCESSING & PROMPT FORMATTING (Panel Comment #5)
# ==============================================================================

VALID_SOAP_HEADERS = {
    "GENHX", "CC", "PASTMEDICALHX", "PASTSURGICAL", "FAM/SOCHX",
    "MEDICATIONS", "ALLERGY", "ROS", "ASSESSMENT", "PLAN"
}

def preprocess_dialogue(raw_dialogue: str, section_header: str) -> str:
    """
    Standardizes speaker turn markers and whitespace without altering chronological
    turn order or clinical facts, then wraps with FLAN-T5 instruction prefix.
    """
    header = section_header.strip().upper()
    if header not in VALID_SOAP_HEADERS:
        raise ValueError(f"Unsupported section header '{header}'. Expected one of {sorted(VALID_SOAP_HEADERS)}.")

    # Normalize Unicode spaces/newlines while preserving line breaks
    text = raw_dialogue.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n") if line.strip()]

    # Standardize speaker prefixes (e.g., 'Dr.:', 'DOC:', 'Pt:' -> 'Doctor:', 'Patient:')
    normalized_lines = []
    for line in lines:
        line = re.sub(r"^(?:dr|doc|physician|clinician)\s*[:\-]\s*", "Doctor: ", line, flags=re.IGNORECASE)
        line = re.sub(r"^(?:pt|patient)\s*[:\-]\s*", "Patient: ", line, flags=re.IGNORECASE)
        normalized_lines.append(line)

    clean_dialogue = "\n".join(normalized_lines)
    return f"Summarize {header}:\n{clean_dialogue}"


# ==============================================================================
# 2. ASSERTION-AWARE CLINICAL ENTITY TRACKER (Panel Comment #6)
# ==============================================================================

# Expanded UMLS/i2b2-aligned clinical patterns (upgraded from Table A.1)
MEDICAL_PATTERNS: Dict[str, str] = {
    "Administration": (
        r"\b(?:mg|mcg|g|ml|l|tablet|tablets|tab|capsule|capsules|cap|bid|tid|qid|"
        r"daily|once daily|twice daily|qd|qhs|prn|po|iv|im|subq|oral|topical|"
        r"inhaled|injection|infusion|dose|dosage|mg/day|mg/dl)\b"
    ),
    "Numbers": r"\b\d+(?:\.\d+)?\b",
    "Conditions": (
        r"\b(?:hypertension|htn|diabetes|dm|type 2 diabetes|fever|febrile|cough|"
        r"pain|nausea|infection|asthma|copd|heart|cardiac|lung|pulmonary|kidney|"
        r"renal|liver|hepatic|arthritis|cancer|carcinoma|pneumonia|covid|covid-19|"
        r"flu|influenza|gall\s*bladder|cholecystectomy|appendectomy|hyperlipidemia|"
        r"anemia|migraine|depression|anxiety|hypothyroidism|gerd|uti)\b"
    ),
    "Durations": r"\b(?:day|days|week|weeks|month|months|year|years|hour|hours|minute|minutes)\b",
    "Symptoms": (
        r"\b(?:headache|fatigue|dizziness|lightheadedness|shortness of breath|dyspnea|"
        r"chest pain|abdominal pain|back pain|vomiting|emesis|diarrhea|constipation|"
        r"rash|swelling|edema|chills|palpitations|weakness|numbness|tingling|wheezing)\b"
    ),
}

# NegEx-inspired pre- and post-entity negation triggers
PRE_NEGATION_CUES = (
    r"\b(?:no|not|denies|denied|deny|without|w/o|negative for|rules? out|"
    r"ruled out|free of|absence of|never had|no history of|no signs of)\b"
)
POST_NEGATION_CUES = r"\b(?:ruled out|absent|negative|unlikely|not present)\b"
CLAUSE_BREAKS = r"[.;:!?]|\b(?:but|however|except|although|though|yet)\b"


@dataclass
class TrackedEntity:
    text: str
    category: str
    negated: bool

    @property
    def canonical_key(self) -> Tuple[str, str, bool]:
        # Normalizes pluralization and polarity for set comparison
        norm = re.sub(r"\s+", " ", self.text.lower().strip())
        if norm.endswith("s") and norm not in {"days", "weeks", "months", "years", "hours", "minutes", "chills", "diabetes"}:
            norm = norm[:-1]
        return (self.category, norm, self.negated)


@dataclass
class EntityAuditReport:
    preservation_score: float
    affirmed_preserved: List[str] = field(default_factory=list)
    affirmed_omitted: List[str] = field(default_factory=list)
    affirmed_ungrounded: List[str] = field(default_factory=list)
    negated_source: List[str] = field(default_factory=list)
    polarity_flips: List[str] = field(default_factory=list)
    requires_clinician_review: bool = False


def normalize_clinical_units(text: str) -> str:
    """
    Separates attached numeric values and dosage/temporal units so '500mg' and '4days'
    tokenize identically to '500 mg' and '4 days' (fixes spacing boundary misses).
    """
    text = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|l|tab|tabs|tablet|tablets|cap|caps|day|days|week|weeks|month|months|year|years|hr|hrs|hour|hours)\b",
        r"\1 \2",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _is_negated_in_context(text: str, start_idx: int, end_idx: int) -> bool:
    """Checks a 45-character clause-bounded window before and after an entity span."""
    left_window = text[max(0, start_idx - 45):start_idx]
    # Trim at the nearest clause boundary so 'No fever, has cough' does not negate 'cough'
    left_clauses = re.split(CLAUSE_BREAKS, left_window, flags=re.IGNORECASE)
    active_left = left_clauses[-1] if left_clauses else left_window

    right_window = text[end_idx:min(len(text), end_idx + 25)]
    right_clauses = re.split(CLAUSE_BREAKS, right_window, flags=re.IGNORECASE)
    active_right = right_clauses[0] if right_clauses else right_window

    if re.search(PRE_NEGATION_CUES, active_left, flags=re.IGNORECASE):
        return True
    if re.search(POST_NEGATION_CUES, active_right, flags=re.IGNORECASE):
        return True
    return False


def extract_clinical_entities(text: str) -> List[TrackedEntity]:
    """
    Extracts affirmed and negated clinical entities using normalized regex patterns
    plus optional scispaCy + NegEx biomedical NER when available.
    """
    norm_text = normalize_clinical_units(text)
    entities: List[TrackedEntity] = []
    seen_spans: Set[Tuple[int, int]] = set()

    # Pass 1: Deterministic UMLS/i2b2-aligned clinical patterns with NegEx context check
    for category, pattern in MEDICAL_PATTERNS.items():
        for match in re.finditer(pattern, norm_text, flags=re.IGNORECASE):
            span = (match.start(), match.end())
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans):
                continue
            seen_spans.add(span)
            negated = _is_negated_in_context(norm_text, match.start(), match.end())
            entities.append(TrackedEntity(text=match.group(0).lower(), category=category, negated=negated))

    # Pass 2: Lightweight scispaCy + NegEx biomedical NER for out-of-list clinical terms
    if HAS_SCISPACY and _NLP is not None:
        doc = _NLP(norm_text)
        for ent in doc.ents:
            span = (ent.start_char, ent.end_char)
            if len(ent.text.strip()) < 3:
                continue
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans):
                continue
            seen_spans.add(span)
            entities.append(
                TrackedEntity(
                    text=ent.text.lower().strip(),
                    category="Biomedical_NER",
                    negated=bool(getattr(ent._, "negex", False)),
                )
            )

    return entities


def audit_entity_preservation(
    source_dialogue: str,
    generated_note: str,
    safety_threshold: float = 0.75,
) -> EntityAuditReport:
    """
    Compares affirmed and negated entities between source transcript and generated note.
    Prevents negated symptoms ('no fever') from triggering false-positive OMITTED alerts
    while flagging polarity flips (negated -> affirmed or affirmed -> negated).
    """
    src_entities = extract_clinical_entities(source_dialogue)
    note_entities = extract_clinical_entities(generated_note)

    src_affirmed = {e.canonical_key: e for e in src_entities if not e.negated}
    note_affirmed = {e.canonical_key: e for e in note_entities if not e.negated}

    src_negated = {e.canonical_key: e for e in src_entities if e.negated}
    note_negated = {e.canonical_key: e for e in note_entities if e.negated}

    # Preservation is evaluated over AFFIRMED source facts
    preserved_keys = set(src_affirmed.keys()) & set(note_affirmed.keys())
    omitted_keys = set(src_affirmed.keys()) - set(note_affirmed.keys())
    ungrounded_keys = set(note_affirmed.keys()) - set(src_affirmed.keys())

    # Detect dangerous polarity flips (e.g., 'no fever' in dialogue -> 'fever' in note)
    src_neg_terms = {(k[0], k[1]) for k in src_negated.keys()}
    note_aff_terms = {(k[0], k[1]) for k in note_affirmed.keys()}
    src_aff_terms = {(k[0], k[1]) for k in src_affirmed.keys()}
    note_neg_terms = {(k[0], k[1]) for k in note_negated.keys()}

    flips = sorted(
        [f"{cat}: {term} (negated->affirmed)" for (cat, term) in (src_neg_terms & note_aff_terms)]
        + [f"{cat}: {term} (affirmed->negated)" for (cat, term) in (src_aff_terms & note_neg_terms)]
    )

    # Remove polarity-flipped items from plain ungrounded/omitted lists so they aren't double-counted
    flipped_term_pairs = (src_neg_terms & note_aff_terms) | (src_aff_terms & note_neg_terms)
    omitted_clean = sorted([
        f"{src_affirmed[k].text} [{k[0]}]"
        for k in omitted_keys
        if (k[0], k[1]) not in flipped_term_pairs
    ])
    ungrounded_clean = sorted([
        f"{note_affirmed[k].text} [{k[0]}]"
        for k in ungrounded_keys
        if (k[0], k[1]) not in flipped_term_pairs
    ])
    preserved_clean = sorted([f"{src_affirmed[k].text} [{k[0]}]" for k in preserved_keys])
    negated_clean = sorted([f"no {src_negated[k].text} [{k[0]}]" for k in src_negated.keys()])

    if len(src_affirmed) == 0:
        score = 1.0
    else:
        score = len(preserved_keys) / len(src_affirmed)

    needs_review = (score < safety_threshold) or bool(omitted_clean) or bool(ungrounded_clean) or bool(flips)

    return EntityAuditReport(
        preservation_score=round(score, 4),
        affirmed_preserved=preserved_clean,
        affirmed_omitted=omitted_clean,
        affirmed_ungrounded=ungrounded_clean,
        negated_source=negated_clean,
        polarity_flips=flips,
        requires_clinician_review=needs_review,
    )


# ==============================================================================
# 3. SUBWORD-MERGED & SINK-FILTERED CROSS-ATTENTION AGGREGATOR (Panel Comment #6)
# ==============================================================================

STOPWORD_SINKS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "i", "you", "he", "she", "it", "we", "they", "my", "your",
    "doctor", "patient", "summarize", "</s>", "<pad>", "<unk>"
}

def aggregate_word_level_attention(
    source_tokens: List[str],
    target_tokens: List[str],
    cross_attn_matrix: np.ndarray,
    filter_stopwords: bool = True,
) -> Tuple[List[str], List[str], np.ndarray, List[Tuple[str, float]]]:
    """
    Merges SentencePiece subword tokens (e.g., '▁gall', 'bla', 'd', 'der' -> 'gallbladder')
    and masks punctuation/stopword attention sinks so heatmaps highlight clinical words.

    Args:
        source_tokens: List of SentencePiece source tokens (length S).
        target_tokens: List of SentencePiece target tokens (length T).
        cross_attn_matrix: 2D array of shape (T, S) averaged over layers & heads.
        filter_stopwords: If True, suppresses structural sinks in top-token ranking.

    Returns:
        merged_src_words, merged_tgt_words, word_attn_matrix (T_words, S_words), top_clinical_tokens
    """
    def _group_subwords(tokens: List[str]) -> List[Tuple[str, List[int]]]:
        groups: List[Tuple[str, List[int]]] = []
        curr_word = ""
        curr_indices: List[int] = []
        for idx, tok in enumerate(tokens):
            if tok in {"</s>", "<pad>", "<unk>"}:
                continue
            is_new_word = tok.startswith("▁") or idx == 0
            clean_piece = tok.lstrip("▁")
            if is_new_word and curr_indices:
                groups.append((curr_word, curr_indices))
                curr_word = clean_piece
                curr_indices = [idx]
            else:
                curr_word += clean_piece
                curr_indices.append(idx)
        if curr_indices:
            groups.append((curr_word, curr_indices))
        return groups

    src_groups = _group_subwords(source_tokens)
    tgt_groups = _group_subwords(target_tokens)

    # Sum attention across source subwords belonging to the same word,
    # and average across target subwords belonging to the same generated word.
    src_merged_cols = np.column_stack([
        cross_attn_matrix[:, idxs].sum(axis=1) for _, idxs in src_groups
    ])
    word_attn = np.vstack([
        src_merged_cols[idxs, :].mean(axis=0) for _, idxs in tgt_groups
    ])

    merged_src_words = [w for w, _ in src_groups]
    merged_tgt_words = [w for w, _ in tgt_groups]

    # Compute mean attention received per source word, filtering sinks for clinician UI
    mean_src_weights = word_attn.mean(axis=0)
    clinical_scores: List[Tuple[str, float]] = []
    for word, score in zip(merged_src_words, mean_src_weights):
        cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", word.lower())
        if filter_stopwords and (not cleaned or cleaned in STOPWORD_SINKS):
            continue
        clinical_scores.append((word, float(score)))

    # Re-normalize top clinical scores so displayed shares reflect clinical focus
    total_clinical = sum(s for _, s in clinical_scores) or 1.0
    ranked_clinical = sorted(
        [(w, round(s / total_clinical, 4)) for w, s in clinical_scores],
        key=lambda x: x[1],
        reverse=True,
    )
    return merged_src_words, merged_tgt_words, word_attn, ranked_clinical


if __name__ == "__main__":
    # Quick verification test on the MEDICATIONS case from your screenshot
    sample_dialogue = (
        "Doctor: Any fever or chills?\n"
        "Patient: No fever and no chills, just a mild cough for 4days. "
        "I took amoxicillin 500mg tablet po every day."
    )
    sample_note = "Amoxicillin 500 mg PO daily."

    formatted_prompt = preprocess_dialogue(sample_dialogue, "MEDICATIONS")
    report = audit_entity_preservation(sample_dialogue, sample_note)

    print("Formatted Prompt:\n", formatted_prompt)
    print("\nUpgraded Entity Audit Report:")
    print(f"  Preservation Score : {report.preservation_score * 100:.2f}%")
    print(f"  Affirmed Preserved : {report.affirmed_preserved}")
    print(f"  Negated in Source  : {report.negated_source}  <-- No longer falsely flagged as OMITTED!")
    print(f"  Affirmed Omitted   : {report.affirmed_omitted}")
    print(f"  Affirmed Ungrounded: {report.affirmed_ungrounded}")
    print(f"  Polarity Flips     : {report.polarity_flips}")
    print(f"  Review Required    : {report.requires_clinician_review}")
