import ctypes
import gc
import os
import re
import shutil
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

# Import upgraded XAI functions from xai_refinements.py (must be in the same repo folder)
from xai_refinements import (
    MEDICAL_PATTERNS,
    aggregate_word_level_attention,
    audit_entity_preservation,
    preprocess_dialogue,
)

# --- PAGE CONFIG ---
st.set_page_config(page_title="Verifiable Clinical Note Assistant", layout="wide")
st.title("🩺 Verifiable Clinical Note Assistant")
st.markdown(
    "**Medical Notes Generation from Doctor-Patient Conversation Using Explainable Artificial Intelligence**"
)

# --- HUGGING FACE MODEL REPOSITORIES ---
GENERATOR_PATH = os.getenv("GENERATOR_PATH", "ChillGuy-25/flan-t5-large-clinical-notes")
RATIONALE_PATH = os.getenv("RATIONALE_PATH", "ChillGuy-25/bioclinicalbert-rationale-extractor")

# --- MANUSCRIPT THRESHOLDS (Chapters 3–4, Appendices B–D) ---
RATIONALE_THRESHOLD = 0.95    # Strict >= 0.95 confidence cutoff (Section 3.3)
PRESERVATION_TARGET = 0.75    # >= 75% clinical preservation target (Section 3.3)


def release_os_memory() -> None:
    """Force Python garbage collection and return freed heap pages to Linux."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class Int8Linear(nn.Module):
    """Pure-PyTorch 8-bit weight-only linear layer that frees source weights immediately."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32)
            linear.weight = None
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q_w = torch.round(w / scale).to(torch.int8)
            del w
        self.register_buffer("q_weight", q_w)
        self.register_buffer("scale", scale.to(torch.bfloat16))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
            linear.bias = None
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.q_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_weight.to(x.dtype) * self.scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def compress_model_int8(model: nn.Module) -> nn.Module:
    """Compress nn.Linear layers in-place to int8 without spiking peak RAM."""
    shared_weight = getattr(getattr(model, "shared", None), "weight", None)
    modules_list = list(model.named_modules())
    for idx, (name, module) in enumerate(modules_list):
        if isinstance(module, nn.Linear):
            if shared_weight is not None and module.weight is shared_weight:
                continue
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, Int8Linear(module))
            if idx % 50 == 0:
                release_os_memory()
    del modules_list
    release_os_memory()
    return model


# --- LOAD MODELS (Low-RAM Footprint for Streamlit Community Cloud) ---
@st.cache_resource(show_spinner=False)
def load_models():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16

    # 1. Primary Generator: FLAN-T5-Large (eager attention required for cross-attention extraction)
    gen_tokenizer = AutoTokenizer.from_pretrained(GENERATOR_PATH)
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(
        GENERATOR_PATH,
        attn_implementation="eager",
        dtype=load_dtype,
        low_cpu_mem_usage=True,
    )
    if device.type == "cpu":
        gen_model = compress_model_int8(gen_model)
    gen_model.to(device)
    gen_model.eval()

    # 2. Rationale Extractor: Fine-tuned BioClinicalBERT
    rat_tokenizer = AutoTokenizer.from_pretrained(RATIONALE_PATH)
    rat_model = AutoModelForSequenceClassification.from_pretrained(
        RATIONALE_PATH,
        dtype=load_dtype,
        low_cpu_mem_usage=True,
    )
    if device.type == "cpu":
        rat_model = compress_model_int8(rat_model)
    rat_model.to(device)
    rat_model.eval()

    # Remove downloaded Hub cache files once weights are resident in RAM
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
    release_os_memory()

    return gen_model, gen_tokenizer, rat_model, rat_tokenizer, device


with st.spinner("Loading FLAN-T5-Large and BioClinicalBERT models..."):
    gen_model, gen_tokenizer, rat_model, rat_tokenizer, device = load_models()


# --- PREPROCESSING (Section 3.2 + Panel Comment #5 Refinement) ---
def clean_dialogue(text: str, section: str = "GENHX") -> str:
    """
    Normalize all 11 MTS-Dialog speaker variants and apply non-destructive turn
    normalization via xai_refinements.preprocess_dialogue while preserving the
    fine-tuned FLAN-T5 prompt wrapper.
    """
    pre_norm = re.sub(
        r"\b(?:doctor(?:_2)?|docotr_2|guest_clinician|guest_clinican)\s*:",
        "Doctor:",
        text,
        flags=re.IGNORECASE,
    )
    pre_norm = re.sub(
        r"\b(?:patient|(?:guest|gest)_family(?:_\d+)?)\s*:",
        "Patient:",
        pre_norm,
        flags=re.IGNORECASE,
    )
    formatted = preprocess_dialogue(pre_norm, section)
    _, _, dialogue_body = formatted.partition("\n")
    return re.sub(r"\s+", " ", dialogue_body).strip()


def split_sentences(text: str) -> list[str]:
    """Segment dialogue into individual sentences across ., !, and ? boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if s.strip()]


# --- ASSERTION-AWARE ENTITY TRACKING (Eq. 3.3.1 + Panel Comment #6 Refinement) ---
def _parse_tagged_items(tagged_list: list[str]) -> dict[str, list[str]]:
    """Group 'token [Category]' strings from EntityAuditReport by category."""
    grouped: dict[str, list[str]] = {cat: [] for cat in MEDICAL_PATTERNS}
    grouped["Biomedical_NER"] = []
    for entry in tagged_list:
        match = re.match(r"^(.*)\s+\[([^\]]+)\]$", entry)
        if match:
            tok, cat = match.group(1).strip(), match.group(2).strip()
            grouped.setdefault(cat, []).append(tok)
    return grouped


def evaluate_entities(conversation: str, generated_note: str) -> dict:
    """
    Run assertion-aware, unit-normalized clinical entity auditing via
    xai_refinements.audit_entity_preservation (eliminates negated symptom false
    positives like 'no fever' and spacing mismatches like '500mg').
    """
    audit = audit_entity_preservation(
        source_dialogue=conversation,
        generated_note=generated_note,
        safety_threshold=PRESERVATION_TARGET,
    )

    preserved_map = _parse_tagged_items(audit.affirmed_preserved)
    omitted_map = _parse_tagged_items(audit.affirmed_omitted)
    ungrounded_map = _parse_tagged_items(audit.affirmed_ungrounded)
    negated_map = _parse_tagged_items(audit.negated_source)

    flip_map: dict[str, list[str]] = {cat: [] for cat in MEDICAL_PATTERNS}
    flip_map["Biomedical_NER"] = []
    for flip in audit.polarity_flips:
        cat, _, detail = flip.partition(":")
        if cat.strip() in flip_map:
            flip_map[cat.strip()].append(detail.strip())

    categories_to_show = list(MEDICAL_PATTERNS.keys())
    if (
        preserved_map["Biomedical_NER"]
        or omitted_map["Biomedical_NER"]
        or ungrounded_map["Biomedical_NER"]
        or negated_map["Biomedical_NER"]
    ):
        categories_to_show.append("Biomedical_NER")

    rows = []
    for cat in categories_to_show:
        pres = preserved_map.get(cat, [])
        miss = omitted_map.get(cat, [])
        ungr = ungrounded_map.get(cat, [])
        neg = negated_map.get(cat, [])
        flips = flip_map.get(cat, [])

        if flips:
            status = "🚨 POLARITY FLIP"
        elif miss and ungr:
            status = "⚠️ OMITTED & UNGROUNDED"
        elif miss:
            status = "❌ OMITTED"
        elif ungr:
            status = "⚠️ UNGROUNDED"
        else:
            status = "✅ PRESERVED"

        rows.append(
            {
                "Category": cat,
                "Preserved": ", ".join(pres) if pres else "—",
                "Missing (Omitted)": ", ".join(miss) if miss else "None",
                "Negated (Excluded)": ", ".join(neg) if neg else "None",
                "Ungrounded / Flips": ", ".join(ungr + flips) if (ungr or flips) else "None",
                "Status": status,
            }
        )

    return {
        "score": audit.preservation_score,
        "meets_target": audit.preservation_score >= PRESERVATION_TARGET,
        "has_omissions": bool(audit.affirmed_omitted),
        "has_ungrounded": bool(audit.affirmed_ungrounded),
        "has_polarity_flips": bool(audit.polarity_flips),
        "requires_review": audit.requires_clinician_review,
        "rows": rows,
    }


def is_degenerate_output(text: str) -> bool:
    """Flag >= 15-token outputs containing any 3-gram repeated >= 5 times (Eq. 3.4.4)."""
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < 15:
        return False
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return any(count >= 5 for count in Counter(trigrams).values())


# --- REAL RATIONALE EXTRACTION (BioClinicalBERT, Section 3.3) ---
def extract_bioclinicalbert_rationales(
    conversation: str, generated_note: str, section: str
) -> tuple[list[dict], list[dict]]:
    """
    Score each sentence using input format:
      'section: {name} text: {text} sentence: {sentence}'
    Returns (high_confidence >= 0.95, all_scored_sentences).
    """
    sentences = split_sentences(conversation)
    all_scored = []

    for sent in sentences:
        formatted = f"section: {section} text: {generated_note} sentence: {sent}"
        with torch.inference_mode():
            inputs = rat_tokenizer(
                formatted,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            logits = rat_model(**inputs).logits.float()
            prob = torch.softmax(logits, dim=1)[0][1].item()

        all_scored.append({"sentence": sent, "confidence": prob})

    all_scored.sort(key=lambda x: x["confidence"], reverse=True)
    high_conf = [item for item in all_scored if item["confidence"] >= RATIONALE_THRESHOLD]
    return high_conf, all_scored


# --- REAL CROSS-ATTENTION EXTRACTION (Subword-Merged & Sink-Filtered) ---
def _is_medical_token(clean_tok: str) -> bool:
    if not clean_tok:
        return False
    return any(
        re.search(pat, clean_tok, flags=re.IGNORECASE)
        for pat in MEDICAL_PATTERNS.values()
    )


def extract_cross_attention(
    inputs: dict,
    outputs,
    tokenizer,
    prefix: str,
    suffix: str,
) -> dict | None:
    """
    Average cross-attention weights across layers and heads for beam 0, slice to
    dialogue tokens, merge SentencePiece subwords, and filter stopword sinks via
    xai_refinements.aggregate_word_level_attention.
    """
    all_step_attentions = []
    for step_attentions in (outputs.cross_attentions or ()):
        if not step_attentions:
            continue
        stacked = torch.stack(step_attentions)  # (layers, batch*beams, heads, 1, src_len)
        beam0_avg = stacked[:, 0, :, 0, :].float().mean(dim=(0, 1))
        all_step_attentions.append(beam0_avg)

    if not all_step_attentions:
        return None

    attn_matrix = torch.stack(all_step_attentions).cpu().numpy()  # (gen_len, src_len)
    input_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    gen_tokens = tokenizer.convert_ids_to_tokens(
        outputs.sequences[0], skip_special_tokens=True
    )

    prefix_len = len(tokenizer.tokenize(prefix))
    suffix_len = len(tokenizer.tokenize(suffix))
    eos_offset = 1 if input_tokens and input_tokens[-1] == "</s>" else 0
    end_idx = len(input_tokens) - suffix_len - eos_offset

    if 0 <= prefix_len < end_idx <= len(input_tokens):
        conv_tokens = input_tokens[prefix_len:end_idx]
        attn_conv = attn_matrix[:, prefix_len:end_idx]
    else:
        conv_tokens = input_tokens
        attn_conv = attn_matrix

    # Align matrix dimensions cleanly with non-special token lists
    aligned_gen_len = min(attn_conv.shape[0], len(gen_tokens))
    aligned_src_len = min(attn_conv.shape[1], len(conv_tokens))
    attn_conv = attn_conv[:aligned_gen_len, :aligned_src_len]
    conv_tokens = conv_tokens[:aligned_src_len]
    gen_tokens = gen_tokens[:aligned_gen_len]

    row_sums = attn_conv.sum(axis=1, keepdims=True)
    attn_norm = np.divide(
        attn_conv, row_sums, out=np.zeros_like(attn_conv), where=row_sums > 0
    )

    # Merge subword fragments (e.g., gall/bla/d/der -> gallbladder) & rank clinical words
    merged_src_words, merged_tgt_words, word_attn, ranked_clinical = (
        aggregate_word_level_attention(
            source_tokens=conv_tokens,
            target_tokens=gen_tokens,
            cross_attn_matrix=attn_norm,
            filter_stopwords=True,
        )
    )

    # Re-normalize merged word rows so each generated word row sums to 1.0
    word_row_sums = word_attn.sum(axis=1, keepdims=True)
    word_attn_norm = np.divide(
        word_attn, word_row_sums, out=np.zeros_like(word_attn), where=word_row_sums > 0
    )

    return {
        "matrix": word_attn_norm,
        "conv_tokens": merged_src_words,
        "gen_tokens": merged_tgt_words,
        "top_tokens": ranked_clinical[:8],
    }


@st.cache_data(max_entries=10, show_spinner=False)
def run_clinical_xai_pipeline(cleaned_transcript: str, section: str) -> dict:
    """Run generation + all three XAI tracks and release temporary tensors."""
    prefix = (
        f"Generate the {section} section of a clinical note from this "
        f"doctor-patient conversation.\n\nConversation: "
    )
    suffix = f"\n\n{section}:"
    prompt = f"{prefix}{cleaned_transcript}{suffix}"

    inputs = gen_tokenizer(
        prompt, return_tensors="pt", max_length=512, truncation=True
    ).to(device)

    with torch.inference_mode():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            no_repeat_ngram_size=3,
            do_sample=False,
            output_attentions=True,
            return_dict_in_generate=True,
        )

    generated_note = gen_tokenizer.decode(
        outputs.sequences[0], skip_special_tokens=True
    ).strip()

    attn_data = extract_cross_attention(
        inputs, outputs, gen_tokenizer, prefix, suffix
    )

    del outputs, inputs
    release_os_memory()

    entity_report = evaluate_entities(cleaned_transcript, generated_note)
    high_conf_rationales, all_scored_sentences = extract_bioclinicalbert_rationales(
        cleaned_transcript, generated_note, section
    )
    release_os_memory()

    return {
        "generated_note": generated_note,
        "is_degenerate": is_degenerate_output(generated_note),
        "entity_report": entity_report,
        "high_conf_rationales": high_conf_rationales,
        "all_scored_sentences": all_scored_sentences,
        "attn_data": attn_data,
    }


# --- UI LAYOUT ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Doctor-Patient Conversation Input")

    section = st.selectbox(
        "Select SOAP Section to Generate:",
        [
            "GENHX",
            "CC",
            "PASTMEDICALHX",
            "PASTSURGICAL",
            "FAM/SOCHX",
            "MEDICATIONS",
            "ALLERGY",
            "ASSESSMENT",
            "PLAN",
        ],
    )

    default_text = """Doctor: How old are you? 
Patient: I am 45. 
Doctor: What brings you in today? 
Patient: I have severe abdominal pain. 
Doctor: Have you had any surgeries in the past? 
Patient: Yes, I had my gallbladder removed 3 years ago. 
Doctor: Okay, and are you taking any medications? 
Patient: Just 500 mg of Metformin for my diabetes."""

    transcript_input = st.text_area("Edit or Paste Transcript Here:", default_text, height=250)

    generate_btn = st.button(
        "🚀 Generate & Explain Note", type="primary", use_container_width=True
    )

with col2:
    st.subheader(f"2. Generated {section} Note")

    if generate_btn:
        if not transcript_input.strip():
            st.warning("Please enter a conversation transcript.")
        else:
            with st.spinner("Generating SOAP note and computing Explanation Map..."):
                cleaned_transcript = clean_dialogue(transcript_input, section)
                result = run_clinical_xai_pipeline(cleaned_transcript, section)

                generated_note = result["generated_note"]
                entity_report = result["entity_report"]
                high_conf_rationales = result["high_conf_rationales"]
                all_scored_sentences = result["all_scored_sentences"]
                attn_data = result["attn_data"]

                # Display Generated Note
                st.info(generated_note)

                if result["is_degenerate"]:
                    st.warning("⚠️ Degenerate repetition pattern detected in output.")

                # --- XAI DASHBOARD ---
                st.markdown("### 🔍 Explainability (XAI) Dashboard")

                if entity_report["requires_review"]:
                    st.error(
                        "🚨 **Clinician Review Required:** Entity discrepancies or polarity flips detected "
                        "(see Entity Tracking tab)."
                    )
                else:
                    st.success(
                        "✅ **Ready for Sign-off:** All affirmed clinical entities preserved "
                        "with no ungrounded additions."
                    )

                tab1, tab2, tab3 = st.tabs(
                    [
                        "Entity Tracking",
                        "Rationales (BioClinicalBERT)",
                        "Cross-Attention Map",
                    ]
                )

                # TAB 1: ASSERTION-AWARE ENTITY TRACKING (Equation 3.3.1)
                with tab1:
                    m1, m2 = st.columns(2)
                    m1.metric(
                        label="Affirmed Entity Preservation (Eq. 3.3.1)",
                        value=f"{entity_report['score']:.1%}",
                        delta="Meets ≥75% Target"
                        if entity_report["meets_target"]
                        else "Below 75% Target",
                        delta_color="normal"
                        if entity_report["meets_target"]
                        else "inverse",
                    )
                    m2.metric(
                        label="High-Confidence Rationales (≥0.95)",
                        value=f"{len(high_conf_rationales)} / {len(all_scored_sentences)} sentences",
                    )

                    df = pd.DataFrame(entity_report["rows"])
                    st.dataframe(df, use_container_width=True, hide_index=True)

                # TAB 2: BIOCLINICALBERT SENTENCE RATIONALES (>= 0.95)
                with tab2:
                    st.markdown(
                        f"**High-Confidence Rationales (Threshold ≥ {RATIONALE_THRESHOLD:.2f})**"
                    )
                    st.caption(
                        "Source dialogue sentences scored by BioClinicalBERT against the "
                        "generated SOAP section."
                    )

                    note_words = {
                        w
                        for w in re.findall(r"\b\w+\b", generated_note.lower())
                        if len(w) > 3
                    }

                    if high_conf_rationales:
                        for item in high_conf_rationales:
                            highlighted = item["sentence"]
                            for word in note_words:
                                highlighted = re.sub(
                                    rf"\b({re.escape(word)})\b",
                                    r'<mark style="background-color: #ffeb3b; padding: 2px; border-radius: 3px;">\1</mark>',
                                    highlighted,
                                    flags=re.IGNORECASE,
                                )
                            st.markdown(
                                f"""
                                <div style="background-color: #f0f2f6; padding: 12px; margin-bottom: 8px; border-left: 4px solid #2e7d32; border-radius: 4px; font-family: monospace; font-size: 15px;">
                                    <strong>[{item['confidence']:.2%}]</strong> {highlighted}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    else:
                        st.warning(
                            "No dialogue sentences cleared the strict ≥ 0.95 confidence cutoff "
                            "for this section."
                        )

                    with st.expander("View all BioClinicalBERT sentence probabilities"):
                        scores_df = pd.DataFrame(all_scored_sentences)
                        scores_df["confidence"] = scores_df["confidence"].map(
                            lambda p: f"{p:.2%}"
                        )
                        st.dataframe(scores_df, use_container_width=True, hide_index=True)

                # TAB 3: WORD-MERGED CROSS-ATTENTION VISUALIZATION
                with tab3:
                    st.markdown("**2D Cross-Attention Word Alignment Grid**")
                    st.caption(
                        "Subword pieces merged into whole words across layers and heads (beam 0). "
                        "★ marks tracked medical entities."
                    )

                    if attn_data is not None:
                        matrix = attn_data["matrix"]
                        conv_tokens = attn_data["conv_tokens"]
                        gen_tokens = attn_data["gen_tokens"]

                        max_gen = min(matrix.shape[0], len(gen_tokens), 40)
                        max_src = min(matrix.shape[1], len(conv_tokens), 55)

                        display_matrix = matrix[:max_gen, :max_src]
                        x_labels = [
                            f"★{tok}" if _is_medical_token(tok) else tok
                            for tok in conv_tokens[:max_src]
                        ]
                        y_labels = gen_tokens[:max_gen]

                        fig, ax = plt.subplots(figsize=(12, 5))
                        sns.heatmap(
                            display_matrix,
                            xticklabels=x_labels,
                            yticklabels=y_labels,
                            cmap="Reds",
                            cbar_kws={"label": "Normalized Attention Weight"},
                            ax=ax,
                        )
                        plt.xticks(rotation=60, ha="right", fontsize=8)
                        plt.yticks(rotation=0, fontsize=8)
                        plt.xlabel("Source Dialogue Words (Subwords Merged)")
                        plt.ylabel("Generated Note Words")
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                        if attn_data["top_tokens"]:
                            st.markdown("**Top Attended Clinical Source Words (Stopword Sinks Filtered):**")
                            top_df = pd.DataFrame(
                                [
                                    {"Word": tok, "Clinical Attention Share": f"{w:.2%}"}
                                    for tok, w in attn_data["top_tokens"]
                                ]
                            )
                            st.dataframe(top_df, use_container_width=True, hide_index=True)
                    else:
                        st.error(
                            "Cross-attention tensors were unavailable. Verify `attn_implementation='eager'`."
                        )

    else:
        st.info(
            f"👈 Select a section, paste a conversation on the left, and click 'Generate' "
            f"to see the {section} note and XAI analysis."
        )
