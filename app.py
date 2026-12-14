import ctypes
import gc
import os
import re
import shutil
import preprocess_dialogue
import audit_entity_preservation
import aggregate_word_level_attention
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

# Exact Appendix B regular-expression patterns (case-insensitive, word-boundary)
MEDICAL_PATTERNS = {
    "Administration": r"\b(?:mg|ml|tablet|capsule|bid|tid|qid|daily|qd|po|iv|oral|injection|dose)\b",
    "Numbers": r"\b\d+\b",
    "Conditions": (
        r"\b(?:hypertension|diabetes|fever|cough|pain|nausea|infection|asthma|"
        r"heart|lung|kidney|liver|arthritis|cancer|pneumonia|covid|flu|gall\s*bladder)\b"
    ),
    "Durations": r"\b(?:days|weeks|months|years|hours|minutes)\b",
    "Symptoms": (
        r"\b(?:headache|fatigue|dizziness|shortness of breath|chest pain|"
        r"vomiting|diarrhea|constipation|rash|swelling)\b"
    ),
}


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
            # Release original bfloat16 parameter before allocating int8 buffers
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


# --- PREPROCESSING (Section 3.2) ---
def clean_dialogue(text: str) -> str:
    """Strip newlines, collapse spaces, and normalize all 11 MTS-Dialog speaker tags."""
    cleaned = text.replace("\r\n", " ").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(
        r"\b(?:doctor(?:_2)?|docotr_2|guest_clinician|guest_clinican)\s*:",
        "Doctor:",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:patient|(?:guest|gest)_family(?:_\d+)?)\s*:",
        "Patient:",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned


def split_sentences(text: str) -> list[str]:
    """Segment dialogue into individual sentences across ., !, and ? boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if s.strip()]


# --- ENTITY TRACKING & DIAGNOSTICS (Eq. 3.3.1, Sections 3.3 & 3.4) ---
def extract_entities(text: str) -> dict[str, set[str]]:
    if isinstance(text, list):
        text = " ".join(text)
    normalized_text = text.lower()
    extracted = {}
    for cat, pat in MEDICAL_PATTERNS.items():
        matches = set(re.findall(pat, normalized_text, flags=re.IGNORECASE))
        extracted[cat] = {re.sub(r"gall\s*bladder", "gall bladder", m) for m in matches}
    return extracted


def evaluate_entities(conversation: str, generated_note: str) -> dict:
    r"""
    Compute Equation 3.3.1 Token Preservation Score and bidirectional set differences:
    - Missing (omissions): Entities_conv \ Entities_note
    - Ungrounded (fabrications): Entities_note \ Entities_conv
    """
    conv_ents = extract_entities(conversation)
    note_ents = extract_entities(generated_note)

    conv_set = {(cat, tok) for cat, toks in conv_ents.items() for tok in toks}
    note_set = {(cat, tok) for cat, toks in note_ents.items() for tok in toks}

    preserved_set = conv_set.intersection(note_set)
    preservation_score = len(preserved_set) / len(conv_set) if conv_set else 1.0

    rows = []
    has_omissions = False
    has_ungrounded = False

    for cat in MEDICAL_PATTERNS:
        preserved = sorted(conv_ents[cat].intersection(note_ents[cat]))
        missing = sorted(conv_ents[cat] - note_ents[cat])
        ungrounded = sorted(note_ents[cat] - conv_ents[cat])

        if missing:
            has_omissions = True
        if ungrounded:
            has_ungrounded = True

        if missing and ungrounded:
            status = "⚠️ OMITTED & UNGROUNDED"
        elif missing:
            status = "❌ OMITTED"
        elif ungrounded:
            status = "⚠️ UNGROUNDED"
        else:
            status = "✅ PRESERVED"

        rows.append(
            {
                "Category": cat,
                "Preserved": ", ".join(preserved) if preserved else "—",
                "Missing (Omitted)": ", ".join(missing) if missing else "None",
                "Ungrounded (Added)": ", ".join(ungrounded) if ungrounded else "None",
                "Status": status,
            }
        )

    return {
        "score": preservation_score,
        "meets_target": preservation_score >= PRESERVATION_TARGET,
        "has_omissions": has_omissions,
        "has_ungrounded": has_ungrounded,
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


# --- REAL CROSS-ATTENTION EXTRACTION (Section 3.3 Component 4) ---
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
    Average cross-attention weights across layers and heads for the winning beam,
    slice to the source dialogue tokens, and normalize per generation step.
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

    row_sums = attn_conv.sum(axis=1, keepdims=True)
    attn_norm = np.divide(
        attn_conv, row_sums, out=np.zeros_like(attn_conv), where=row_sums > 0
    )

    avg_weights = attn_norm.mean(axis=0)
    if avg_weights.sum() > 0:
        avg_weights = avg_weights / avg_weights.sum()

    top_tokens = []
    for idx, weight in sorted(
        enumerate(avg_weights.tolist()), key=lambda x: x[1], reverse=True
    ):
        clean = conv_tokens[idx].replace("▁", "").strip()
        if clean and len(clean) > 1 and weight > 0.001:
            top_tokens.append((clean, weight))
        if len(top_tokens) == 8:
            break

    return {
        "matrix": attn_norm,
        "conv_tokens": conv_tokens,
        "gen_tokens": gen_tokens,
        "top_tokens": top_tokens,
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
                cleaned_transcript = clean_dialogue(transcript_input)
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

                if entity_report["has_omissions"] or entity_report["has_ungrounded"]:
                    st.error(
                        "🚨 **Clinician Review Required:** Entity discrepancies detected "
                        "(see Entity Tracking tab)."
                    )
                else:
                    st.success(
                        "✅ **Ready for Sign-off:** All tracked clinical entities preserved "
                        "with no ungrounded additions."
                    )

                tab1, tab2, tab3 = st.tabs(
                    [
                        "Entity Tracking",
                        "Rationales (BioClinicalBERT)",
                        "Cross-Attention Map",
                    ]
                )

                # TAB 1: DETERMINISTIC ENTITY TRACKING (Equation 3.3.1)
                with tab1:
                    m1, m2 = st.columns(2)
                    m1.metric(
                        label="Token Preservation Score (Eq. 3.3.1)",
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

                # TAB 3: REAL CROSS-ATTENTION VISUALIZATION
                with tab3:
                    st.markdown("**2D Cross-Attention Token Alignment Grid**")
                    st.caption(
                        "Averaged across attention heads and layers for beam 0. "
                        "★ marks Appendix B tracked medical entities."
                    )

                    if attn_data is not None:
                        matrix = attn_data["matrix"]
                        conv_tokens = attn_data["conv_tokens"]
                        gen_tokens = attn_data["gen_tokens"]

                        max_gen = min(matrix.shape[0], len(gen_tokens), 40)
                        max_src = min(matrix.shape[1], len(conv_tokens), 55)

                        display_matrix = matrix[:max_gen, :max_src]
                        x_labels = []
                        for tok in conv_tokens[:max_src]:
                            clean = tok.replace("▁", "").strip()
                            x_labels.append(
                                f"★{clean}" if _is_medical_token(clean) else clean
                            )
                        y_labels = [
                            tok.replace("▁", "").strip() for tok in gen_tokens[:max_gen]
                        ]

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
                        plt.xlabel("Source Dialogue Tokens")
                        plt.ylabel("Generated Note Tokens")
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                        if attn_data["top_tokens"]:
                            st.markdown("**Top Attended Source Tokens:**")
                            top_df = pd.DataFrame(
                                [
                                    {"Token": tok, "Relative Weight": f"{w:.2%}"}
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
