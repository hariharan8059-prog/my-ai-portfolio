from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from groq import APIError, Groq


APP_DIR = Path(__file__).resolve().parent
PROMPT_PATH = APP_DIR / "prompts" / "call_review.txt"
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
REQUIRED_COLUMNS = {
    "call_id",
    "agent_id",
    "duration_sec",
    "transcript",
    "resolved",
}
CHECKLIST_ITEMS = ("greeting", "verification", "empathy", "resolution", "closing")
NO_QUOTE = "No supporting quote found."

_CARD_NUMBER_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\w)\+?\d(?:[\d ().-]{7,}\d)(?!\w)")
_DATE_OF_BIRTH_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_REFERENCE_RE = re.compile(
    r"\b(?:ORD|TKT|REF)[-_]?[A-Z0-9]*\d[A-Z0-9]*\b", re.IGNORECASE
)
_LABELED_ADDRESS_RE = re.compile(
    r"\b(?:home\s+address|street\s+address|address)\s*[:=]\s*[^,;\n]+"
    r"(?:,\s*[^;\n]+){0,3}",
    re.IGNORECASE,
)
_STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+(?:[\w.-]+\s+){0,5}"
    r"(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|"
    r"court|ct|way|place|pl|apartment|apt|suite|ste)\b"
    r"(?:[,\s]+(?:apt|suite|unit|#)?\s*[\w-]+)?"
    r"(?:,\s*(?:[A-Z]{2}\s*)?\d{5,6})?",
    re.IGNORECASE,
)
_NAME_CONTEXT_RE = re.compile(
    r"(?i:\b(?:mr\.?|mrs\.?|ms\.?|miss|dear|"
    r"sorry(?:\s+to\s+hear\s+that|\s+about\s+that)?|certainly|of course|"
    r"thank you|thanks|let me check|i see|i can help|i understand|"
    r"i apologise|i apologize|i(?:'m| am)|third-party partner)"
    r"\s*,?\s+)([A-Z][a-z]{1,30}\b)"
)
_CUSTOMER_NAME_RE = re.compile(
    r"(?i:\bCustomer:\s+)([A-Z][a-z]{1,30})(?i:\s+here\b)"
)
_CUSTOMER_INTRO_NAME_RE = re.compile(
    r"(?i:\bCustomer:\s+(?:this is|my name is|i'm|i am)\s+)"
    r"([A-Z][a-z]{1,30})\b"
)


def mask_pii(text: str) -> str:
    """Mask common direct identifiers before display or external processing."""
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    masked = _CARD_NUMBER_RE.sub("[CARD NUMBER]", masked)
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = _DATE_OF_BIRTH_RE.sub("[DATE]", masked)
    masked = _LABELED_ADDRESS_RE.sub("[ADDRESS]", masked)
    masked = _STREET_ADDRESS_RE.sub("[ADDRESS]", masked)
    masked = _REFERENCE_RE.sub("[REFERENCE]", masked)
    masked = _NAME_CONTEXT_RE.sub(lambda match: f"{match.group(0)[:-len(match.group(1))]}[NAME]", masked)
    masked = _CUSTOMER_NAME_RE.sub(
        lambda match: match.group(0)[: match.start(1) - match.start(0)] + "[NAME] here",
        masked,
    )
    masked = _CUSTOMER_INTRO_NAME_RE.sub(
        lambda match: match.group(0)[: match.start(1) - match.start(0)] + "[NAME]",
        masked,
    )
    return masked


def parse_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read and validate a call CSV, raising ValueError with actionable details."""
    if not file_bytes or not file_bytes.strip():
        raise ValueError("The uploaded file is empty. Choose a CSV with call records.")

    try:
        frame = pd.read_csv(io.BytesIO(file_bytes))
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded file has no CSV header or rows.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError("This file could not be read as a valid UTF-8 CSV.") from exc

    frame.columns = [str(column).strip() for column in frame.columns]
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(
            "This CSV is missing required columns: " + ", ".join(missing) + "."
        )
    if frame.empty:
        raise ValueError("The CSV has headers but no call records.")

    for column in ("call_id", "agent_id", "transcript", "resolved"):
        frame[column] = frame[column].astype("string").str.strip()
        invalid = frame[column].isna() | frame[column].eq("")
        if invalid.any():
            lines = ", ".join(str(index + 2) for index in frame.index[invalid][:5])
            raise ValueError(
                f"Column '{column}' has a blank value on CSV row(s): {lines}."
            )

    durations = pd.to_numeric(frame["duration_sec"], errors="coerce")
    invalid_duration = durations.isna() | ~durations.map(
        lambda value: math.isfinite(float(value)) if pd.notna(value) else False
    ) | durations.lt(0)
    if invalid_duration.any():
        lines = ", ".join(str(index + 2) for index in frame.index[invalid_duration][:5])
        raise ValueError(
            f"'duration_sec' must contain finite, non-negative numbers. "
            f"Check CSV row(s): {lines}."
        )
    frame["duration_sec"] = durations.astype(float)

    frame["resolved"] = frame["resolved"].str.casefold()
    invalid_resolution = ~frame["resolved"].isin({"yes", "no"})
    if invalid_resolution.any():
        lines = ", ".join(str(index + 2) for index in frame.index[invalid_resolution][:5])
        raise ValueError(
            f"'resolved' must be Yes or No. Check CSV row(s): {lines}."
        )
    frame["resolved"] = frame["resolved"].str.title()
    return frame


def load_sample_calls() -> pd.DataFrame:
    sample_path = APP_DIR / "data" / "sample_calls.csv"
    try:
        return parse_csv(sample_path.read_bytes())
    except OSError as exc:
        raise ValueError("The bundled sample CSV could not be read.") from exc


def summarize_agents(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate agent-level call counts, average duration, and resolution rate."""
    metrics = frame.assign(is_resolved=frame["resolved"].eq("Yes")).groupby(
        "agent_id", as_index=False
    ).agg(
        calls=("call_id", "count"),
        average_duration_sec=("duration_sec", "mean"),
        resolution_rate=("is_resolved", "mean"),
    )
    return metrics.sort_values("agent_id", kind="stable").reset_index(drop=True)


def filter_calls(
    frame: pd.DataFrame, agent_id: str, resolution: str
) -> pd.DataFrame:
    filtered = frame
    if agent_id != "All agents":
        filtered = filtered.loc[filtered["agent_id"].eq(agent_id)]
    if resolution != "All outcomes":
        filtered = filtered.loc[filtered["resolved"].eq(resolution)]
    return filtered.copy()


def validate_review_response(raw_response: str, transcript: str) -> dict[str, Any]:
    """Validate JSON shape, Yes/No scores, and exact transcript evidence."""
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ValueError("The AI response was not valid JSON. Please retry.") from exc

    if not isinstance(payload, dict):
        raise ValueError("The AI response must be a JSON object. Please retry.")
    summary = payload.get("summary")
    checklist = payload.get("checklist")
    tip = payload.get("coaching_tip")
    if not isinstance(summary, dict) or not isinstance(checklist, dict):
        raise ValueError("The AI response is missing summary or checklist JSON.")
    for key in ("issue", "action", "outcome"):
        if not isinstance(summary.get(key), str) or not summary[key].strip():
            raise ValueError(f"The AI response has an empty summary field: {key}.")
    if not isinstance(tip, str) or not tip.strip():
        raise ValueError("The AI response is missing a coaching tip.")

    for item in CHECKLIST_ITEMS:
        score = checklist.get(item)
        if not isinstance(score, dict) or score.get("score") not in {"Yes", "No"}:
            raise ValueError(
                f"The AI response has an invalid Yes/No score for '{item}'."
            )
        evidence = score.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"The AI response has no evidence for '{item}'.")
        if evidence != NO_QUOTE and evidence not in transcript:
            raise ValueError(
                f"The AI response cited text not found in the transcript "
                f"for '{item}'. Please retry."
            )
        if score["score"] == "Yes" and evidence == NO_QUOTE:
            raise ValueError(
                f"The AI marked '{item}' Yes without a supporting transcript quote."
            )

    return payload


def create_review_prompt(transcript: str) -> str:
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    return prompt_template.replace("{{TRANSCRIPT}}", transcript)


def request_call_review(
    transcript: str,
    api_key: str,
    *,
    model: str = MODEL_NAME,
    client: Any | None = None,
) -> dict[str, Any]:
    safe_transcript = mask_pii(transcript)
    if not safe_transcript.strip():
        raise ValueError("This call has no transcript text to review.")
    groq_client = client or Groq(api_key=api_key)
    completion = groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": create_review_prompt(safe_transcript)}],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    if not completion.choices:
        raise ValueError("The AI returned no results. Please retry.")
    raw_response = completion.choices[0].message.content
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("The AI returned an empty result. Please retry.")
    review = validate_review_response(raw_response, safe_transcript)
    return _mask_review_output(review)


def _mask_review_output(review: dict[str, Any]) -> dict[str, Any]:
    cleaned = {
        "summary": {
            key: mask_pii(value) for key, value in review["summary"].items()
        },
        "checklist": {
            key: {
                "score": item["score"],
                "evidence": mask_pii(item["evidence"]),
            }
            for key, item in review["checklist"].items()
        },
        "coaching_tip": mask_pii(review["coaching_tip"]),
    }
    return cleaned


def get_api_key() -> str:
    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except FileNotFoundError:
        secret = ""
    if secret:
        return str(secret).strip()

    return _get_local_setting("GROQ_API_KEY")


def get_model_name() -> str:
    try:
        secret = st.secrets.get("GROQ_MODEL", "")
    except FileNotFoundError:
        secret = ""
    return str(secret).strip() if secret else (_get_local_setting("GROQ_MODEL") or MODEL_NAME)


def _get_local_setting(name: str) -> str:
    env_value = os.getenv(name, "").strip()
    if env_value:
        return env_value
    env_path = APP_DIR / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == name:
                return value.strip().strip("\"'")
    return ""


def _render_review(review: dict[str, Any]) -> None:
    st.subheader("Call summary")
    summary = review["summary"]
    st.markdown(
        "\n".join(
            [
                f"- **Issue:** {summary['issue']}",
                f"- **Action:** {summary['action']}",
                f"- **Outcome:** {summary['outcome']}",
            ]
        )
    )

    st.subheader("Quality checklist")
    for item in CHECKLIST_ITEMS:
        score = review["checklist"][item]
        st.markdown(f"**{item.title()}: {score['score']}** — “{score['evidence']}”")

    st.subheader("Coaching tip")
    st.write(review["coaching_tip"])


def main() -> None:
    st.set_page_config(
        page_title="Call quality studio",
        page_icon=":material/support_agent:",
        layout="wide",
    )
    model_name = get_model_name()
    st.title("Call quality studio", anchor=False)
    st.caption(
        "Review call operations and generate quote-grounded coaching notes. "
        "Scores are for coaching only, not disciplinary decisions."
    )
    st.warning(
        "Use sample or synthetic data only. Do not upload real personal or "
        "confidential information. Common contact, payment, address, name, and "
        "reference patterns are masked before display and before sending to Groq."
    )

    uploaded_file = st.file_uploader(
        "Upload a call CSV",
        type=["csv"],
        help="Required: call_id, agent_id, duration_sec, transcript, resolved.",
    )
    if uploaded_file is None:
        try:
            calls = load_sample_calls()
        except ValueError as exc:
            st.error(str(exc), title="Sample CSV could not be loaded")
            return
        st.info("Showing the bundled sample CSV. Upload a CSV above to replace it.")
    else:
        try:
            calls = parse_csv(uploaded_file.getvalue())
        except ValueError as exc:
            st.error(str(exc), title="CSV could not be loaded")
            return

    preview = calls.copy()
    preview["transcript"] = preview["transcript"].map(mask_pii)
    st.subheader("CSV preview")
    st.dataframe(
        preview.head(10),
        hide_index=True,
        alt="First ten uploaded call records, with transcript identifiers masked",
    )

    st.subheader("Agent quality dashboard")
    agent_options = ["All agents", *sorted(calls["agent_id"].unique().tolist())]
    filters_left, filters_right = st.columns(2)
    with filters_left:
        selected_agent = st.selectbox("Filter by agent", agent_options)
    with filters_right:
        selected_resolution = st.selectbox(
            "Filter by outcome", ["All outcomes", "Yes", "No"]
        )

    filtered_calls = filter_calls(calls, selected_agent, selected_resolution)
    if filtered_calls.empty:
        st.info("No calls match the selected filters.")
        return

    agent_metrics = summarize_agents(filtered_calls)
    total_calls = int(filtered_calls["call_id"].count())
    average_duration = float(filtered_calls["duration_sec"].mean())
    resolution_rate = float(filtered_calls["resolved"].eq("Yes").mean())
    with st.container(horizontal=True):
        st.metric("Calls in view", f"{total_calls:,}", border=True)
        st.metric("Average duration", f"{average_duration:.0f} sec", border=True)
        st.metric("Resolution rate", f"{resolution_rate:.1%}", border=True)

    st.dataframe(
        agent_metrics.assign(
            average_duration_sec=agent_metrics["average_duration_sec"].round(1),
            resolution_rate=agent_metrics["resolution_rate"].map(
                lambda value: f"{value:.1%}"
            ),
        ),
        column_config={
            "agent_id": "Agent",
            "calls": "Calls",
            "average_duration_sec": "Average duration (sec)",
            "resolution_rate": "Resolution rate",
        },
        hide_index=True,
        alt="Call count, average duration, and resolution rate by agent",
    )
    st.bar_chart(
        agent_metrics.set_index("agent_id")[["resolution_rate"]],
        y="resolution_rate",
        y_label="Resolution rate",
        x_label="Agent",
        color="#5b6df5",
        alt="Resolution rate comparison for agents in the current filter",
    )

    st.subheader("Call detail")
    call_by_id = calls.set_index("call_id", drop=False)
    visible_call_ids = filtered_calls["call_id"].tolist()
    selected_call_id = st.selectbox("Choose a call", visible_call_ids)
    selected_call = call_by_id.loc[selected_call_id]
    safe_transcript = mask_pii(str(selected_call["transcript"]))
    detail_columns = st.columns(3)
    detail_columns[0].metric("Agent", str(selected_call["agent_id"]))
    detail_columns[1].metric("Duration", f"{selected_call['duration_sec']:.0f} sec")
    detail_columns[2].metric("Resolved", str(selected_call["resolved"]))
    with st.expander("Masked transcript", expanded=False):
        st.text(safe_transcript)

    result_key = "review_" + hashlib.sha256(
        safe_transcript.encode("utf-8")
    ).hexdigest()
    if st.button("Generate AI review", type="primary"):
        api_key = get_api_key()
        if not api_key:
            st.error(
                "Groq API key not found. Add GROQ_API_KEY to .env or Streamlit "
                "app Secrets, then retry."
            )
        else:
            try:
                st.session_state[result_key] = request_call_review(
                    safe_transcript, api_key, model=model_name
                )
            except APIError as exc:
                status_code = getattr(exc, "status_code", None)
                status_text = f" (HTTP {status_code})" if status_code else ""
                st.error(
                    f"Groq could not complete this review{status_text}. "
                    "Check the API key, network, and model availability, then retry."
                )
            except ValueError as exc:
                st.error(str(exc), title="AI review could not be used")

    saved_review = st.session_state.get(result_key)
    if saved_review:
        _render_review(saved_review)
        st.caption(
            f"Generated with Groq model `{model_name}`. Treat this as a coaching "
            "aid; verify against the transcript."
        )


if __name__ == "__main__":
    main()
