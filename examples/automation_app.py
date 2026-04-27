"""
Example 2 — Automation Workflow App
ETL-style pipeline: load CSV → validate → transform → export.

Run:
    uiapp run examples/automation_app.py
"""

from __future__ import annotations
import io
import time
from typing import Any

from uiapp import App, ui

app = App(title="Data Pipeline Automation")


# ── Workflow steps ─────────────────────────────────────────────────────────

def _step_load(state, file_bytes: bytes, filename: str) -> None:
    """Parse uploaded CSV bytes into rows."""
    import csv
    reader = csv.DictReader(io.StringIO(file_bytes.decode("utf-8", errors="replace")))
    rows = list(reader)
    state.set("raw_rows", rows)
    state.set("filename", filename)
    state.set("load_ok", True)
    state.set("load_msg", f"Loaded {len(rows)} rows from {filename}.")


def _step_validate(state) -> None:
    """Basic validation: check for empty rows and required columns."""
    rows = state.get("raw_rows", [])
    if not rows:
        state.set("validate_ok", False)
        state.set("validate_msg", "No data found.")
        return
    empty = sum(1 for r in rows if not any(v.strip() for v in r.values()))
    state.set("validate_ok", True)
    state.set(
        "validate_msg",
        f"Validated {len(rows)} rows. {empty} empty row(s) detected.",
    )
    state.set("valid_rows", [r for r in rows if any(v.strip() for v in r.values())])


def _step_transform(state, lowercase: bool = False, trim: bool = True) -> None:
    """Transform: trim whitespace, optionally lowercase all values."""
    rows = state.get("valid_rows", state.get("raw_rows", []))
    result = []
    for row in rows:
        new_row = {}
        for k, v in row.items():
            if trim:
                v = v.strip()
            if lowercase:
                v = v.lower()
            new_row[k.strip()] = v
        result.append(new_row)
    state.set("transformed_rows", result)
    state.set("transform_msg", f"Transformed {len(result)} rows.")


def _step_export(state) -> None:
    """Convert transformed rows to CSV string for download."""
    rows = state.get("transformed_rows", [])
    if not rows:
        state.set("export_csv", "")
        return
    import csv
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    state.set("export_csv", buf.getvalue())
    state.set("export_msg", f"Ready to download {len(rows)} rows.")


# ── Workflows ──────────────────────────────────────────────────────────────

@app.workflow("full_pipeline")
def full_pipeline(params, state) -> None:
    """Run all pipeline steps in sequence."""
    file_bytes = state.get("_uploaded_bytes")
    filename = state.get("_uploaded_name", "data.csv")
    if not file_bytes:
        state.set("pipeline_error", "Please upload a CSV file first.")
        return

    state.set("pipeline_error", None)
    _step_load(state, file_bytes, filename)
    _step_validate(state)
    _step_transform(
        state,
        lowercase=params.get("lowercase", False),
        trim=params.get("trim", True),
    )
    _step_export(state)
    state.set("pipeline_done", True)


# ── Actions ────────────────────────────────────────────────────────────────

@app.action("upload_file")
def upload_file(params, state) -> None:
    """Store uploaded file bytes in state."""
    data = params.get("data")
    name = params.get("name", "upload.csv")
    if data is not None:
        state.set("_uploaded_bytes", data)
        state.set("_uploaded_name", name)
        state.set("pipeline_done", False)
        state.set("pipeline_error", None)


@app.action("reset_pipeline")
def reset_pipeline(params, state) -> None:
    for key in [
        "raw_rows", "valid_rows", "transformed_rows", "export_csv",
        "load_ok", "validate_ok", "pipeline_done", "pipeline_error",
        "_uploaded_bytes", "_uploaded_name",
    ]:
        state.delete(key)


# ── Page ───────────────────────────────────────────────────────────────────

@app.page("/")
def home(state):
    ui.header("⚙️ Data Pipeline Automation")
    ui.text("Upload a CSV, configure transforms, and run the full ETL pipeline.")
    ui.divider()

    # Step 1: Upload
    ui.subheader("1️⃣ Upload CSV")
    uploaded = ui.file_uploader("Choose a CSV file", key="csv_upload", accepted_types=["csv"])
    if uploaded is not None:
        data = uploaded.read()
        ui.button(
            "📥 Load File",
            on_click="upload_file",
            params={"data": data, "name": uploaded.name},
            key="load_btn",
        )
        if state.get("_uploaded_name"):
            ui.success(f"File ready: {state.get('_uploaded_name')}")

    ui.divider()

    # Step 2: Options
    ui.subheader("2️⃣ Transform Options")
    trim = ui.checkbox("Trim whitespace", key="opt_trim", default=True)
    lowercase = ui.checkbox("Lowercase all values", key="opt_lowercase", default=False)

    ui.divider()

    # Step 3: Run
    ui.subheader("3️⃣ Run Pipeline")
    err = state.get("pipeline_error")
    if err:
        ui.error(err)

    ui.button(
        "▶️ Run Full Pipeline",
        on_click="workflow:full_pipeline",
        params={"trim": trim, "lowercase": lowercase},
        key="run_btn",
    )

    ui.divider()

    # Results
    if state.get("pipeline_done"):
        ui.subheader("✅ Pipeline Results")
        with ui.tabs(["Load", "Validate", "Transform", "Export"]) as tab_list:
            with tab_list[0]:
                if state.get("load_ok"):
                    tab_list[0].success(state.get("load_msg", ""))
                    rows = state.get("raw_rows", [])
                    if rows:
                        cols = list(rows[0].keys())
                        tab_list[0].text(f"**Columns:** {', '.join(cols)}")
                        tab_list[0].text(f"**Sample row:** {rows[0]}")

            with tab_list[1]:
                if state.get("validate_ok"):
                    tab_list[1].success(state.get("validate_msg", ""))
                else:
                    tab_list[1].error(state.get("validate_msg", ""))

            with tab_list[2]:
                tab_list[2].info(state.get("transform_msg", ""))
                transformed = state.get("transformed_rows", [])
                if transformed:
                    tab_list[2].text(f"**Sample:** {transformed[0]}")

            with tab_list[3]:
                tab_list[3].info(state.get("export_msg", ""))
                csv_data = state.get("export_csv", "")
                if csv_data:
                    tab_list[3].code(csv_data[:500] + ("…" if len(csv_data) > 500 else ""), language="")

        ui.button("🔄 Reset", on_click="reset_pipeline", key="reset_btn")


if __name__ == "__main__":
    app.run()
