# UIApp

A **FastAPI-like framework** for building interactive Python web UIs — without ever importing Streamlit directly.

```python
from uiapp import App, ui

app = App(title="Hello World")

@app.page("/")
def home(state):
    name = ui.input("Your name", key="name")
    ui.button("Greet", on_click="greet", params={"name": name})
    ui.text(state.get("message", ""))

@app.action("greet")
def greet(params, state):
    state.set("message", f"Hello, {params['name']}!")

app.run()
```

```bash
uiapp run hello.py
```

---

## Table of Contents

1. [Why UIApp?](#why-uiapp)
2. [Install](#install)
3. [Mental Model](#mental-model)
4. [Architecture](#architecture)
5. [Render Cycle](#render-cycle)
6. [Example 1 — Hello World](#example-1--hello-world)
7. [Example 2 — Counter](#example-2--counter)
8. [Example 3 — Multi-step Workflow](#example-3--multi-step-workflow)
9. [Example 4 — Multi-page App](#example-4--multi-page-app)
10. [State Management](#state-management)
11. [Actions vs Workflows](#actions-vs-workflows)
12. [Layout System](#layout-system)
13. [UI Reference](#ui-reference)
14. [Custom Widgets](#custom-widgets)
15. [CLI](#cli)
16. [Custom Renderers](#custom-renderers)
17. [Full Examples](#full-examples)

---

## Why UIApp?

Streamlit is powerful but has a steep learning curve around reruns, session state, and callback wiring. UIApp wraps it with a clear **separation of concerns**:

| Concern | In Streamlit | In UIApp |
|---------|-------------|---------|
| Render UI | Write `st.*` calls directly | Write `ui.*` calls in `@app.page` |
| Handle clicks | `if st.button(...)` inline | `@app.action("name")` function |
| Multi-step logic | Manage flags manually | `@app.workflow("name")` function |
| State | `st.session_state["key"]` | `state.get("key")` / `state.set("key", val)` |
| Rerun | Call `st.rerun()` manually | Automatic after every action |
| Change renderer | Rewrite everything | Pass `renderer=MyRenderer()` to `App()` |

Your business logic **never imports Streamlit**. Swap the renderer without touching a single page function.

---

## Install

```bash
pip install uiapp

# With computer vision support (OpenCV, NumPy, Pillow)
pip install "uiapp[cv]"
```

Requires Python 3.10+.

---

## Mental Model

Before writing any code, understand these four building blocks:

```
┌────────────────────────────────────────────────────────────────┐
│  @app.page("/")                                                │
│  def home(state):          ← Renders HTML on every rerun      │
│      ...                     Reads from state, draws widgets   │
├────────────────────────────────────────────────────────────────┤
│  @app.action("name")                                           │
│  def my_action(params, state):  ← Runs when a button is       │
│      state.set("key", val)        clicked; writes to state     │
├────────────────────────────────────────────────────────────────┤
│  @app.workflow("name")                                         │
│  def my_workflow(params, state): ← Same as action, but for    │
│      step1(state)                  multi-step pipelines        │
│      step2(state)                  Triggered with              │
│      step3(state)                  on_click="workflow:name"    │
├────────────────────────────────────────────────────────────────┤
│  state                                                         │
│  state.get("key")          ← Single source of truth           │
│  state.set("key", value)     Persists across reruns           │
│                              Pages read it; actions write it   │
└────────────────────────────────────────────────────────────────┘
```

**Rule of thumb:**
- **Page** = "what does the screen look like right now?"
- **Action** = "what happens when the user does something?"
- **State** = "what do I remember between renders?"

---

## Architecture

```
  Your Code
  ─────────────────────────────────────────────────────────
  @app.page    @app.action    @app.workflow    @app.widget
       │              │               │               │
       └──────────────┴───────────────┴───────────────┘
                              │
                        ┌─────▼──────┐
                        │  Registry  │  Stores all handlers by name
                        └─────┬──────┘
                              │
              ┌───────────────┼────────────────┐
              │               │                │
        ┌─────▼──────┐  ┌────▼─────┐  ┌───────▼────────┐
        │  EventBus  │  │  State   │  │ WorkflowEngine │
        │            │  │          │  │                │
        │ Collects   │  │ Persists │  │ Runs workflow  │
        │ button     │  │ across   │  │ steps in       │
        │ click evts │  │ reruns   │  │ sequence       │
        └─────┬──────┘  └──────────┘  └────────────────┘
              │
        ┌─────▼──────┐
        │   Engine   │  Drains EventBus, dispatches to Registry
        └─────┬──────┘
              │
        ┌─────▼──────────────────────┐
        │  Renderer (abstraction)    │
        │                            │
        │  StreamlitRenderer  ←─ default
        │  GradioRenderer     ←─ custom
        │  TestRenderer       ←─ testing
        └────────────────────────────┘
```

---

## Render Cycle

This is what happens on **every user interaction** (button click, input change):

```
  ┌─────────────────────────────────────────────────────────┐
  │ 1. RENDER                                               │
  │    page_fn(state) runs                                  │
  │    • Draws widgets via ui.*                             │
  │    • Reads values from state                            │
  │    • Button click emits Event("action_name", params)    │
  │      into EventBus                                      │
  └────────────────────┬────────────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────────────┐
  │ 2. PROCESS EVENTS                                       │
  │    engine.process_pending() drains the EventBus         │
  │    For each event:                                      │
  │      if event.name starts with "workflow:" →            │
  │          run registered workflow function               │
  │      else →                                             │
  │          run registered action function                 │
  │    Handler receives (params, state) and writes state    │
  └────────────────────┬────────────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────────────┐
  │ 3. RERUN                                                │
  │    If any events were processed → st.rerun()            │
  │    Page re-renders with updated state values            │
  │    Loop back to step 1                                  │
  └─────────────────────────────────────────────────────────┘
```

**Key insight:** Your page function is a pure renderer — it only reads state. Your action functions are pure state mutators — they only write state. The framework wires them together automatically.

---

## Example 1 — Hello World

The simplest possible app: one input, one button, one output.

```python
# hello.py
from uiapp import App, ui

app = App(title="Hello World")

@app.page("/")
def home(state):
    # Render phase: draw widgets and read their current values
    name = ui.input("Your name", key="name")
    ui.button("Say Hello", on_click="greet", params={"name": name})

    # Read result from state (written by action below)
    message = state.get("message")
    if message:
        ui.success(message)

@app.action("greet")
def greet(params, state):
    # Action phase: receive params, update state
    state.set("message", f"Hello, {params['name']}!")

app.run()
```

```bash
uiapp run hello.py
```

**What happens when user types "Alice" and clicks "Say Hello":**

```
  User types "Alice"  →  name = "Alice"  (widget value)
  User clicks button  →  Event("greet", {"name": "Alice"}) queued
  engine.process()    →  greet({"name": "Alice"}, state) called
  greet writes state  →  state["message"] = "Hello, Alice!"
  st.rerun()          →  page re-renders
  ui.success(...)     →  green banner "Hello, Alice!" shown
```

---

## Example 2 — Counter

Shows how state persists across clicks.

```python
# counter.py
from uiapp import App, ui

app = App(title="Counter")

@app.page("/")
def home(state):
    count = state.get("count", 0)          # read (default 0)
    ui.header(f"Count: {count}")

    with ui.row([1, 1, 1]) as cols:
        with cols[0]._col_ctx:
            cols[0].button("-1", on_click="decrement", key="dec")
        with cols[1]._col_ctx:
            cols[1].button("Reset", on_click="reset", key="rst")
        with cols[2]._col_ctx:
            cols[2].button("+1", on_click="increment", key="inc")

@app.action("increment")
def increment(params, state):
    state.set("count", state.get("count", 0) + 1)

@app.action("decrement")
def decrement(params, state):
    state.set("count", state.get("count", 0) - 1)

@app.action("reset")
def reset(params, state):
    state.set("count", 0)

app.run()
```

**State flow diagram:**

```
  Initial state: {}

  Click "+1":
    increment() → state["count"] = 0 + 1 = 1 → rerun → shows "Count: 1"

  Click "+1" again:
    increment() → state["count"] = 1 + 1 = 2 → rerun → shows "Count: 2"

  Click "Reset":
    reset()     → state["count"] = 0         → rerun → shows "Count: 0"
```

---

## Example 3 — Multi-step Workflow

A workflow is a sequence of steps that all run in one click. Great for pipelines.

```python
# pipeline.py
from uiapp import App, ui
import time

app = App(title="Data Pipeline")

@app.workflow("process")
def process(params, state):
    source = params["source"]

    # Step 1: fetch
    state.set("status", "Fetching data...")
    data = fetch_data(source)          # your function
    state.set("raw", data)

    # Step 2: validate
    state.set("status", "Validating...")
    errors = validate(data)            # your function
    state.set("errors", errors)

    # Step 3: transform
    state.set("status", "Transforming...")
    result = transform(data)           # your function
    state.set("result", result)

    state.set("status", "Done!")
    state.set("done", True)

@app.page("/")
def home(state):
    ui.header("Data Pipeline")

    source = ui.input("Data source URL", key="source")
    ui.button(
        "Run Pipeline",
        on_click="workflow:process",      # note the "workflow:" prefix
        params={"source": source},
    )

    status = state.get("status")
    if status:
        ui.info(status)

    if state.get("done"):
        ui.success("Pipeline complete!")
        ui.text(f"Result: {state.get('result')}")

app.run()
```

**Execution flow:**

```
  User clicks "Run Pipeline"
          │
          ▼
  Event("workflow:process", {"source": "..."}) queued
          │
          ▼
  WorkflowEngine.run("process", params, state)
          │
          ├── Step 1: fetch  → state["raw"] = ...
          ├── Step 2: validate → state["errors"] = ...
          ├── Step 3: transform → state["result"] = ...
          └── state["done"] = True
          │
          ▼
  st.rerun() → page shows "Pipeline complete!"
```

> Use `ui.spinner()` inside the workflow to show a loading indicator while heavy steps run.

---

## Example 4 — Multi-page App

Register multiple pages; UIApp adds sidebar navigation automatically.

```python
# multi.py
from uiapp import App, ui

app = App(title="My App")

@app.page("/")
def home(state):
    ui.header("Home")
    ui.text("Welcome! Use the sidebar to navigate.")

@app.page("/settings")
def settings(state):
    ui.header("Settings")
    theme = ui.selectbox("Theme", key="theme", options=["Light", "Dark", "Auto"])
    ui.button("Save", on_click="save_settings", params={"theme": theme})
    if state.get("saved"):
        ui.success("Settings saved!")

@app.page("/about")
def about(state):
    ui.header("About")
    ui.text("Version 0.1.0 — Built with UIApp")

@app.action("save_settings")
def save_settings(params, state):
    state.set("theme", params["theme"])
    state.set("saved", True)

app.run_multipage()    # <-- instead of app.run()
```

```bash
uiapp run multi.py
```

The sidebar is generated automatically from all registered `@app.page` paths.

---

## State Management

State is the **single source of truth** — the only thing that survives a page rerun.

```
  ┌──────────────────────────────────────────────────────┐
  │                      State                           │
  │                                                      │
  │  { "count": 3, "user": "Alice", "data": [...] }     │
  │                                                      │
  │  Backed by st.session_state — survives reruns        │
  │  Scoped to the current browser tab/session           │
  └──────────┬───────────────────────┬───────────────────┘
             │ read                  │ write
        page functions          action functions
        (ui.* render calls)     (state.set / state.update)
```

### API

```python
# In any action or workflow:
state.get("key")                  # read; returns None if missing
state.get("key", default=0)       # read with fallback
state.set("key", value)           # write one key
state.update({"a": 1, "b": 2})    # write multiple keys at once
state.delete("key")               # remove a key
state.clear()                     # wipe everything
state.snapshot()                  # returns a plain dict copy
```

### Patterns

```python
# Accumulate a list
posts = state.get("posts", [])
posts.append(new_post)
state.set("posts", posts)

# Toggle a boolean
state.set("open", not state.get("open", False))

# Reset a form after submit
state.delete("form_name")
state.delete("form_email")
```

---

## Actions vs Workflows

```
  Action                          Workflow
  ──────────────────────────      ──────────────────────────
  @app.action("name")             @app.workflow("name")
  def fn(params, state): ...      def fn(params, state): ...

  Triggered by:                   Triggered by:
    on_click="name"                 on_click="workflow:name"

  Use for:                        Use for:
    Single state mutations          Multi-step pipelines
    Likes, posts, toggles           ETL, ML inference chains
    Form submissions                Any sequence of steps
```

Both receive the same `(params, state)` arguments. The only difference is how they're triggered and mentally categorized.

---

## Layout System

### Columns — `ui.row(weights)`

```python
with ui.row([2, 1]) as cols:     # weights = relative column widths
    with cols[0]._col_ctx:
        cols[0].text("Two-thirds wide")
        cols[0].button("Left action", on_click="left")
    with cols[1]._col_ctx:
        cols[1].text("One-third wide")
```

Visual result:
```
  ┌──────────────────────────┬─────────────┐
  │  Two-thirds wide         │ One-third   │
  │  [ Left action ]         │  wide       │
  └──────────────────────────┴─────────────┘
```

### Expander — `ui.expander(label)`

```python
with ui.expander("Advanced options", expanded=False):
    threshold = ui.slider("Threshold", key="thresh", min_value=0, max_value=100)
    ui.checkbox("Verbose logging", key="verbose")
```

Collapsed by default; user can expand to reveal content.

### Sidebar — `ui.sidebar()`

```python
with ui.sidebar():
    ui.text("## Navigation")
    page = ui.selectbox("Go to", key="nav", options=["Home", "Settings"])
    ui.divider()
    ui.text("Logged in as: Alice")
```

### Tabs — `ui.tabs(labels)`

```python
with ui.tabs(["Results", "Raw Data", "Config"]) as tabs:
    with tabs[0]:
        tabs[0].text("Results here")
    with tabs[1]:
        tabs[1].code(raw_data, language="json")
    with tabs[2]:
        tabs[2].text("Config here")
```

Visual result:
```
  [ Results ] [ Raw Data ] [ Config ]
  ┌──────────────────────────────────┐
  │  Results here                    │
  └──────────────────────────────────┘
```

---

## UI Reference

### Text & Display

| Call | What it renders |
|------|----------------|
| `ui.text("**bold** _italic_")` | Markdown text |
| `ui.header("Title", level=1)` | H1–H6 heading |
| `ui.subheader("Subtitle")` | Smaller heading |
| `ui.code("x = 1", language="python")` | Syntax-highlighted code block |
| `ui.divider()` | Horizontal rule |

### Inputs — all return the current value

| Call | Returns |
|------|---------|
| `ui.input("Label", key="k")` | `str` |
| `ui.textarea("Label", key="k")` | `str` |
| `ui.number_input("Label", key="k", default=0.0)` | `float` |
| `ui.slider("Label", key="k", min_value=0, max_value=100, default=50)` | `float` |
| `ui.checkbox("Label", key="k", default=False)` | `bool` |
| `ui.selectbox("Label", key="k", options=["A","B"])` | selected value |
| `ui.file_uploader("Label", key="k", accepted_types=["csv"])` | file object or `None` |

All inputs accept an optional `default` that is used only on the first render.

### Button

```python
ui.button(
    label="Click me",
    on_click="action_name",          # or "workflow:name"
    params={"key": "value"},         # passed to the action
    key="unique_key",                # optional, needed when duplicating labels
)
```

### Media

| Call | Description |
|------|-------------|
| `ui.image(data, caption="", width=None)` | numpy array, PIL Image, bytes, or URL |
| `ui.camera(key="cam")` | Live camera capture; returns image bytes or `None` |
| `ui.video(data)` | Video player |

### Feedback

```python
ui.success("Saved!")
ui.error("Something went wrong.")
ui.warning("This will overwrite existing data.")
ui.info("Processing may take a few seconds.")

with ui.spinner("Running model…"):
    result = run_heavy_model()        # shown while this block executes
```

---

## Custom Widgets

Register a reusable widget with `@app.widget`. It receives `(props, state, renderer)` and can return a value.

```python
@app.widget("star_rating")
def star_rating(props, state, renderer):
    key = props.get("key", "rating")
    max_stars = props.get("max_stars", 5)
    label = props.get("label", "Rating")

    current = state.get(key, 0)
    renderer.text(f"**{label}:** {'★' * int(current)}{'☆' * (max_stars - int(current))}")
    return renderer.slider("Stars", key=key, min_value=0, max_value=max_stars, default=current)

# Use inside any page:
@app.page("/")
def home(state):
    score = ui.widget("star_rating", props={"label": "Quality", "key": "quality", "max_stars": 10})
    ui.text(f"You rated: {score}/10")
```

---

## CLI

```
uiapp run <file.py> [options]
uiapp info
```

| Flag | Default | Description |
|------|---------|-------------|
| `--port`, `-p` | `8501` | Port to listen on |
| `--no-reload` | off | Disable hot reload on file save |
| `--renderer` | `streamlit` | Renderer backend |
| `--title` | from `App(title=...)` | Override page title |
| `--ssl-cert` | — | Path to SSL certificate for HTTPS |
| `--ssl-key` | — | Path to SSL private key |

```bash
uiapp run app.py --port 8502
uiapp run app.py --no-reload
uiapp run app.py --ssl-cert ssl/cert.pem --ssl-key ssl/key.pem
```

---

## Custom Renderers

UIApp is built on a `Renderer` abstract base class. Swap Streamlit for any other UI backend without touching your app logic.

```
  Your page / action code
          │
          │  ui.text()  ui.button()  ui.input()
          │
          ▼
  ┌─────────────────────────────────────┐
  │  Renderer (abstract interface)      │
  │  def text(value)                    │
  │  def button(label, ...)             │
  │  def input(label, key, ...)         │
  │  def image(data, ...)               │
  │  ...                                │
  └───┬──────────────────────┬──────────┘
      │                      │
      ▼                      ▼
  StreamlitRenderer     GradioRenderer
  (built-in)            (your custom one)
```

**Implementing a custom renderer:**

```python
from uiapp.renderer.base import Renderer

class PrintRenderer(Renderer):
    """Minimal renderer that prints to stdout — useful for testing."""

    def text(self, value, **kwargs):
        print(value)

    def button(self, label, on_click, params=None, key=None, **kwargs):
        print(f"[BUTTON] {label} → {on_click}")
        return False

    def input(self, label, key, default="", **kwargs):
        return input(f"{label}: ")   # real stdin prompt

    def setup(self, title="", **kwargs):
        print(f"=== {title} ===")

    def teardown(self, **kwargs):
        pass

    # implement the rest of the abstract methods...

app = App(renderer=PrintRenderer())
app.run()
```

Your page and action code requires **zero changes** when the renderer is swapped.

---

## Full Examples

Three complete apps are included in `examples/`:

### Community Board (`examples/community_app.py`)

A message board where users post and like messages. Demonstrates:
- `@app.action` for mutations (post, like, clear)
- `ui.expander` for collapsible posts
- Reading/writing lists in state
- Error and success feedback

```bash
uiapp run examples/community_app.py
```

```
  ┌─────────────────────────────────────────┐
  │  Community Board                        │
  │  ▼ Write a new post                     │
  │    Name: [___________]                  │
  │    Message: [__________________]        │
  │    [ Post ]                             │
  │─────────────────────────────────────────│
  │  Posts (2)                              │
  │  ▶ Alice — Welcome to the community... │
  │  ▶ Bob — Great to be here...           │
  │  [ Clear all posts ]                    │
  └─────────────────────────────────────────┘
```

### Data Pipeline (`examples/automation_app.py`)

An ETL workflow: upload CSV → validate → transform → export. Demonstrates:
- `@app.workflow` for multi-step pipelines
- `ui.file_uploader` for file input
- `ui.tabs` to show results per stage
- `@app.action` to reset pipeline state

```bash
uiapp run examples/automation_app.py
```

```
  Upload CSV → [ Load File ]
  ─────────────────────────
  Options: ☑ Trim  ☐ Lowercase
  ─────────────────────────
  [ Run Full Pipeline ]
  ─────────────────────────
  [ Load ] [ Validate ] [ Transform ] [ Export ]
  ┌─────────────────────────────────────────────┐
  │  Loaded 42 rows from data.csv               │
  └─────────────────────────────────────────────┘
```

### Computer Vision (`examples/cv_app.py`)

Camera capture with real-time OpenCV filters. Demonstrates:
- `ui.camera` for webcam access
- `ui.selectbox` for filter selection
- `ui.slider` for filter parameters
- numpy image arrays in state

```bash
pip install "uiapp[cv]"
uiapp run examples/cv_app.py
```

---

## License

MIT
