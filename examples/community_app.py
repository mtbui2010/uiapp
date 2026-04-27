"""
Example 1 — Community App
A simple community message board where users can post and view messages.

Run:
    uiapp run examples/community_app.py
"""

from uiapp import App, ui

app = App(title="Community Board")

# ── In-memory posts store (real app: use a DB) ─────────────────────────────

INITIAL_POSTS = [
    {"author": "Alice", "message": "Welcome to the community board! 🎉", "likes": 3},
    {"author": "Bob", "message": "Great to be here. What's everyone working on?", "likes": 1},
]


# ── Actions ────────────────────────────────────────────────────────────────

@app.action("post_message")
def post_message(params, state):
    author = params.get("author", "Anonymous").strip() or "Anonymous"
    message = params.get("message", "").strip()
    if not message:
        state.set("post_error", "Message cannot be empty.")
        return
    posts = state.get("posts", list(INITIAL_POSTS))
    posts = [{"author": author, "message": message, "likes": 0}] + posts
    state.set("posts", posts)
    state.set("post_error", None)
    state.set("post_success", f"Posted by {author}!")


@app.action("like_post")
def like_post(params, state):
    index = params.get("index", -1)
    posts = state.get("posts", list(INITIAL_POSTS))
    if 0 <= index < len(posts):
        posts[index] = dict(posts[index])
        posts[index]["likes"] += 1
        state.set("posts", posts)


@app.action("clear_board")
def clear_board(params, state):
    state.set("posts", [])
    state.set("post_success", None)


# ── Page ───────────────────────────────────────────────────────────────────

@app.page("/")
def home(state):
    ui.header("🏘️ Community Board")
    ui.text("Share ideas, ask questions, and connect with the community.")
    ui.divider()

    # Post composer
    with ui.expander("✍️ Write a new post", expanded=True):
        author = ui.input("Your name", key="author_input")
        message = ui.textarea("Your message", key="message_input")

        ui.button(
            "📤 Post",
            on_click="post_message",
            params={"author": author, "message": message},
            key="post_btn",
        )

        err = state.get("post_error")
        if err:
            ui.error(err)

        success = state.get("post_success")
        if success:
            ui.success(success)

    ui.divider()

    # Posts feed
    posts = state.get("posts", list(INITIAL_POSTS))
    ui.subheader(f"📋 Posts ({len(posts)})")

    if not posts:
        ui.info("No posts yet. Be the first to share something!")
    else:
        for i, post in enumerate(posts):
            with ui.expander(
                f"**{post['author']}** — {post['message'][:50]}{'…' if len(post['message']) > 50 else ''}",
                expanded=(i == 0),
            ):
                ui.text(post["message"])
                ui.button(
                    f"👍 Like ({post['likes']})",
                    on_click="like_post",
                    params={"index": i},
                    key=f"like_btn_{i}",
                )

    ui.divider()
    ui.button("🗑️ Clear all posts", on_click="clear_board", key="clear_btn")


if __name__ == "__main__":
    # When run directly via `streamlit run`, call app.run()
    app.run()
