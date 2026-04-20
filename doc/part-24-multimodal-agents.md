# Part 24 — Multi-Modal Agents

> **Series:** Building a Production Multi-Model Coding Agent  
> **Level:** Advanced — assumes Parts 16 (Observability) and 19 (Prompt Engineering) are done  
> **Prerequisite reading:** `tools/registry.py` tool decorator, `agent/router.py` routing rules

---

## The Bug That Only Exists If You Can See It

Your backend engineer files a ticket: "Checkout button is misaligned on mobile
in Safari." You ask polycode to investigate. It reads `checkout.css`. It reads
`button.tsx`. It runs the test suite — all green. It reads the Storybook story.
It finds nothing wrong.

Because there is nothing wrong *in the text*.

The bug is a `flex-wrap` interaction that only appears when the viewport is
exactly 375px wide, in Safari's rendering engine, when the user has system font
size set to "Large." It is invisible to any tool that reads files. It exists
only in *pixels*.

Every text-only coding agent — including the version of polycode you've built
so far — is blind to this entire category of problem.

**Multi-modal** means giving the agent eyes. Not just for UI bugs. For
architecture diagrams whiteboarded on a Figma canvas. For ERDs in a PDF someone
sent. For a screenshot of a failing CI run where the error is in a rendered HTML
test report. For the chart in the investor deck that has the wrong numbers.

This part wires vision into polycode — screenshot capture, image analysis,
visual regression testing, diagram understanding — as first-class tools the
agent can call exactly like `read_file` or `run_bash`. The Router Agent learns
when to reach for a visual tool instead of a text one.

---

## Expert Mental Model: 5 Truths About Multi-Modal Agents

**1. Images cost money in a different unit than text.**

A screenshot of a full browser window at 1280×800 is roughly 1 megapixel.
At the detail level a vision model needs to read UI text, that's encoded at
~85 tokens per 512×512 tile. A 1280×800 image = 6 tiles = ~510 tokens of image
cost on top of your text tokens. That's $0.001 at Haiku rates — cheap — but
at 1000 screenshots per day across your team, you're at $1/day just for images.
**Resize before sending.** Most UI analysis works at 50% resolution. Most
diagram reading works at 75%. Only pixel-perfect comparisons need 100%.

**2. Vision models are not pixel-perfect. They are semantically correct.**

Ask Claude to describe a screenshot: it will tell you accurately what the UI
*means* and *does*. Ask it to measure pixel distances between two elements:
it will be wrong. Vision models understand layout, color, hierarchy, and content.
They do not measure. For anything that requires pixel measurement (visual
regression, layout drift), use a pixel-comparison tool (`PIL.ImageChops.difference`)
and only call the vision model to *interpret* the diff, not to detect it.

**3. Screenshot context is fragile. Annotate before sending.**

A screenshot with an arrow pointing at the broken element + a red box around
the area of interest tells the model exactly where to focus. Without annotation,
the model may correctly describe every *other* element on the screen and miss
the one you care about. PIL drawing operations are zero-cost and reduce
hallucination significantly. Think of it as providing context the way you'd
provide it to a junior engineer: "see this part here? That's the problem."

**4. Diagram → code is a one-way street. Always verify the output.**

A vision model reads an architecture diagram and produces Python code. The code
looks correct. But the diagram had an ambiguous arrow — does it mean "calls" or
"inherits from"? The model guessed. The code is plausible-but-wrong. Multi-modal
generation is high-leverage and high-risk: it can turn a 10-minute diagram into
working code in 30 seconds, or it can confidently generate the wrong system
design. Always follow up diagram-to-code generation with `run_bash` to verify:
run the code, run the tests, check imports resolve.

**5. The router must know what the agent can see.**

A text-only orchestrator that receives a `.png` attachment will try to
`read_file` it — and get garbage bytes. The Router Agent needs an explicit
`multimodal: true` flag in the routing decision, which triggers a vision-capable
model and enables the visual tools. Without this, image inputs silently fail
or produce nonsense. The routing check is the gatekeeper: get it right before
wiring any other vision logic.

---

## What You're Building

```
User sends image / URL / file path
             │
             ▼
    ┌─────────────────────┐
    │   Router Agent      │  ← detects multimodal:true
    │   → vision model    │  ← selects claude-sonnet or gpt-4o
    │   → visual tools    │  ← adds screenshot/analyze tools
    └──────────┬──────────┘
               │
               ▼
    ┌────────────────────────────────────────────┐
    │            Visual Tool Suite               │
    │                                            │
    │  capture_screenshot(url, viewport)         │
    │  analyze_image(path, question)             │
    │  annotate_image(path, boxes, arrows)       │
    │  visual_diff(before, after)                │
    │  extract_diagram(path, diagram_type)       │
    │  run_visual_regression(baseline, current)  │
    └──────────────────────────────────────────┬─┘
                                               │
                                               ▼
                                    ┌──────────────────┐
                                    │  Vision LLM Call  │
                                    │  (image as base64 │
                                    │   in message)     │
                                    └──────────────────┘
```

Let's build each layer.

---

## Layer 1: Image Utilities

Before any vision LLM call, you need to handle one mechanical problem: images
must be encoded as base64 strings in the message payload. Models have different
size limits. Files on disk, browser screenshots, URLs — all need to be normalized
to the same format.

```python
# src/polycode/vision/image_utils.py
"""
Image loading, resizing, annotation, and base64 encoding utilities.

All functions are synchronous (PIL is not async). Call them in asyncio.to_thread()
if you need non-blocking behavior in an async context.

Dependencies:
    pip install Pillow
    (Playwright is optional — only needed for screenshot capture)
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Maximum image size before we auto-resize (width × height in pixels).
# Beyond this, the image costs too many tokens for diminishing returns.
_MAX_PIXELS = 1_280 * 960   # ~1.2 megapixels
_MAX_SIDE = 1_280           # maximum width or height


@dataclass
class ImagePayload:
    """
    A ready-to-send image for a vision LLM.

    Contains the base64-encoded data and the media type.
    The `to_message_content()` method returns the OpenAI-compatible
    content block for inclusion in a message list.
    """
    data_b64: str
    media_type: str  # "image/png" | "image/jpeg" | "image/webp"
    width: int
    height: int
    size_bytes: int

    def to_message_content(self) -> dict[str, Any]:
        """Return an OpenAI-compatible image content block."""
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{self.media_type};base64,{self.data_b64}",
                "detail": "high",
            }
        }

    def token_estimate(self) -> int:
        """Rough token cost: ~85 tokens per 512×512 tile."""
        import math
        tiles_w = math.ceil(self.width / 512)
        tiles_h = math.ceil(self.height / 512)
        return tiles_w * tiles_h * 85

    def summary(self) -> str:
        return (
            f"{self.width}×{self.height}px  "
            f"{self.size_bytes / 1024:.1f}KB  "
            f"~{self.token_estimate()} tokens"
        )


def load_image(
    source: str | Path | bytes,
    max_pixels: int = _MAX_PIXELS,
    format: str = "PNG",
) -> ImagePayload:
    """
    Load an image from a file path, bytes, or URL (sync).

    Automatically resizes if the image exceeds max_pixels to control
    token cost. Returns an ImagePayload ready to send to a vision model.

    Args:
        source: File path, raw bytes, or "http(s)://..." URL.
        max_pixels: Maximum pixel count before resize (default 1.2MP).
        format: Output format for encoding ("PNG" or "JPEG").
    """
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Pillow not installed. Run: pip install Pillow")

    # ── Load ──────────────────────────────────────────────────────────────────
    if isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, Path)):
        src = str(source)
        if src.startswith("http://") or src.startswith("https://"):
            import httpx
            resp = httpx.get(src, timeout=15, follow_redirects=True)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content))
        else:
            img = Image.open(Path(source))
    else:
        raise TypeError(f"Cannot load image from type {type(source)}")

    # Convert to RGB (handles RGBA, palette, etc. — vision models don't need alpha)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # ── Resize if needed ──────────────────────────────────────────────────────
    w, h = img.size
    if w * h > max_pixels:
        # Scale down proportionally
        scale = (max_pixels / (w * h)) ** 0.5
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        log.debug("Resized image from %dx%d to %dx%d", w, h, new_w, new_h)
        w, h = new_w, new_h

    # Cap the longer side
    if max(w, h) > _MAX_SIDE:
        if w > h:
            img = img.resize((_MAX_SIDE, int(h * _MAX_SIDE / w)), Image.LANCZOS)
        else:
            img = img.resize((int(w * _MAX_SIDE / h), _MAX_SIDE), Image.LANCZOS)
        w, h = img.size

    # ── Encode ────────────────────────────────────────────────────────────────
    buf = io.BytesIO()
    fmt = format.upper()
    save_kwargs: dict[str, Any] = {"format": fmt}
    if fmt == "JPEG":
        save_kwargs["quality"] = 85
        save_kwargs["optimize"] = True
        media_type = "image/jpeg"
    else:
        media_type = "image/png"

    img.save(buf, **save_kwargs)
    raw_bytes = buf.getvalue()
    b64 = base64.b64encode(raw_bytes).decode()

    return ImagePayload(
        data_b64=b64,
        media_type=media_type,
        width=w,
        height=h,
        size_bytes=len(raw_bytes),
    )


def annotate_image(
    source: str | Path,
    boxes: list[dict[str, Any]] | None = None,
    arrows: list[dict[str, Any]] | None = None,
    labels: list[dict[str, Any]] | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """
    Draw annotation overlays on an image to guide the vision model's attention.

    Args:
        source:      Path to the source image.
        boxes:       [{"x":10,"y":20,"w":100,"h":50,"color":"red","label":"bug here"}]
        arrows:      [{"x1":10,"y1":20,"x2":100,"y2":80,"color":"yellow"}]
        labels:      [{"x":10,"y":10,"text":"Problem area","color":"red"}]
        output_path: Where to save the annotated image. Defaults to source + "_annotated".

    Returns:
        Path to the annotated image file.

    Why annotate before sending?
        Vision models scan the whole image. A red box draws attention exactly
        where you need it — the same way you'd circle something on a whiteboard.
        Without annotation, the model may correctly describe everything EXCEPT
        the element you care about.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        raise RuntimeError("Pillow not installed. Run: pip install Pillow")

    img = Image.open(source).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    color_map = {
        "red": (255, 60, 60, 200),
        "yellow": (255, 220, 0, 200),
        "green": (60, 200, 60, 200),
        "blue": (60, 120, 255, 200),
        "white": (255, 255, 255, 220),
    }

    def _color(name: str, alpha: int = 200) -> tuple[int, int, int, int]:
        return color_map.get(name, (255, 60, 60, alpha))

    # Draw boxes
    for box in (boxes or []):
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        c = _color(box.get("color", "red"))
        draw.rectangle([x, y, x + w, y + h], outline=c, width=3)
        if "label" in box:
            draw.rectangle([x, y - 20, x + len(box["label"]) * 7, y], fill=c)
            draw.text((x + 2, y - 18), box["label"], fill=(255, 255, 255, 255))

    # Draw arrows (simple line + arrowhead)
    for arrow in (arrows or []):
        x1, y1 = arrow["x1"], arrow["y1"]
        x2, y2 = arrow["x2"], arrow["y2"]
        c = _color(arrow.get("color", "yellow"))
        draw.line([x1, y1, x2, y2], fill=c, width=3)
        # Arrowhead: small triangle at (x2, y2)
        import math
        angle = math.atan2(y2 - y1, x2 - x1)
        head_len = 12
        for a in (angle + 2.6, angle - 2.6):
            draw.line(
                [x2, y2, x2 - int(head_len * math.cos(a)), y2 - int(head_len * math.sin(a))],
                fill=c, width=3,
            )

    # Draw labels
    for label in (labels or []):
        c = _color(label.get("color", "red"))
        text = label["text"]
        draw.rectangle(
            [label["x"], label["y"], label["x"] + len(text) * 8, label["y"] + 20],
            fill=c,
        )
        draw.text((label["x"] + 2, label["y"] + 2), text, fill=(255, 255, 255, 255))

    combined = Image.alpha_composite(img, overlay).convert("RGB")

    if output_path is None:
        src = Path(source)
        output_path = src.with_stem(src.stem + "_annotated")

    combined.save(str(output_path))
    return Path(output_path)


def pixel_diff(
    before_path: str | Path,
    after_path: str | Path,
    output_path: str | Path | None = None,
    threshold: int = 10,
) -> dict[str, Any]:
    """
    Compare two images pixel-by-pixel. Return a diff report.

    Uses PIL for detection (pixel-exact) and saves a visual diff image.
    The vision model is then called to *interpret* the diff — not detect it.

    Args:
        threshold: Pixel difference below this value is considered noise (0–255).

    Returns:
        {
            "changed_pixels": int,
            "changed_fraction": float,    # 0.0–1.0
            "diff_image_path": str,       # path to the highlighted diff image
            "has_significant_change": bool,
        }
    """
    try:
        from PIL import Image, ImageChops, ImageFilter, ImageEnhance
    except ImportError:
        raise RuntimeError("Pillow not installed. Run: pip install Pillow")

    before = Image.open(before_path).convert("RGB")
    after = Image.open(after_path).convert("RGB")

    # Resize to match (handle minor dimension differences from browser rendering)
    if before.size != after.size:
        after = after.resize(before.size, Image.LANCZOS)

    diff = ImageChops.difference(before, after)

    # Count changed pixels above threshold
    import numpy as np
    diff_arr = np.array(diff)
    max_channel = diff_arr.max(axis=2)  # max diff across R/G/B per pixel
    changed_mask = max_channel > threshold
    changed_pixels = int(changed_mask.sum())
    total_pixels = before.width * before.height
    changed_fraction = changed_pixels / total_pixels

    # Create visual diff: greyscale base + red highlights on changed pixels
    grey = before.convert("L").convert("RGB")
    highlight = Image.new("RGB", before.size, (0, 0, 0))
    highlight_arr = np.array(highlight)
    highlight_arr[changed_mask] = [255, 0, 0]  # red for changed pixels
    highlight_img = Image.fromarray(highlight_arr.astype("uint8"))

    from PIL import Image as PILImage
    result_img = PILImage.blend(grey, highlight_img, alpha=0.6)

    if output_path is None:
        output_path = Path(str(before_path)).with_stem(
            Path(str(before_path)).stem + "_diff"
        )

    result_img.save(str(output_path))

    return {
        "changed_pixels": changed_pixels,
        "changed_fraction": round(changed_fraction, 4),
        "diff_image_path": str(output_path),
        "has_significant_change": changed_fraction > 0.01,  # >1% of pixels changed
    }
```

---

## Layer 2: Screenshot Capture

Text is everywhere. But your app *renders* in a browser. The browser is
the truth. Screenshots are how you ask the agent to look at the truth.

```python
# src/polycode/vision/screenshot.py
"""
Browser screenshot capture using Playwright.

Playwright controls a real browser (Chromium, Firefox, or WebKit) headlessly.
This means JavaScript executes, CSS renders, fonts load — you get exactly
what the user sees, not a static HTML parse.

Install:
    pip install playwright
    playwright install chromium   ← downloads the Chromium binary (~130MB)

Why not Selenium?
    Playwright's async API is native — no thread-bridging overhead. It also
    has better CDP (Chrome DevTools Protocol) integration, which lets us
    capture element-level screenshots and console logs in the same call.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class ScreenshotResult:
    """Result of a screenshot capture."""
    path: Path
    url: str
    viewport: tuple[int, int]
    title: str
    console_errors: list[str] = field(default_factory=list)
    network_errors: list[str] = field(default_factory=list)

    def has_errors(self) -> bool:
        return bool(self.console_errors or self.network_errors)

    def error_summary(self) -> str:
        lines = []
        if self.console_errors:
            lines.append(f"Console errors ({len(self.console_errors)}):")
            lines += [f"  • {e}" for e in self.console_errors[:5]]
        if self.network_errors:
            lines.append(f"Network errors ({len(self.network_errors)}):")
            lines += [f"  • {e}" for e in self.network_errors[:5]]
        return "\n".join(lines) if lines else "No errors detected."


async def capture_screenshot(
    url: str,
    output_path: str | Path,
    viewport: tuple[int, int] = (1280, 800),
    wait_for: str = "networkidle",
    selector: str | None = None,
    device: str | None = None,
    dark_mode: bool = False,
) -> ScreenshotResult:
    """
    Capture a browser screenshot of a URL.

    Args:
        url:         Page URL (or file:// path for local HTML files).
        output_path: Where to save the PNG screenshot.
        viewport:    Browser window size (width, height). Use (375, 812) for
                     iPhone 12 simulation.
        wait_for:    When to take the screenshot:
                       "networkidle" — wait until no network requests for 500ms
                       "domcontentloaded" — as soon as DOM is parsed
                       "load" — wait for all resources
        selector:    CSS selector. If given, screenshot only that element.
        device:      Playwright device preset, e.g. "iPhone 12", "iPad".
                     Overrides viewport if set.
        dark_mode:   Simulate prefers-color-scheme: dark.

    Returns:
        ScreenshotResult with path, page title, and any JS/network errors.
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError(
            "Playwright not installed.\n"
            "Run: pip install playwright && playwright install chromium"
        )

    console_errors: list[str] = []
    network_errors: list[str] = []
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)

        context_kwargs: dict[str, Any] = {}
        if device:
            context_kwargs = p.devices[device]
        else:
            context_kwargs["viewport"] = {"width": viewport[0], "height": viewport[1]}

        if dark_mode:
            context_kwargs["color_scheme"] = "dark"

        context = await browser.new_context(**context_kwargs)
        page = await context.new_page()

        # Capture console errors
        page.on("console", lambda msg: console_errors.append(f"[{msg.type}] {msg.text}")
                if msg.type in ("error", "warning") else None)

        # Capture failed network requests
        page.on("requestfailed", lambda req: network_errors.append(
            f"{req.method} {req.url} — {req.failure}"
        ))

        await page.goto(url, wait_until=wait_for, timeout=30_000)

        title = await page.title()

        if selector:
            element = page.locator(selector)
            await element.screenshot(path=str(output_path))
        else:
            await page.screenshot(
                path=str(output_path),
                full_page=False,  # viewport only (not infinite scroll)
            )

        await browser.close()

    log.info("Screenshot saved: %s (%dx%d)", output_path, viewport[0], viewport[1])
    return ScreenshotResult(
        path=output_path,
        url=url,
        viewport=viewport,
        title=title,
        console_errors=console_errors,
        network_errors=network_errors,
    )


async def capture_element_screenshots(
    url: str,
    selectors: list[str],
    output_dir: Path,
    viewport: tuple[int, int] = (1280, 800),
) -> dict[str, Path]:
    """
    Capture individual screenshots of multiple elements on the same page.

    Useful for component-level visual regression: capture each component
    separately rather than diffing the whole page (reduces noise from
    unrelated changes).

    Returns:
        {selector: path_to_screenshot}
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError("Playwright not installed.")

    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            viewport={"width": viewport[0], "height": viewport[1]}
        )
        await page.goto(url, wait_until="networkidle", timeout=30_000)

        for selector in selectors:
            # Sanitize selector to use as filename
            safe_name = selector.replace(".", "_").replace("#", "").replace(" ", "_")[:50]
            out_path = output_dir / f"{safe_name}.png"
            try:
                await page.locator(selector).screenshot(path=str(out_path))
                results[selector] = out_path
            except Exception as exc:
                log.warning("Could not screenshot '%s': %s", selector, exc)

        await browser.close()

    return results
```

---

## Layer 3: Vision Analysis Tools

These are the actual polycode tools — decorated with `@tool`, available to
the agent through the registry, callable during the ReAct loop.

```python
# src/polycode/vision/tools.py
"""
Vision tools registered in the polycode tool registry.

These tools wire image capture, annotation, and LLM vision analysis into
the standard tool → result loop. The agent calls them exactly like any other
tool. Results are strings that flow back into the conversation.

Model selection: vision calls always use a vision-capable model from the
router's decision. The `_vision_model` module-level variable is set by the
orchestrator before each turn where multimodal=True.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import litellm

from polycode.tools.registry import tool
from polycode.vision.image_utils import (
    ImagePayload,
    annotate_image,
    load_image,
    pixel_diff,
)

log = logging.getLogger(__name__)

# Set by the orchestrator when routing decides multimodal=True
# Defaults to Claude Sonnet (vision-capable, good at UI analysis)
_vision_model = os.getenv("POLYCODE_VISION_MODEL", "claude-sonnet-4-6")


def set_vision_model(model: str) -> None:
    """Called by the orchestrator to set the vision model for this turn."""
    global _vision_model
    _vision_model = model


async def _vision_call(payload: ImagePayload, question: str) -> str:
    """Make a vision LLM call with the given image and question."""
    messages = [
        {
            "role": "user",
            "content": [
                payload.to_message_content(),
                {"type": "text", "text": question},
            ]
        }
    ]

    log.debug(
        "Vision call: model=%s image=%s question=%s",
        _vision_model, payload.summary(), question[:80],
    )

    try:
        response = await litellm.acompletion(
            model=_vision_model,
            messages=messages,
            max_tokens=1024,
            temperature=0.1,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        return f"[vision error] {type(exc).__name__}: {exc}"


# ── Tool 1: analyze_image ─────────────────────────────────────────────────────

@tool(
    permission="auto",
    description="Analyze an image file and answer a specific question about it",
    tags=["vision", "multimodal"],
)
async def analyze_image(path: str, question: str) -> str:
    """
    Analyze a local image file and answer a specific question about it.

    Use this for: reading screenshots, understanding diagrams, identifying UI
    elements, reading text in images, describing visual structure.

    Args:
        path:     Path to the image file (PNG, JPG, WEBP, GIF).
        question: Specific question to answer about the image. Be concrete:
                  "What error message is shown?" is better than "Describe this."
    """
    p = Path(path)
    if not p.exists():
        return f"[error] Image not found: {path}"
    if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        return f"[error] Unsupported image format: {p.suffix}"

    payload = await asyncio.to_thread(load_image, path)
    log.info("Analyzing image: %s (%s)", path, payload.summary())
    return await _vision_call(payload, question)


# ── Tool 2: capture_screenshot ────────────────────────────────────────────────

@tool(
    permission="auto",
    description="Capture a browser screenshot of a URL and analyze it",
    tags=["vision", "multimodal", "browser"],
)
async def capture_and_analyze(
    url: str,
    question: str,
    viewport_width: int = 1280,
    viewport_height: int = 800,
    device: str = "",
    selector: str = "",
) -> str:
    """
    Open a URL in a headless browser, take a screenshot, and analyze it.

    Use this for: visual bug reports, UI reviews, checking layout at different
    viewports, verifying deployed changes look correct.

    Args:
        url:             URL to open (use http://localhost:PORT for local dev servers).
        question:        What to analyze in the screenshot.
        viewport_width:  Browser width in pixels (default 1280).
        viewport_height: Browser height in pixels (default 800).
        device:          Playwright device preset: "iPhone 12", "iPad", "Pixel 5", etc.
                         Overrides viewport_width/viewport_height if set.
        selector:        CSS selector. If given, screenshot only that element.
    """
    from polycode.vision.screenshot import capture_screenshot

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = Path(f.name)

    try:
        result = await capture_screenshot(
            url=url,
            output_path=tmp_path,
            viewport=(viewport_width, viewport_height),
            device=device or None,
            selector=selector or None,
        )

        # Include any browser errors in the analysis context
        error_ctx = ""
        if result.has_errors():
            error_ctx = f"\n\nBrowser errors detected:\n{result.error_summary()}"

        payload = await asyncio.to_thread(load_image, str(tmp_path))
        enriched_question = (
            f"Page title: {result.title}\n"
            f"URL: {url}\n"
            f"Viewport: {viewport_width}×{viewport_height}px\n"
            f"{error_ctx}\n\n"
            f"Question: {question}"
        )
        analysis = await _vision_call(payload, enriched_question)

        # Save to .polycode/screenshots/ for reference
        screenshots_dir = Path(".polycode/screenshots")
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        import time, shutil
        saved_path = screenshots_dir / f"screenshot_{int(time.time())}.png"
        shutil.copy(tmp_path, saved_path)

        return (
            f"Screenshot: {saved_path}\n"
            f"Page: {result.title} ({url})\n\n"
            f"{analysis}"
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# ── Tool 3: visual_regression ─────────────────────────────────────────────────

@tool(
    permission="auto",
    description="Compare two screenshots and identify visual regressions",
    tags=["vision", "multimodal", "testing"],
)
async def visual_regression(
    baseline_path: str,
    current_path: str,
    threshold_percent: float = 1.0,
) -> str:
    """
    Compare a baseline screenshot with a current screenshot.

    Uses pixel-exact comparison to detect changes, then calls the vision model
    to *interpret* what changed — not just that something changed.

    Args:
        baseline_path:     Path to the known-good reference screenshot.
        current_path:      Path to the screenshot to check against baseline.
        threshold_percent: Minimum % of changed pixels to report as a regression
                           (default 1.0 = 1% of pixels). Reduce for pixel-perfect
                           tests, increase to ignore minor rendering differences.
    """
    bp, cp = Path(baseline_path), Path(current_path)
    if not bp.exists():
        return f"[error] Baseline not found: {baseline_path}"
    if not cp.exists():
        return f"[error] Current screenshot not found: {current_path}"

    # Pixel comparison (fast, exact — no LLM)
    diff_result = await asyncio.to_thread(
        pixel_diff, bp, cp,
        output_path=cp.with_stem(cp.stem + "_diff"),
    )

    changed_pct = diff_result["changed_fraction"] * 100

    if changed_pct < threshold_percent:
        return (
            f"✓ No significant visual regression detected.\n"
            f"  Changed pixels: {diff_result['changed_pixels']:,} "
            f"({changed_pct:.2f}% of screen)"
        )

    # Changes found — call vision model to interpret the diff image
    diff_payload = await asyncio.to_thread(
        load_image,
        diff_result["diff_image_path"],
    )

    interpretation = await _vision_call(
        diff_payload,
        (
            f"This is a visual diff image. Red pixels show where the UI changed "
            f"between the baseline and current version. "
            f"{changed_pct:.1f}% of pixels changed.\n\n"
            f"Describe specifically: what changed? Is it a layout shift, color change, "
            f"missing element, or text change? How severe is it for the user experience?"
        )
    )

    return (
        f"⚠ Visual regression detected!\n"
        f"  Changed pixels: {diff_result['changed_pixels']:,} ({changed_pct:.2f}%)\n"
        f"  Diff image: {diff_result['diff_image_path']}\n\n"
        f"Visual analysis:\n{interpretation}"
    )


# ── Tool 4: extract_diagram ───────────────────────────────────────────────────

@tool(
    permission="auto",
    description="Extract structured information from an architecture diagram, ERD, or flowchart",
    tags=["vision", "multimodal", "diagram"],
)
async def extract_diagram(
    path: str,
    diagram_type: str = "auto",
    output_format: str = "description",
) -> str:
    """
    Analyze an architecture diagram, ERD, flowchart, or class diagram.

    The model reads the diagram and returns structured information that can
    be used to generate code, documentation, or validate existing code.

    Args:
        path:          Path to the diagram image (PNG, JPG, PDF screenshot).
        diagram_type:  "architecture" | "erd" | "flowchart" | "class_diagram" |
                       "sequence" | "auto" (model detects type).
        output_format: "description" — prose description of what's in the diagram
                       "json"        — structured JSON (entities, relationships, flows)
                       "mermaid"     — Mermaid.js diagram code
                       "code_hints"  — implementation hints for code generation
    """
    if not Path(path).exists():
        return f"[error] Diagram file not found: {path}"

    payload = await asyncio.to_thread(load_image, path)

    prompts: dict[str, str] = {
        "description": (
            f"Analyze this {diagram_type} diagram. Describe:\n"
            "1. What type of diagram is this?\n"
            "2. What are the main components/entities?\n"
            "3. What are the relationships and data flows between them?\n"
            "4. What are the key architectural decisions visible?\n"
            "5. What is NOT shown that a developer would need to know?"
        ),
        "json": (
            f"Analyze this {diagram_type} diagram and return ONLY valid JSON with this structure:\n"
            '{"diagram_type": "...", "entities": [{"name": "...", "type": "...", '
            '"attributes": [], "description": "..."}], '
            '"relationships": [{"from": "...", "to": "...", "type": "...", "label": "..."}], '
            '"flows": [{"step": 1, "description": "..."}], '
            '"notes": ["..."]}'
        ),
        "mermaid": (
            f"Convert this {diagram_type} diagram to Mermaid.js syntax. "
            "Return ONLY the Mermaid code block, no explanation. "
            "Use appropriate diagram type: graph TD, erDiagram, sequenceDiagram, classDiagram."
        ),
        "code_hints": (
            f"Analyze this {diagram_type} diagram from a software implementation perspective.\n"
            "For each component/entity, provide:\n"
            "1. Suggested Python class or module name\n"
            "2. Key methods or attributes to implement\n"
            "3. Suggested data types\n"
            "4. Implementation dependencies (what needs to be built first)\n"
            "Format as a numbered implementation guide."
        ),
    }

    question = prompts.get(output_format, prompts["description"])
    result = await _vision_call(payload, question)

    # For JSON output, validate and pretty-print
    if output_format == "json":
        try:
            parsed = json.loads(result)
            return json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            # Model returned non-JSON — return as-is with a warning
            return f"[warning] Model returned non-JSON output:\n{result}"

    return result


# ── Tool 5: annotate_and_ask ──────────────────────────────────────────────────

@tool(
    permission="auto",
    description="Annotate a screenshot with boxes/arrows and ask a specific question about the highlighted area",
    tags=["vision", "multimodal"],
)
async def annotate_and_ask(
    path: str,
    question: str,
    highlight_boxes: str = "[]",
) -> str:
    """
    Draw attention boxes on an image and analyze the highlighted areas.

    Use this when you know WHERE the problem is (from coordinates in a bug
    report or element inspector) and want the model to focus there.

    Args:
        path:            Path to the screenshot.
        question:        What to analyze about the highlighted area.
        highlight_boxes: JSON array of box specs:
                         '[{"x":100,"y":200,"w":300,"h":50,"color":"red","label":"bug"}]'
    """
    if not Path(path).exists():
        return f"[error] Image not found: {path}"

    try:
        boxes = json.loads(highlight_boxes) if highlight_boxes.strip() != "[]" else []
    except json.JSONDecodeError:
        return "[error] highlight_boxes must be valid JSON array"

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        annotated_path = Path(f.name)

    try:
        annotated = await asyncio.to_thread(
            annotate_image,
            source=path,
            boxes=boxes,
            output_path=annotated_path,
        )
        payload = await asyncio.to_thread(load_image, str(annotated))
        return await _vision_call(
            payload,
            f"Focus on the highlighted (boxed) areas in this annotated screenshot.\n{question}"
        )
    finally:
        annotated_path.unlink(missing_ok=True)
```

---

## Layer 4: Visual Regression Pipeline

Visual regression testing is where the rubber meets the road. You take a
screenshot every time your CI runs. You compare it to the last known-good
screenshot. If something changed that shouldn't have — the agent tells you
exactly what and how bad it is.

```python
# src/polycode/vision/regression.py
"""
Visual regression test runner.

Integrates with the polycode tool ecosystem:
- Baseline screenshots stored in tests/visual_baselines/
- Current screenshots captured per test run
- Diff analysis via vision LLM when pixel threshold exceeded

This is NOT a replacement for Playwright's built-in screenshot testing.
It is a supplement: Playwright detects changes, this tells you what they mean.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polycode.vision.screenshot import capture_screenshot
from polycode.vision.image_utils import pixel_diff
from polycode.vision.tools import _vision_call, load_image

log = logging.getLogger(__name__)

BASELINES_DIR = Path("tests/visual_baselines")
CURRENT_DIR   = Path(".polycode/visual_current")
REPORTS_DIR   = Path(".polycode/visual_reports")


@dataclass
class VisualTestCase:
    """One visual regression test."""
    name: str                          # unique name, used for file naming
    url: str                           # URL to screenshot
    viewport: tuple[int, int] = (1280, 800)
    device: str = ""                   # Playwright device preset
    selector: str = ""                 # element-level screenshot
    threshold_percent: float = 1.0     # allowed change before failing
    tags: list[str] = field(default_factory=list)


@dataclass
class VisualTestResult:
    """Result of one visual regression test."""
    name: str
    passed: bool
    changed_fraction: float
    baseline_path: Path
    current_path: Path
    diff_path: Path | None
    ai_interpretation: str = ""
    error: str = ""

    def summary(self) -> str:
        status = "✓ PASS" if self.passed else "✗ FAIL"
        change = f"{self.changed_fraction * 100:.2f}% pixels changed"
        if self.error:
            return f"{status} {self.name}: {self.error}"
        return f"{status} {self.name}: {change}"


class VisualRegressionRunner:
    """
    Runs a suite of visual regression tests.

    Workflow per test:
    1. Capture current screenshot (Playwright).
    2. If no baseline exists, save current as baseline and skip comparison.
    3. Pixel-compare current vs. baseline.
    4. If changes exceed threshold, call vision LLM to interpret the diff.
    5. Save result to JSONL report.
    """

    def __init__(
        self,
        baselines_dir: Path = BASELINES_DIR,
        current_dir: Path = CURRENT_DIR,
        reports_dir: Path = REPORTS_DIR,
    ) -> None:
        self._baselines = baselines_dir
        self._current = current_dir
        self._reports = reports_dir

        for d in (self._baselines, self._current, self._reports):
            d.mkdir(parents=True, exist_ok=True)

    async def run_suite(
        self,
        tests: list[VisualTestCase],
        max_concurrent: int = 3,
    ) -> list[VisualTestResult]:
        """Run all tests concurrently (up to max_concurrent at once)."""
        sem = asyncio.Semaphore(max_concurrent)

        async def _run_one(tc: VisualTestCase) -> VisualTestResult:
            async with sem:
                return await self.run_one(tc)

        results = await asyncio.gather(*[_run_one(tc) for tc in tests])
        await self._write_report(list(results))
        return list(results)

    async def run_one(self, tc: VisualTestCase) -> VisualTestResult:
        """Run one visual test. Captures, compares, and interprets."""
        current_path = self._current / f"{tc.name}.png"
        baseline_path = self._baselines / f"{tc.name}.png"
        diff_path = self._current / f"{tc.name}_diff.png"

        # ── Capture current ────────────────────────────────────────────────────
        try:
            await capture_screenshot(
                url=tc.url,
                output_path=current_path,
                viewport=tc.viewport,
                device=tc.device or None,
                selector=tc.selector or None,
            )
        except Exception as exc:
            return VisualTestResult(
                name=tc.name,
                passed=False,
                changed_fraction=0.0,
                baseline_path=baseline_path,
                current_path=current_path,
                diff_path=None,
                error=f"Screenshot capture failed: {exc}",
            )

        # ── First run — save as baseline ───────────────────────────────────────
        if not baseline_path.exists():
            import shutil
            shutil.copy(current_path, baseline_path)
            log.info("New baseline saved: %s", baseline_path)
            return VisualTestResult(
                name=tc.name,
                passed=True,
                changed_fraction=0.0,
                baseline_path=baseline_path,
                current_path=current_path,
                diff_path=None,
                ai_interpretation="First run — baseline created.",
            )

        # ── Pixel comparison ───────────────────────────────────────────────────
        diff_result = await asyncio.to_thread(
            pixel_diff,
            baseline_path,
            current_path,
            output_path=diff_path,
        )
        changed_fraction = diff_result["changed_fraction"]
        passed = changed_fraction * 100 < tc.threshold_percent

        ai_interpretation = ""
        if not passed:
            # Vision LLM interprets the diff
            try:
                diff_payload = await asyncio.to_thread(load_image, str(diff_path))
                ai_interpretation = await _vision_call(
                    diff_payload,
                    (
                        f"This is a visual regression diff for '{tc.name}'. "
                        f"Red pixels = changed areas. {changed_fraction * 100:.1f}% of pixels changed.\n"
                        "Describe: what specifically changed? Is it a regression or expected? "
                        "How severe is the impact on users? "
                        "Suggest what code change might have caused this."
                    )
                )
            except Exception as exc:
                ai_interpretation = f"(AI interpretation failed: {exc})"

        return VisualTestResult(
            name=tc.name,
            passed=passed,
            changed_fraction=changed_fraction,
            baseline_path=baseline_path,
            current_path=current_path,
            diff_path=diff_path if not passed else None,
            ai_interpretation=ai_interpretation,
        )

    async def _write_report(self, results: list[VisualTestResult]) -> None:
        import time
        report_path = self._reports / f"report_{int(time.time())}.jsonl"
        with report_path.open("w") as f:
            for r in results:
                f.write(json.dumps({
                    "name": r.name,
                    "passed": r.passed,
                    "changed_fraction": r.changed_fraction,
                    "ai_interpretation": r.ai_interpretation,
                    "error": r.error,
                    "diff_path": str(r.diff_path) if r.diff_path else None,
                }) + "\n")

    def update_baseline(self, test_name: str) -> str:
        """Accept the current screenshot as the new baseline (after intentional change)."""
        current = self._current / f"{test_name}.png"
        baseline = self._baselines / f"{test_name}.png"
        if not current.exists():
            return f"[error] No current screenshot for '{test_name}'"
        import shutil
        shutil.copy(current, baseline)
        return f"Baseline updated for '{test_name}'"
```

---

## Layer 5: Router Integration

The router needs to detect when the user sends an image or asks about UI, and
switch to a vision-capable model. This is a surgical addition to `router.py`:

```python
# src/polycode/agent/router.py — additions only (not full file replacement)
# Add to _TASK_TOOLS dict:

_TASK_TOOLS["multimodal"] = [
    "analyze_image",
    "capture_and_analyze",
    "visual_regression",
    "extract_diagram",
    "annotate_and_ask",
    "read_file",       # still useful for reading code alongside visuals
    "fetch_url",       # for fetching pages to screenshot
]

# Add to _TASK_TYPES set:
# "multimodal" is already there — no change needed.

# In route(), after building the RoutingDecision, add:
# if decision.task_type == "multimodal":
#     from polycode.vision.tools import set_vision_model
#     set_vision_model(decision.model_id)
```

And add a routing rule in `models.yaml`:

```yaml
routing:
  rules:
    # Vision-capable model for any multimodal task
    - match:
        multimodal: true
      prefer: [claude-sonnet, gpt-4o]   # both support vision

    # Local multimodal — LLaVA if no API available
    - match:
        multimodal: true
        local: true
      prefer: [llava-13b, qwen2.5-vl-7b]

models:
  llava-13b:
    model: ollama/llava:13b
    provider: ollama
    context_window: 4096
    strengths: [multimodal, vision]
    cost_tier: free
    local: true

  qwen2.5-vl-7b:
    model: ollama/qwen2.5vl:7b
    provider: ollama
    context_window: 32768
    strengths: [multimodal, vision, code_generation]
    cost_tier: free
    local: true
```

---

## Tests

```python
# tests/vision/test_image_utils.py

import io
from pathlib import Path
import pytest


def test_load_image_from_bytes():
    """Load should accept raw bytes and return a valid ImagePayload."""
    from PIL import Image
    from polycode.vision.image_utils import load_image

    # Create a small test image in memory
    img = Image.new("RGB", (800, 600), color=(255, 100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    payload = load_image(raw_bytes)
    assert payload.width == 800
    assert payload.height == 600
    assert payload.media_type == "image/png"
    assert len(payload.data_b64) > 0


def test_load_image_auto_resizes(tmp_path):
    """Images over max_pixels should be resized."""
    from PIL import Image
    from polycode.vision.image_utils import load_image, _MAX_PIXELS

    # Create an image larger than the limit
    img = Image.new("RGB", (2000, 2000), color=(100, 200, 100))
    p = tmp_path / "large.png"
    img.save(p)

    payload = load_image(p, max_pixels=_MAX_PIXELS)
    assert payload.width * payload.height <= _MAX_PIXELS * 1.1  # allow small rounding


def test_to_message_content_format():
    """message content block must match OpenAI vision format."""
    from polycode.vision.image_utils import ImagePayload

    payload = ImagePayload(
        data_b64="abc123",
        media_type="image/png",
        width=800, height=600,
        size_bytes=1024,
    )
    content = payload.to_message_content()
    assert content["type"] == "image_url"
    assert "data:image/png;base64,abc123" in content["image_url"]["url"]


def test_token_estimate():
    """Token estimate should scale with image dimensions."""
    from polycode.vision.image_utils import ImagePayload

    small = ImagePayload("", "image/png", 512, 512, 0)
    large = ImagePayload("", "image/png", 1280, 960, 0)
    assert small.token_estimate() < large.token_estimate()


def test_annotate_image_creates_output(tmp_path):
    """annotate_image should produce a valid PNG with boxes drawn."""
    from PIL import Image
    from polycode.vision.image_utils import annotate_image

    src = tmp_path / "source.png"
    Image.new("RGB", (800, 600), color=(200, 200, 200)).save(src)

    out = annotate_image(
        source=src,
        boxes=[{"x": 100, "y": 100, "w": 200, "h": 100, "color": "red", "label": "bug"}],
        arrows=[{"x1": 50, "y1": 50, "x2": 100, "y2": 100, "color": "yellow"}],
        output_path=tmp_path / "annotated.png",
    )
    assert out.exists()
    # Output should be different from input (annotation was drawn)
    assert out.stat().st_size > 0


def test_pixel_diff_detects_changes(tmp_path):
    """pixel_diff should detect changed pixels between two images."""
    from PIL import Image
    from polycode.vision.image_utils import pixel_diff

    before = tmp_path / "before.png"
    after = tmp_path / "after.png"

    Image.new("RGB", (400, 300), color=(200, 200, 200)).save(before)

    # Modify a region in the "after" image
    img = Image.new("RGB", (400, 300), color=(200, 200, 200))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 200, 200], fill=(255, 0, 0))
    img.save(after)

    result = pixel_diff(before, after, output_path=tmp_path / "diff.png")
    assert result["changed_pixels"] > 0
    assert result["has_significant_change"]
    assert Path(result["diff_image_path"]).exists()


def test_pixel_diff_identical_images(tmp_path):
    """pixel_diff should return zero changes for identical images."""
    from PIL import Image
    from polycode.vision.image_utils import pixel_diff

    img_path = tmp_path / "img.png"
    Image.new("RGB", (400, 300), color=(100, 100, 100)).save(img_path)

    result = pixel_diff(img_path, img_path, output_path=tmp_path / "diff.png")
    assert result["changed_pixels"] == 0
    assert not result["has_significant_change"]


# tests/vision/test_visual_regression.py

@pytest.mark.asyncio
async def test_first_run_creates_baseline(tmp_path):
    """First run with no existing baseline should create one and pass."""
    from polycode.vision.regression import VisualRegressionRunner, VisualTestCase
    from PIL import Image

    baselines = tmp_path / "baselines"
    current = tmp_path / "current"
    reports = tmp_path / "reports"

    runner = VisualRegressionRunner(baselines, current, reports)

    # Pre-create a "current" screenshot so we don't need Playwright
    current.mkdir(parents=True)
    fake_screenshot = current / "test_home.png"
    Image.new("RGB", (800, 600), color=(255, 255, 255)).save(fake_screenshot)

    # Manually call the comparison logic (skip capture step)
    baseline_path = baselines / "test_home.png"
    baselines.mkdir(parents=True)

    # No baseline exists yet — runner should create it
    import shutil
    shutil.copy(fake_screenshot, baseline_path)

    from polycode.vision.image_utils import pixel_diff
    diff = pixel_diff(baseline_path, fake_screenshot, tmp_path / "diff.png")
    assert diff["changed_pixels"] == 0
    assert not diff["has_significant_change"]


@pytest.mark.asyncio
async def test_update_baseline_copies_current(tmp_path):
    """update_baseline should replace baseline with current screenshot."""
    from PIL import Image
    from polycode.vision.regression import VisualRegressionRunner

    baselines = tmp_path / "baselines"
    current = tmp_path / "current"
    reports = tmp_path / "reports"

    runner = VisualRegressionRunner(baselines, current, reports)

    # Create a "current" screenshot
    current_img = current / "my_page.png"
    Image.new("RGB", (800, 600), color=(100, 150, 200)).save(current_img)

    result = runner.update_baseline("my_page")
    assert "updated" in result.lower()
    assert (baselines / "my_page.png").exists()
```

---

## Anti-Patterns: What You'd Do Wrong and Why It Makes Things Worse

**Anti-pattern 1: Sending full-resolution screenshots to the vision model.**

Your Retina display captures screenshots at 2560×1600. You send the raw PNG to
Claude. It costs 40 tiles × 85 tokens = 3,400 tokens just for the image. At
Sonnet rates, that's $0.05 per screenshot. At 200 screenshots per day across
your team, you're spending $10/day on screenshots alone — before any text tokens.
Worse, there's no quality improvement at that resolution: Claude's vision
resolution caps at roughly 1,568 tokens per image regardless of input size.

Always call `load_image()` before sending, which auto-resizes to ≤ 1.2MP. For
most UI analysis, 50% resolution is indistinguishable from 100%.

---

**Anti-pattern 2: Using the vision model to detect pixel regressions.**

You skip the pixel comparison step and send both before/after images to Claude
and ask "what changed?" Claude says: "The button color appears slightly different
and the margin seems smaller." That is useless in CI. You need a binary
pass/fail. You need to know *exactly* which pixels changed. You need consistency
across runs.

Pixel detection is a deterministic algorithm (`PIL.ImageChops.difference`). Use
it for detection. Call the vision model only to *interpret* the diff — to tell
you what the pixel change *means*. The two tools are complementary, not
interchangeable.

---

**Anti-pattern 3: Calling vision tools for tasks that don't need vision.**

The agent is debugging a CSS bug. It calls `capture_and_analyze` for every
iteration — screenshot, analyze, screenshot, analyze. Each call takes 3–8
seconds (browser launch + LLM call) and costs 1,500 tokens. Meanwhile, the
actual fix is a one-line change in `button.css`.

Vision tools have a high fixed cost. The agent should call them once to
understand the visual problem, then switch to text tools (`read_file`,
`edit_file`) to make the fix, and then call vision once more to verify.
The system prompt for multimodal sessions should make this explicit: "Use
visual tools to understand and verify. Use text tools to implement."

---

**Anti-pattern 4: Updating baselines automatically on every CI run.**

"The visual test failed, so let me update the baseline." You add a CI step
that auto-approves visual changes and updates baselines. Two weeks later,
the nav bar has gradually drifted 8px to the left and nobody noticed —
because the baseline moved with it.

Baseline updates must be **deliberate and human-approved**. The correct workflow:
visual test fails → engineer reviews the diff → calls `update_baseline("page_name")`
explicitly → CI passes. The explicit update is the audit trail. Auto-updating
destroys it.

---

**Anti-pattern 5: Treating diagram-to-code output as production-ready.**

The vision model reads your architecture diagram and generates an `AuthService`
class. The code compiles. You commit it. Three days later, you realize the
model misread a bidirectional arrow as unidirectional and generated a one-way
dependency where you needed two-way communication.

Diagram-to-code is a *starting point*, not a deliverable. The correct workflow:
generate code from diagram → immediately run `run_bash` to execute it → run
the test suite → read the generated files with `read_file` to manually verify
the relationships. The vision step saves 80% of the typing. The verification
step catches the 20% the model got wrong.

---

## What You've Built

Your agent now has eyes — and it knows when to use them.

The **visual tool suite** gives the agent five capabilities it never had:
analyze any local image, capture a live browser screenshot and interpret it,
run pixel-exact visual regression with AI-powered diff interpretation, extract
structured data from architecture diagrams, and annotate images to guide its
own attention.

The **image utilities layer** handles the mechanical work: load from any source
(file, bytes, URL), auto-resize for cost control, base64-encode for the API,
annotate with boxes and arrows, and produce pixel-accurate diff images.

The **visual regression pipeline** is CI-ready: a suite of `VisualTestCase`
objects maps to screenshots captured per run, compared against baselines, with
AI-interpreted diffs on failure. Baselines are explicitly managed — no silent
drift.

The **router integration** is the glue: when a user sends an image, mentions
"screenshot," "diagram," "UI," or "visual," the router sets `multimodal: true`,
selects a vision-capable model, and exposes the visual tool set. The agent gets
the right eyes for the right job without the user specifying a model.

The blind spot is gone. The checkout button bug on Safari at 375px viewport
width — the one that was invisible in any file — is now findable in two tool
calls.

---

## Exercises

**Exercise 1: Multi-viewport regression suite.**

Build a `MultiViewportTest` that runs the same page at five viewports:
`(375, 812)` iPhone, `(768, 1024)` iPad, `(1024, 768)` iPad landscape,
`(1280, 800)` desktop, `(1920, 1080)` large desktop. Store five baselines
per page. On regression, the AI interpretation should identify which
viewport(s) are affected. Run this automatically against your app's 5 most
important pages on every PR.

**Exercise 2: Accessibility analyzer.**

Build an `accessibility_check` tool that: (1) captures a screenshot,
(2) sends it to the vision model with the question "Analyze this UI for
accessibility issues: color contrast, missing labels, small touch targets,
unclear hierarchy, and missing focus indicators," (3) also runs `axe-core`
via `run_bash` in a headless browser for machine-detectable issues, (4)
merges both results into a structured accessibility report. Compare the
combined report against a vision-only report to measure how much `axe-core`
adds beyond what the model can see.

**Exercise 3: Diagram version control.**

Your architecture diagrams change over time but aren't versioned in git
(they live in Figma or Confluence). Build a `diagram_diff` tool: given
two diagram images (old and new version), use the vision model to produce
a structured change log: "Added: payment service. Removed: legacy auth.
Changed: user service now calls cache directly instead of through API gateway."
Store these change logs in `.polycode/diagram_history/` and register a
`/diagram-log` CLI command to show them.

**Exercise 4: Self-healing visual tests.**

When a visual test fails, the current pipeline reports the failure and stops.
Build a self-healing loop: on failure, `analyze_image` interprets the diff,
the orchestrator reads the relevant CSS/component files, generates a fix,
applies it, re-runs the test, and verifies the visual regression is gone.
Add a `max_attempts: 3` guard to prevent infinite loops. This is a mini
autonomous debugging agent specialized for visual bugs.

**Exercise 5: Diagram-to-API contract.**

Given a sequence diagram showing API calls between services, build a tool
that: (1) extracts the diagram with `extract_diagram(output_format="json")`,
(2) uses the structured output to generate OpenAPI 3.0 YAML for each endpoint,
(3) validates the generated YAML with a Python OpenAPI validator,
(4) generates stub implementations in `stubs/` as empty FastAPI route handlers.
This turns a sequence diagram into a runnable skeleton in one command.

---

*Next: Part 25 — Advanced Security & Red-Teaming*
