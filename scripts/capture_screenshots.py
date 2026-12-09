"""Capture the seeded workspace at 1920 × 1080 using a real Chromium browser."""

import argparse
import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("seed", type=Path, help="JSON output from scripts/seed_demo.py")
parser.add_argument("--url", default="http://127.0.0.1:3000")
parser.add_argument("--output", type=Path, default=Path("docs/screenshots"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
ids = json.loads(args.seed.read_text())
errors = []

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
    )
    page = browser.new_page(
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1,
        reduced_motion="reduce",
    )
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "response",
        lambda response: (
            errors.append(f"{response.status} {response.url}")
            if response.status >= 400 and "/api/" in response.url
            else None
        ),
    )

    def visit(path, title):
        page.goto(f"{args.url}/#{path}")
        expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible(
            timeout=15000
        )
        expect(page.get_by_text("API online", exact=True)).to_be_visible(timeout=15000)

    def shot(name, locator=None, plot=False):
        if locator:
            expect(locator.first).to_be_visible(timeout=20000)
        if plot:
            expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=20000)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=args.output / f"{name}.png", animations="disabled")
        print(name, flush=True)

    def select(label, value):
        page.locator("label.field").filter(
            has=page.get_by_text(label, exact=True)
        ).locator("select").select_option(value, timeout=10000)

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    visit("overview", "Overview")
    shot(
        "overview-dark",
        page.get_by_role("heading", name="Workspace activity"),
        plot=True,
    )
    click("Toggle theme")
    shot("overview-light", plot=True)
    click("Toggle theme")

    visit("datasets", "Dataset explorer")
    page.locator("select").first.select_option(ids["dataset"])
    shot(
        "dataset-explorer",
        page.get_by_role("heading", name="Column profile"),
        plot=True,
    )
    click("Version history")
    shot("dataset-versions", page.get_by_role("heading", name="Version lineage"))
    visit("prepare", "Data preparation")
    select("Dataset", ids["dataset"])
    select("Operation", "clip")
    select("Column", "pressure_bar")
    page.get_by_label("Value", exact=False).fill("[2, 4]")
    click("Add operation")
    click("Preview changes")
    shot("data-preparation", page.get_by_role("heading", name="Preview", exact=True))

    visit("train", "Training workspace")
    select("Dataset", ids["dataset"])
    page.get_by_role("button", name="3 Features").click()
    select("Target column", "maintenance_due")
    shot(
        "training-workspace",
        page.get_by_role("heading", name="Features and preprocessing"),
    )

    visit("experiments", "Experiments")
    shot("experiment-history", page.get_by_text("Logistic baseline", exact=True))
    click("Leaderboard")
    binary_group = (
        page.locator("select").first.locator("option").filter(has_text="Binary ·")
    )
    expect(binary_group.first).to_be_attached(timeout=10000)
    page.locator("select").first.select_option(
        value=binary_group.first.get_attribute("value")
    )
    shot(
        "model-leaderboard",
        page.get_by_role("heading", name="Cross-validation leaderboard"),
        plot=True,
    )
    click("Compare runs")
    page.get_by_label("Logistic baseline", exact=True).check()
    page.get_by_label("Random forest", exact=True).check()
    shot("experiment-comparison", page.get_by_text("Comparable", exact=True), plot=True)

    visit("ablation", "Ablation Lab")
    select("Baseline experiment", ids["baseline"])
    select("Saved variants", ids["ablation"])
    shot("ablation-lab", page.get_by_text("Comparable", exact=True), plot=True)

    visit(f"experiment/{ids['baseline']}", "Logistic baseline")
    click("Error analysis")
    shot("error-analysis", page.get_by_role("heading", name="Evaluation samples"))

    visit("explain", "Explainability")
    select("Experiment", ids["baseline"])
    select("Saved jobs", ids["explanation"])
    shot(
        "shap-explainability",
        page.get_by_role("heading", name="Global SHAP importance"),
        plot=True,
    )

    visit("optimize", "Optuna optimization")
    select("Cross-validation baseline", ids["baseline"])
    select("Saved jobs", ids["optimization"])
    shot(
        "optuna-optimization",
        page.get_by_role("heading", name="Study results"),
        plot=True,
    )

    visit(f"experiment/{ids['clustering']}", "Operating conditions")
    expect(
        page.get_by_role("heading", name="PCA embedding", exact=True)
    ).to_be_visible()
    page.get_by_role(
        "heading", name="PCA embedding", exact=True
    ).scroll_into_view_if_needed()
    shot("clustering", plot=True)

    visit("models", "Model registry")
    shot("model-registry", page.get_by_text("Maintenance classifier", exact=True))

    visit(f"predict/{ids['model']}", "Prediction playground")
    page.get_by_label("temperature_c", exact=False).fill("62")
    page.get_by_label("pressure_bar", exact=False).fill("3.4")
    page.get_by_label("vibration_mm_s", exact=False).fill("0.39")
    page.get_by_label("load_pct", exact=False).fill("74")
    page.get_by_label("line", exact=False).fill("North")
    page.get_by_label("shift", exact=False).fill("Morning")
    click("Predict row")
    shot("prediction-playground", page.get_by_text("Latency ms", exact=True), plot=True)

    page.set_viewport_size({"width": 390, "height": 844})
    visit("overview", "Overview")
    expect(page.get_by_role("heading", name="Workspace activity")).to_be_attached()
    width = page.evaluate("document.documentElement.scrollWidth")
    assert width == 390, f"Mobile layout overflows: {width}"
    shot("overview-mobile")
    browser.close()

if errors:
    raise RuntimeError("\n".join(errors))
