"""Capture the EDA Studio from a running app using a deterministic demonstration dataset."""

import argparse
import io
import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from playwright.sync_api import expect, sync_playwright


def sample_data():
    rng = np.random.default_rng(54)
    days = 94
    total = days * 3
    indices = np.arange(total)
    base = 0.09 + indices * 0.000095 + np.sin(indices / 9) * 0.013
    values = base + rng.normal(0, 0.003, total)
    frame = pd.DataFrame(
        {
            "timestamp": np.repeat(
                pd.date_range("2025-03-01", periods=days).astype(str), 3
            ),
            "provider": np.tile(
                ["Juniper Cloud", "Northwind", "Orbital Compute"], days
            ),
            "region": np.array(["eu-central-1", "us-east-1", "ap-south-1"])[
                indices // 9 % 3
            ],
            "sku": np.where(indices % 7 == 0, "compute-pro", "compute-standard"),
            "price_usd": values,
            "open": values * (1 + rng.normal(0, 0.015, total)),
            "close": values,
            "volume": rng.uniform(10, 200, total).round(2),
            "utilization_pct": rng.normal(73, 9, total).clip(10, 100).round(2),
            "latency_ms": rng.lognormal(3.6, 0.25, total).round(2),
            "high_cost": np.where(values > 0.106, "above baseline", "within baseline"),
        }
    )
    frame["high"] = frame[["open", "close"]].max(axis=1) + rng.uniform(
        0.002, 0.01, total
    )
    frame["low"] = frame[["open", "close"]].min(axis=1) - rng.uniform(
        0.002, 0.01, total
    )
    frame.loc[::31, "utilization_pct"] = np.nan
    frame.loc[::44, "latency_ms"] = np.nan
    return frame


def seed(api):
    frame = sample_data()
    with httpx.Client(base_url=api, timeout=30, trust_env=False) as client:
        response = client.post(
            "/datasets",
            files={
                "file": (
                    "cloud-rate-observations.csv",
                    io.BytesIO(frame.to_csv(index=False).encode()),
                    "text/csv",
                )
            },
        )
        response.raise_for_status()
        return response.json()


def capture(args):
    dataset = seed(args.api)
    args.output.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 1040},
            reduced_motion="reduce",
            device_scale_factor=1,
        )
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{args.frontend}/#eda/{dataset['id']}.{dataset['current']}")
        expect(page.get_by_role("heading", name="Recommended charts")).to_be_visible(
            timeout=20000
        )
        page.screenshot(path=args.output / "eda-overview.png", animations="disabled")
        nav = page.get_by_role("navigation", name="EDA analysis sections")

        def view(name):
            nav.get_by_role("button", name=name, exact=True).click()

        def chart(name):
            page.get_by_role("button", name=name, exact=True).click()
            expect(page.locator(".eda-figure .js-plotly-plot")).to_be_visible(
                timeout=15000
            )
            expect(
                page.locator(".eda-figure").get_by_role(
                    "heading", name=name, exact=True
                )
            ).to_be_visible()

        view("Bivariate")
        chart("Scatter plot")
        page.get_by_label("Group / color").select_option("provider")
        page.get_by_role("button", name="Apply chart", exact=True).click()
        expect(
            page.locator(".legendtext").filter(has_text="Juniper Cloud")
        ).to_be_visible()
        page.screenshot(
            path=args.output / "eda-chart-builder.png",
            animations="disabled",
            full_page=True,
        )
        page.get_by_role("button", name="Add to dashboard", exact=True).click()
        view("Price & Finance")
        chart("Candlestick")
        page.screenshot(
            path=args.output / "eda-price-analysis.png",
            animations="disabled",
            full_page=True,
        )
        page.get_by_role("button", name="Add to dashboard", exact=True).click()
        view("Saved Dashboards")
        page.get_by_label("Dashboard name").fill("Cloud rate analysis")
        page.get_by_role("button", name="Save dashboard", exact=True).click()
        expect(
            page.get_by_role("status").filter(has_text="Dashboard saved")
        ).to_be_visible()
        page.get_by_role("button", name="Toggle theme").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
        expect(page.locator(".eda-figure .js-plotly-plot")).to_have_count(2)
        page.screenshot(
            path=args.output / "eda-dashboard-light.png",
            animations="disabled",
            full_page=True,
        )
        context.close()
        browser.close()
    if errors:
        raise RuntimeError("\n".join(errors))
    print(f"Captured EDA screenshots in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", default="http://127.0.0.1:3000")
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--output", type=Path, default=Path("docs/screenshots"))
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
