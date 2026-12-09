"""Measure cold navigation and JS fetched by the production Overview route."""

import argparse
import json
import os
import statistics
import sys

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-js-kib", type=float)
    parser.add_argument("--max-ready-ms", type=float)
    args = parser.parse_args()
    readings = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
        )
        for _ in range(args.repeats):
            context = browser.new_context(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            page = context.new_page()
            page.on("pageerror", lambda error: print(error, file=sys.stderr))
            session = context.new_cdp_session(page)
            session.send("Performance.enable")
            page.goto(args.url, wait_until="domcontentloaded")
            page.get_by_text("API online", exact=True).wait_for()
            page.get_by_role("heading", name="Workspace activity").wait_for()
            page.locator(".js-plotly-plot").first.wait_for()
            page.wait_for_load_state("networkidle")
            item = page.evaluate("""
                () => ({
                    ready_ms: performance.now(),
                    fcp_ms: performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? 0,
                    react_commit_count: performance.getEntriesByType('measure').filter(r=>r.name.startsWith('lab:react:')).length,
                    react_work_ms: performance.getEntriesByType('measure').filter(r=>r.name.startsWith('lab:react:'))
                        .reduce((n,r)=>n+r.duration,0),
                    js_kib: performance.getEntriesByType('resource').filter(r=>r.name.split('?')[0].endsWith('.js'))
                        .reduce((n,r)=>n+r.encodedBodySize,0)/1024
                })
            """)
            item["script_ms"] = next(
                (
                    entry["value"] * 1000
                    for entry in session.send("Performance.getMetrics")["metrics"]
                    if entry["name"] == "ScriptDuration"
                ),
                0,
            )
            readings.append(item)
            context.close()
    result = {
        key: round(statistics.median(row[key] for row in readings), 2)
        for key in readings[0]
    }
    print(json.dumps({"median": result, "runs": readings}, indent=2))
    if args.max_js_kib:
        assert result["js_kib"] <= args.max_js_kib, result
    if args.max_ready_ms:
        assert result["ready_ms"] <= args.max_ready_ms, result


if __name__ == "__main__":
    main()
