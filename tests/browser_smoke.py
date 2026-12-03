"""Real-browser regression, graph interaction and responsive layout checks."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

# Direct execution puts tests/ rather than the project root on sys.path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import make_model
from src.prediction import best_rows
from src.preprocessing import INPUTS, TARGETS, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--channel', default=None)
    parser.add_argument('--url', default='http://127.0.0.1:8501')
    parser.add_argument(
        '--update-predictor-screenshot',
        action='store_true',
    )
    parser.add_argument(
        '--update-evaluation-screenshot',
        action='store_true',
    )
    parser.add_argument(
        '--update-analysis-screenshot',
        action='store_true',
    )
    args = parser.parse_args()
    report = {'checks': [], 'javascript_errors': []}
    df = load_dataset()
    winners = best_rows(pd.read_csv(ROOT / 'results/model_metrics.csv').query(
        "approach == 'A'"
    ))
    models = {}
    for _, winner in winners.iterrows():
        models[winner.output] = make_model(
            winner.model, winner.approach, winner.output
        ).fit(df[INPUTS].to_numpy(), df[TARGETS[winner.output]])
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, channel=args.channel
        )
        page = browser.new_page(
            viewport={'width': 1440, 'height': 900},
            device_scale_factor=1,
        )
        page.on(
            'pageerror',
            lambda error: report['javascript_errors'].append(str(error)),
        )
        page.goto(args.url)
        page.get_by_text('Predicted geometry', exact=True).wait_for(
            timeout=180000,
        )

        def ready():
            page.wait_for_timeout(450)
            page.locator('[data-testid=stStatusWidget]').wait_for(
                state='hidden',
                timeout=180000,
            )
            assert page.locator('[data-testid=stException]').count() == 0

        def tab(name):
            page.get_by_role('tab', name=name, exact=True).click()
            ready()

        def select(label, value):
            control = page.get_by_role('combobox', name=label, exact=True)
            control.click()
            if control.get_attribute('aria-expanded') == 'false':
                control.press('ArrowDown')
            page.get_by_role('option', name=value, exact=True).click()
            ready()

        def numeric(label, value):
            field = page.get_by_role('spinbutton', name=label, exact=True)
            field.fill(str(value))
            field.press('Enter')
            ready()

        def values_match(values):
            shown = page.locator(
                '[data-testid=stMetricValue]'
            ).all_inner_texts()
            expected = [
                f'{models[output].predict([values])[0]:.3f}'
                for output in TARGETS
            ]
            assert shown == expected, (shown, expected)

        def graph_controls_hidden():
            for chart in page.locator('[data-testid=stPlotlyChart]').all():
                chart.hover()
                assert chart.locator('.modebar:visible').count() == 0
            assert page.locator(
                '[data-testid=stElementToolbar]:visible'
            ).count() == 0

        ready()
        assert page.get_by_role(
            'heading', name='L-DED Geometry Predictor — Ti6Al4V', exact=True
        ).is_visible()
        assert page.get_by_text(
            'Grade 5 Titanium Alloy | Single-track deposition', exact=True
        ).is_visible()
        graph_controls_hidden()
        values_match([250.0, 180.0, 30.0])
        assert page.get_by_role('slider').count() == 0
        assert (
            page.get_by_text('Cross-section schematic', exact=True).count()
            == 1
        )
        caption = page.get_by_text(
            'Cross-section schematic', exact=True
        ).bounding_box()
        assert caption['y'] + caption['height'] <= 900
        for label, low, high in [
            ('Laser power (W)', 150, 300),
            ('Scan speed (mm/min)', 120, 240),
            ('Powder feed rate (g/min)', 24, 36),
        ]:
            field = page.get_by_role('spinbutton', name=label, exact=True)
            assert (
                float(field.get_attribute('min')) == low
                and float(field.get_attribute('max')) == high
            )
        if args.update_predictor_screenshot:
            page.screenshot(
                path=str(ROOT / 'assets/screenshots/predictor-1440x900.png'),
            )
        for values in [(150, 120, 24), (300, 240, 36), (225, 180, 30)]:
            for label, value in zip(
                [
                    'Laser power (W)',
                    'Scan speed (mm/min)',
                    'Powder feed rate (g/min)',
                ],
                values,
            ):
                numeric(label, value)
            values_match(values)
        report['checks'].append(
            'Displayed min/max/intermediate predictions '
            'match model APIs to three decimals',
        )
        numeric('Laser power (W)', 150)
        numeric('Scan speed (mm/min)', 240)
        numeric('Powder feed rate (g/min)', 24)
        assert (
            page.locator('[data-testid=stMetricValue]').all_inner_texts()
            == ['—'] * 3
        )
        assert (
            page.locator('[data-testid=stAlert]').inner_text()
            == 'Input combination outside the modelled range.'
        )
        page.get_by_role('button', name='Reset', exact=True).click()
        ready()
        values_match([250.0, 180.0, 30.0])
        report['checks'].append('Domain blocking and reset')
        tab('Model Evaluation')
        assert page.locator('[data-testid=stDataFrame]').count() == 0
        assert page.locator('.scientific-table tbody tr').count() == 6
        assert page.get_by_role('heading', name='Model performance').is_visible()
        assert page.get_by_role('combobox').filter(visible=True).count() == 2
        assert (
            page.get_by_text(
                '32 held-out predictions per model.',
                exact=True,
            ).count()
            == 1
        )
        if args.update_evaluation_screenshot:
            page.screenshot(
                path=str(ROOT / 'assets/screenshots/evaluation-1440x900.png'),
            )
        for output in ['Height', 'Width', 'Penetration depth']:
            select('Output', output)
        for model in [
            'Linear Regression',
            'Polynomial Regression',
            'Random Forest',
            'SVR',
            'GPR',
            'XGBoost',
        ]:
            select('Model', model)
            assert (
                page.locator('[data-testid=stPlotlyChart]:visible').count()
                == 2
            )
        assert page.get_by_role('button', name='Download metrics').count() == 0
        graph_controls_hidden()
        # Plotly receives pointer movement through its transparent drag layer.
        page.locator('.scatterlayer .trace.scatter .point').first.hover(force=True)
        page.locator('.hoverlayer .hovertext').first.wait_for(state='visible')
        report['checks'].append(
            'Model Evaluation selectors and numerical hover; no download',
        )
        tab('Process Analysis')
        if args.update_analysis_screenshot:
            page.wait_for_timeout(1500)
            page.screenshot(
                path=str(ROOT / 'assets/screenshots/analysis-1440x900.png'),
            )
        select('Output', 'Penetration depth')
        select('Model', 'Random Forest')
        select('X-axis', 'Powder feed rate (g/min)')
        select('Y-axis', 'Laser power (W)')
        numeric('Fixed scan speed (mm/min)', 180)
        graph_controls_hidden()
        surface = page.locator('.js-plotly-plot').first
        camera_before = surface.evaluate(
            'plot => JSON.stringify(plot._fullLayout.scene.camera)'
        )
        box = surface.bounding_box()
        start_x = box['x'] + box['width'] * 0.45
        start_y = box['y'] + box['height'] * 0.4
        page.mouse.move(start_x, start_y)
        page.mouse.down()
        page.mouse.move(start_x + 60, start_y + 30, steps=12)
        page.mouse.up()
        page.wait_for_timeout(300)
        assert surface.evaluate(
            'plot => JSON.stringify(plot._fullLayout.scene.camera)'
        ) != camera_before
        for section in ['Sensitivity', 'Feature importance', 'Correlation']:
            page.get_by_text(section, exact=True).click()
            ready()
            if section == 'Sensitivity':
                select('Varying parameter', 'Powder feed rate (g/min)')
                numeric('Laser power (W)', 275)
                numeric('Scan speed (mm/min)', 180)
            assert page.locator('[data-testid=stPlotlyChart]').count() == 1
            graph_controls_hidden()
        report['checks'].append(
            'All four Process Analysis views; direct 3D rotation without toolbars',
        )
        tab('Dataset')
        assert page.locator('[data-testid=stDataFrame]').count() == 0
        assert page.locator('.scientific-table tbody tr').count() == 32
        assert page.get_by_text('Dataset', exact=True).count() == 1  # Tab only.
        assert page.get_by_text(
            '32 observations | 3 inputs | 3 outputs', exact=True
        ).count() == 0
        assert page.get_by_role('combobox').count() == 0
        assert page.get_by_role('slider').count() == 0
        assert page.get_by_text('Filter parameter ranges', exact=True).count() == 0
        assert page.get_by_role('button', name='Download CSV').count() == 0
        assert page.locator('[role=tabpanel] button').count() == 0
        assert page.locator('[data-testid=stCaptionContainer]').count() == 0
        assert page.locator('.scientific-table th, .scientific-table td').evaluate_all(
            'cells => cells.every(cell => getComputedStyle(cell).textAlign === "center")'
        )
        report['checks'].append(
            'All 32 observations in a centred six-column table; no dataset controls',
        )
        viewports = [(1440, 900), (1920, 1080), (1280, 800), (390, 844)]
        for width, height in viewports:
            context = browser.new_context(
                viewport={'width': width, 'height': height},
                device_scale_factor=1,
            )
            capture = context.new_page()
            capture.on(
                'pageerror',
                lambda error: report['javascript_errors'].append(str(error)),
            )
            capture.goto(args.url)
            capture.get_by_text('Predicted geometry', exact=True).wait_for(
                timeout=180000,
            )
            for label in [
                'Predictor',
                'Model Evaluation',
                'Process Analysis',
                'Dataset',
            ]:
                capture.get_by_role('tab', name=label, exact=True).click()
                capture.wait_for_timeout(700)
                exceptions = capture.locator('[data-testid=stException]')
                assert exceptions.count() == 0
                header = capture.locator('.workspace-header').bounding_box()
                assert header['y'] >= 0
                for element in capture.locator('.workspace-header > *').all():
                    bounds = element.bounding_box()
                    assert bounds['x'] >= 0
                    assert bounds['x'] + bounds['width'] <= width + 1
                shell = capture.locator('.st-key-shell').bounding_box()
                assert (
                    shell['x'] >= 0
                    and shell['x'] + shell['width'] <= width + 1
                )
            context.close()
        report['checks'].append(
            'All pages at 1440×900, 1920×1080, 1280×800 and 390×844; '
            'no workspace overflow',
        )
        tab('Predictor')
        graph_controls_hidden()
        assert not report['javascript_errors'], report['javascript_errors']
        browser.close()
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
