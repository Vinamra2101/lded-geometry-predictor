"""Real-browser regression, figure export and responsive layout checks."""
from pathlib import Path
import argparse
import json
import sys
import re
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.preprocessing import load_dataset, INPUTS, TARGETS
from src.models import make_model
from src.prediction import best_rows
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--channel',default=None)
    parser.add_argument('--url',default='http://127.0.0.1:8501')
    parser.add_argument('--update-predictor-screenshot',action='store_true')
    parser.add_argument('--update-evaluation-screenshot',action='store_true')
    parser.add_argument('--update-analysis-screenshot',action='store_true')
    args=parser.parse_args()
    report={'checks':[],'javascript_errors':[]}
    df=load_dataset();winners=best_rows(pd.read_csv(ROOT/'results/model_metrics.csv'))
    models={r.output:make_model(r.model,r.approach,r.output).fit(df[INPUTS].to_numpy(),df[TARGETS[r.output]]) for _,r in winners.iterrows()}
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,channel=args.channel)
        page=browser.new_page(viewport={'width':1440,'height':900},device_scale_factor=1)
        page.on('pageerror',lambda e:report['javascript_errors'].append(str(e)))
        page.goto(args.url);page.get_by_text('Predicted geometry',exact=True).wait_for(timeout=180000)
        def ready():
            page.wait_for_timeout(450)
            page.locator('[data-testid=stStatusWidget]').wait_for(state='hidden',timeout=180000)
            assert page.locator('[data-testid=stException]').count()==0
        def tab(name):
            page.get_by_role('tab',name=name,exact=True).click();ready()
        def select(label,value):
            control=page.get_by_role('combobox',name=label,exact=True)
            control.click()
            if control.get_attribute('aria-expanded')=='false': control.press('ArrowDown')
            page.get_by_role('option',name=value,exact=True).click();ready()
        def numeric(label,value):
            field=page.get_by_role('spinbutton',name=label,exact=True)
            field.fill(str(value));field.press('Enter');ready()
        def values_match(values):
            shown=page.locator('[data-testid=stMetricValue]').all_inner_texts()
            expected=[f'{models[o].predict([values])[0]:.3f}' for o in TARGETS]
            assert shown==expected,(shown,expected)
        ready();values_match([250.,180.,30.])
        assert page.get_by_role('slider').count()==0
        assert page.get_by_text('Cross-section schematic',exact=True).count()==1
        caption=page.get_by_text('Cross-section schematic',exact=True).bounding_box()
        assert caption['y']+caption['height']<=900
        for label,low,high in [('Laser power (W)',150,300),('Scan speed (mm/min)',120,240),('Powder feed rate (g/min)',24,36)]:
            field=page.get_by_role('spinbutton',name=label,exact=True)
            assert float(field.get_attribute('min'))==low and float(field.get_attribute('max'))==high
        if args.update_predictor_screenshot:
            page.screenshot(path=str(ROOT/'assets/screenshots/predictor-1440x900.png'))
        for values in [(150,120,24),(300,240,36),(225,180,30)]:
            for label,value in zip(['Laser power (W)','Scan speed (mm/min)','Powder feed rate (g/min)'],values): numeric(label,value)
            values_match(values)
        report['checks'].append('Displayed min/max/intermediate predictions match model APIs to three decimals')
        numeric('Laser power (W)',150);numeric('Scan speed (mm/min)',240);numeric('Powder feed rate (g/min)',24)
        assert page.locator('[data-testid=stMetricValue]').all_inner_texts()==['—']*3
        assert page.locator('[data-testid=stAlert]').inner_text()=='Input combination outside the modelled range.'
        page.get_by_role('button',name='Reset',exact=True).click();ready()
        values_match([250.,180.,30.])
        report['checks'].append('Domain blocking and reset')
        tab('Model Evaluation')
        assert page.get_by_role('combobox').filter(visible=True).count()==3
        assert page.get_by_text('32 held-out predictions per model.',exact=True).count()==1
        if args.update_evaluation_screenshot:
            page.screenshot(path=str(ROOT/'assets/screenshots/evaluation-1440x900.png'))
        for output in ['Height','Width','Penetration depth']:
            select('Output',output)
        for features in ['Raw inputs','Engineered features']:
            select('Features',features)
        for model in ['Linear Regression','Polynomial Regression','Random Forest','SVR','GPR','XGBoost']:
            select('Model',model)
            assert page.locator('[data-testid=stPlotlyChart]:visible').count()==2
        page.get_by_text('Feature comparison',exact=True).click();ready()
        page.locator('[data-testid=stMain]').evaluate('(element)=>element.scrollTop=element.scrollHeight');ready()
        for metric in ['R²','MAE (mm)','RMSE (mm)']:
            select('Metric',metric)
        assert page.locator('[data-testid=stPlotlyChart]:visible').count()==3
        with page.expect_download() as event:
            page.get_by_role('button',name='Download metrics',exact=True).click()
        exported=pd.read_csv(event.value.path())
        expected_metrics=pd.read_csv(ROOT/'results/model_metrics.csv')
        pd.testing.assert_frame_equal(exported,expected_metrics,rtol=1e-12,atol=1e-15)
        report['checks'].append('Model Evaluation selectors, feature comparison and complete metrics CSV')
        tab('Process Analysis')
        if args.update_analysis_screenshot:
            page.wait_for_timeout(1500)  # Allow the WebGL surface to finish rendering.
            page.screenshot(path=str(ROOT/'assets/screenshots/analysis-1440x900.png'))
        select('Output','Penetration depth');select('Model','Random Forest');select('Features','Engineered features')
        select('X-axis','Powder feed rate (g/min)');select('Y-axis','Laser power (W)')
        numeric('Fixed scan speed (mm/min)',180)
        for section in ['Sensitivity','Feature importance','Correlation']:
            page.get_by_text(section,exact=True).click();ready()
            if section=='Sensitivity':
                select('Varying parameter','Powder feed rate (g/min)')
                numeric('Laser power (W)',275)
                numeric('Scan speed (mm/min)',180)
            assert page.locator('[data-testid=stPlotlyChart]').count()==1
        report['checks'].append('All four Process Analysis views and isolated numerical controls')
        tab('Dataset')
        assert page.get_by_text('32 observations | 3 inputs | 3 outputs',exact=True).count()==1
        assert page.get_by_role('combobox').count()==0
        page.get_by_text('Filter parameter ranges',exact=True).click();ready()
        page.get_by_role('slider').first.focus()
        page.get_by_role('slider').first.press('ArrowRight');ready()
        assert 'of 32 observations shown' in page.get_by_text(re.compile('of 32 observations shown')).inner_text()
        with page.expect_download() as event:
            page.get_by_role('button',name='Download CSV',exact=True).click()
        download=event.value
        exported=pd.read_csv(download.path())
        assert list(exported.columns)==['Laser power (W)','Scan speed (mm/min)','Powder feed rate (g/min)',
                                        'Height (mm)','Width (mm)','Penetration depth (mm)']
        pd.testing.assert_frame_equal(exported.set_axis(INPUTS+list(TARGETS.values()),axis=1),
                                      df[INPUTS+list(TARGETS.values())],check_exact=True)
        page.get_by_role('button',name='Data provenance and limitations',exact=True).click();ready()
        assert page.get_by_text('Data provenance and limitations',exact=True).count()>=1
        page.keyboard.press('Escape');ready()
        report['checks'].append('Dataset filtering and six-column CSV with full-precision training values')
        # Fresh contexts check each viewport with default settings.
        for width,height in [(1440,900),(1920,1080),(1280,800),(390,844)]:
            context=browser.new_context(viewport={'width':width,'height':height},device_scale_factor=1)
            capture=context.new_page();capture.on('pageerror',lambda e:report['javascript_errors'].append(str(e)))
            capture.goto(args.url);capture.get_by_text('Predicted geometry',exact=True).wait_for(timeout=180000)
            for label in ['Predictor','Model Evaluation','Process Analysis','Dataset']:
                capture.get_by_role('tab',name=label,exact=True).click();capture.wait_for_timeout(700)
                assert capture.locator('[data-testid=stException]').count()==0
                header=capture.locator('.workspace-header').bounding_box()
                assert header['y']>=0
                shell=capture.locator('.st-key-shell').bounding_box()
                assert shell['x']>=0 and shell['x']+shell['width']<=width+1
            context.close()
        report['checks'].append('All pages at 1440×900, 1920×1080, 1280×800 and 390×844; no workspace overflow')
        tab('Predictor')
        chart=page.locator('[data-testid=stPlotlyChart]').first
        chart.hover()
        with page.expect_download() as event:
            page.get_by_role('button',name='Download plot',exact=True).click()
        downloaded=event.value
        assert '<svg' in Path(downloaded.path()).read_text()[:1000]
        report['checks'].append('SVG figure export downloaded and inspected')
        assert not report['javascript_errors'],report['javascript_errors']
        browser.close()
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
