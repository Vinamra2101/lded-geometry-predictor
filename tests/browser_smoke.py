"""Real-browser regression, figure export and responsive screenshot capture."""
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
    args=parser.parse_args()
    shots=ROOT/'assets/screenshots';shots.mkdir(parents=True,exist_ok=True)
    report={'screenshots':[],'checks':[],'javascript_errors':[]}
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
            page.get_by_role('combobox',name=label,exact=True).click()
            page.get_by_role('option',name=value,exact=True).click();ready()
        def numeric(label,value):
            field=page.get_by_role('spinbutton',name=label,exact=True)
            field.fill(str(value));field.press('Enter');ready()
        def values_match(values):
            shown=page.locator('[data-testid=stMetricValue]').all_inner_texts()
            expected=[f'{models[o].predict([values])[0]:.4f}' for o in TARGETS]
            assert shown==expected,(shown,expected)
        ready();values_match([df[c].median() for c in INPUTS])
        report['rendered_typography']=page.locator('.workspace-header h1, [data-testid=stMetricValue] p, [data-testid=stCaptionContainer] p').evaluate_all("els=>els.slice(0,12).map(e=>({text:e.innerText,font:getComputedStyle(e).fontSize,color:getComputedStyle(e).color,opacity:getComputedStyle(e).opacity}))")
        for values in [(150,120,24),(300,240,36),(225,180,30)]:
            for label,value in zip(['Laser power (W)','Scan speed (mm/min)','Powder feed rate (g/min)'],values): numeric(label,value)
            values_match(values)
        report['checks'].append('Displayed min/max/intermediate predictions match model APIs to four decimals')
        numeric('Laser power (W)',150);numeric('Scan speed (mm/min)',240);numeric('Powder feed rate (g/min)',24)
        assert page.locator('[data-testid=stMetricValue]').all_inner_texts()==['—']*3
        assert 'blocked' in page.locator('[data-testid=stAlert]').inner_text().lower()
        page.get_by_role('button',name='Reset inputs',exact=True).click();ready()
        values_match([df[c].median() for c in INPUTS])
        report['checks'].append('Domain blocking and reset')
        slider=page.locator('.st-key-parameter_power_W input[type=range]')
        slider.focus();slider.press('ArrowRight');ready()
        assert float(page.get_by_role('spinbutton',name='Laser power (W)',exact=True).input_value())==251
        page.get_by_role('button',name='Reset inputs',exact=True).click();ready()
        report['checks'].append('Slider and numeric input synchronization')
        tab('Model Evaluation')
        select('Output','Width');select('Features','Engineered feature (B)');select('Diagnostic model','GPR')
        assert page.locator('[data-testid=stPlotlyChart]').count()==2
        page.get_by_text('Feature comparison',exact=True).click();ready()
        select('Comparison metric','RMSE (mm)')
        tab('Process Analysis')
        select('Output','Penetration');select('Model','Random Forest');select('Features','Engineered feature (B)')
        select('X-axis','Powder feed rate (g/min)');select('Y-axis','Laser power (W)')
        page.get_by_role('slider').first.focus()
        page.get_by_role('slider').first.press('ArrowRight');ready()
        for section in ['Sensitivity','GPR uncertainty','Importance','SHAP','Correlation']:
            page.get_by_text(section,exact=True).click();ready()
            if section in ['Sensitivity','GPR uncertainty']: select('Varying input','Powder feed rate (g/min)')
            assert page.locator('[data-testid=stPlotlyChart]').count()==1
        report['checks'].append('Evaluation controls and all six process analysis sections')
        tab('Dataset');select('Source assignment','Imputed outputs')
        assert '2 of 32 rows shown' in page.get_by_text(re.compile('of 32 rows shown')).inner_text()
        select('Columns','All source columns');select('Source assignment','All rows')
        page.get_by_text('Filter parameter ranges',exact=True).click();ready()
        page.get_by_role('slider').first.focus()
        page.get_by_role('slider').first.press('ArrowRight');ready()
        with page.expect_download() as event:
            page.get_by_role('button',name='Export unchanged source CSV',exact=True).click()
        download=event.value
        assert Path(download.path()).read_bytes()==(ROOT/'data/dataset.csv').read_bytes()
        report['checks'].append('Dataset filtering and byte-identical CSV download')
        # Fresh browser contexts keep documentation screenshots at default settings.
        for width,height in [(1440,900),(1920,1080),(1280,800),(390,844)]:
            context=browser.new_context(viewport={'width':width,'height':height},device_scale_factor=1)
            capture=context.new_page();capture.on('pageerror',lambda e:report['javascript_errors'].append(str(e)))
            capture.goto(args.url);capture.get_by_text('Predicted geometry',exact=True).wait_for(timeout=180000)
            for label,name in [('Predictor','predictor'),('Model Evaluation','evaluation'),('Process Analysis','analysis'),('Dataset','dataset')]:
                capture.get_by_role('tab',name=label,exact=True).click();capture.wait_for_timeout(700)
                assert capture.locator('[data-testid=stException]').count()==0
                header=capture.locator('.workspace-header').bounding_box()
                assert header['y']>=0
                shell=capture.locator('.st-key-shell').bounding_box()
                assert shell['x']>=0 and shell['x']+shell['width']<=width+1
                path=shots/f'{name}-{width}x{height}.png'
                capture.screenshot(path=str(path));report['screenshots'].append(path.name)
                if width==390:
                    capture.locator('[data-testid=stMain]').evaluate('(el)=>el.scrollTop=el.scrollHeight')
                    capture.wait_for_timeout(300)
                    capture.screenshot(path=str(shots/f'{name}-mobile-detail.png'))
                    report['screenshots'].append(f'{name}-mobile-detail.png')
                    capture.locator('[data-testid=stMain]').evaluate('(el)=>el.scrollTop=0')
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
    (ROOT/'results/browser_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
