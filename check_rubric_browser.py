"""Optional browser evidence: pip install playwright; playwright install chromium.
Use system chromium when present. Tests actual offline page, not a mocked interface.
"""
from pathlib import Path
import json,shutil,re
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/rubric_evidence';OUT.mkdir(exist_ok=True)
results=[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which('chromium'),headless=True,args=['--no-sandbox','--allow-file-access-from-files'])
    page=browser.new_page(viewport={'width':1360,'height':1000},accept_downloads=True);errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content((ROOT/'outputs/portfolio/Decision_Studio_OFFLINE.html').read_text());page.wait_for_selector('#metrics .metric')
    def snap(name):
        page.locator('#controls').scroll_into_view_if_needed();page.screenshot(path=str(OUT/(name+'.png')))
    def plan(name,budget):
        metrics=page.locator('#metrics .metric strong').all_text_contents();ids=page.locator('#rows tr td:first-child').all_text_contents();cost=float(re.sub(r'[^0-9.]','',metrics[1]));assert len(ids)==int(metrics[0]);assert len(set(ids))==len(ids);assert cost<=budget+1
        result=dict(case=name,budget=budget,roof_count=len(ids),displayed_cost_usd=cost,displayed_npv=metrics[2],unique_buildings=True,within_budget=True,status=page.locator('#status').inner_text());results.append(result);return ids,metrics
    orig=plan('ordinary_default',500000);assert orig[0];snap('01_default')
    page.locator('#small').click();small=plan('ordinary_250k',250000);assert small[0] and small!=orig;snap('02_small')
    page.locator('#reset').click();assert plan('repeat_default',500000)==orig
    page.locator('#large').click();large=plan('demanding_2m',2000000);assert len(large[0])>len(orig[0]);snap('03_large')
    # failure cause 1: user enters invalid financial input
    page.locator('#budget_usd').fill('-1');page.locator('#run').click();assert page.locator('#error').inner_text();assert page.locator('#metrics .metric strong').all_text_contents()==large[1];assert page.locator('#download').is_disabled();snap('04_invalid_preserved');results.append(dict(case='invalid_budget',preserved_previous_plan=True,export_disabled=True,warning=page.locator('#error').inner_text()))
    # failure cause 2: model scope, a custom plan has no simultaneous simulation
    page.locator('#small').click();assert 'joint simulation unavailable' in page.locator('#status').inner_text();assert 'fixed default scenario' in page.locator('h2').all_text_contents()[3].lower();snap('05_unsupported_joint');results.append(dict(case='unsupported_custom_joint',isolated_plan_available=True,explicit_warning=page.locator('#status').inner_text(),fixed_reference_distinguished=True))
    # constrained/empty plan
    page.locator('#budget_usd').fill('0');page.locator('#run').click();assert not plan('zero_budget',0)[0];assert 'budget is zero' in page.locator('#status').inner_text();snap('06_zero_budget')
    page.locator('#strict').click();assert not plan('zero_electricity_value',500000)[0];assert 'No feasible' in page.locator('#status').inner_text();snap('07_no_feasible')
    page.locator('#reset').click();assert plan('reset_after_failures',500000)==orig
    with page.expect_download() as d:page.locator('#download').click()
    path=OUT/'default_export_SIMULATED.csv';d.value.save_as(path);assert len(path.read_text().splitlines())==len(orig[0])+1
    assert page.locator('#modelComparison .metric').count()==3;assert not errors,errors
    browser.close()
(OUT/'browser_results.json').write_text(json.dumps(dict(browser='Chromium',local_file_navigation=False, loading_method='Chromium set_content; file URLs blocked by container policy',actual_browser=True,results=results,javascript_errors=errors,export_rows=len(orig[0])),indent=2)+'\n');print(json.dumps(results,indent=2))
