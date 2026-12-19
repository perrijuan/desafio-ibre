import csv,os
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import Select
from selenium.webdriver.common.by import By
os.environ['SE_OFFLINE']='true'
os.environ['SE_AVOID_STATS']='true'
def ler(nome):
    with open(nome,encoding="utf8") as f:return list(csv.DictReader(f))
ranking=ler('ranking.csv')
notas={(r['consulta'],r['id'],r['shots']):r for r in ler('juiz.csv')} if Path('juiz.csv').exists() and 'Notas do Qwen' in Path('painel.html').read_text(encoding='utf8') else {}
opts=webdriver.ChromeOptions()
base=Path(os.getenv("BROWSER_DIR","/opt/ibre-browser"))
opts.binary_location=str(base/('chrome-headless-shell-win64/chrome-headless-shell.exe' if os.name=='nt' else 'chrome-headless-shell-linux64/chrome-headless-shell'))
opts.add_argument('--headless')
opts.add_argument('--disable-background-networking')
opts.add_argument('--disable-gpu')
opts.add_argument('--window-size=1200,1400')
service=Service(str(base/('chromedriver-win64/chromedriver.exe' if os.name=='nt' else 'chromedriver-linux64/chromedriver')))
with webdriver.Chrome(service=service,options=opts) as browser:
    browser.get(Path('painel.html').resolve().as_uri())
    total=0
    for i,q in enumerate(dict.fromkeys(r['consulta'] for r in ranking)):
        Select(browser.find_element(By.ID,'q')).select_by_index(i)
        for m in ('BM25','E5','RRF','Final'):
            Select(browser.find_element(By.ID,'m')).select_by_visible_text(m)
            cards=browser.find_elements(By.CSS_SELECTOR,'.grupo:not([hidden]) article')
            ref=[r for r in ranking if r['metodo']==m and r['consulta']==q]
            assert len(cards)==len(ref)==3
            for card,r in zip(cards,ref):
                assert card.is_displayed() and card.get_attribute('data-id')==r['id']
                texto=card.text
                assert r['score'] in texto and r['titulo'] in texto
                if notas:
                    for n in ('3','5'):
                        x=notas[q,r['id'],n]
                        assert f"{n} exemplos · {x['nota']}/3" in texto and ' '.join(x['motivo'].split()) in ' '.join(texto.split())
                total+=1
    print('Cartões verificados',total,'pares com duas notas',len(notas)//2)

    browser.get(Path("respostas.html").resolve().as_uri())
    assert len(browser.find_elements(By.CSS_SELECTOR,"#p3 h3"))==4
    assert len(browser.find_elements(By.CSS_SELECTOR,"#p3 li"))==12
    for case in ("p1","p2","p3","p4"):
        assert browser.find_element(By.ID,case).is_displayed()
    print("Quatro etapas e doze resultados apresentados")