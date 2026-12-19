import re
import unicodedata
from pathlib import Path
import duckdb
import polars as pl
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent

def limpar(s):
    doc = BeautifulSoup(s, "html.parser")
    for tag in doc.select("script, style, .rodape, .data-publicacao"):
        tag.decompose()
    for tag in doc.select("p"):
        if re.match(r"^(Fonte:|Leia também|Veja também)", tag.get_text(strip=True), re.I):
            tag.decompose()
    texto = unicodedata.normalize("NFC", " ".join(doc.get_text().split()))

    data = r"\d{2}/\d{2}/\d{4}"
    formatos = [
        r"Por Redação \| \d{1,2} de \w+ de \d{4}",
        r"Atualizado em \d{4}-\d{2}-\d{2} \d\d:\d\d:\d\d",
        rf"Publicado em: {data} às \d{{1,2}}h\d{{2}}",
        rf"\[{data} \d{{1,2}}:\d{{2}}\]",
        rf"{data} – Nota à Imprensa",
        rf"{data} - \d{{1,2}}h\d{{2}} \| Economia",
        data
    ]
    return re.sub(r"^(?:"+"|".join(formatos)+r")\s+", "", texto)

def preparar():
    db = duckdb.connect()
    db.execute("create table bruto as select * from read_json(?,auto_detect=true,columns={id:'BIGINT',titulo:'VARCHAR',texto:'VARCHAR',categoria:'VARCHAR',data:'VARCHAR',fonte:'VARCHAR'})", [str(ROOT / "dados/noticias_brutas.json")])
    cols = ["id","titulo","texto","categoria","data","fonte"]
    counts = db.execute("select " + ",".join(f"count(*)-count({c})" for c in cols) + " from bruto").fetchone()
    print("Nulos", dict(zip(cols,counts)))
    erros = db.execute(r"""
        select id from bruto where id is null or titulo is null or texto is null
        or fonte is null or data is null or trim(titulo)='' or trim(texto)=''
        or trim(fonte)='' or trim(categoria)=''
        or not regexp_full_match(cast(data as varchar), '\d{4}-\d{2}-\d{2}')
        or try_cast(data as date) is null
        union select id from bruto group by id having count(*)>1
    """).fetchall()
    if erros:
        raise ValueError(erros)
    df = pl.read_json(ROOT / "dados/noticias_brutas.json").with_columns(
        pl.col("texto").map_elements(limpar, return_dtype=pl.String))
    df = df.with_columns(
        pl.col("texto").str.contains(r"(?i)^(?:Por Redação|Publicado em|Atualizado em|\[?\d{2}/\d{2}/\d{4})|<[^>]+>|&(#\d+|\w+);|\s{2,}|^$|�").alias("erro_formato"),
        (pl.col("texto").str.len_chars()<30).alias("curto"),
        pl.col("titulo").is_duplicated().alias("titulo_repetido"))
    df.select("id","erro_formato","curto","titulo_repetido").write_csv(ROOT/"checks.csv")
    if df["erro_formato"].any():
        raise ValueError("Ver checks.csv")
    df.write_json(ROOT/"dados/limpas.json")
    return df

if __name__ == "__main__":
    preparar()


