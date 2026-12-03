"""Statistiche d'uso di Basalt dal log del server (ops/run/serve.log, scritto in append da start-basalt.ps1).

Uso:  .venv\\Scripts\\python.exe -I ops\\stats\\serve_stats.py [--log FILE ...] [--since YYYY-MM-DD] [--by-day]

Per ogni modello: richieste, errori, token generati, decode tok/s (pesata sui token = token totali / tempo di
generazione; e media semplice), min-max, prefill tok/s sulle richieste con prompt >= 2k token.
Il modello di ogni richiesta è l'ultimo caricato prima della riga `s1 done` (righe `swap: X ready` /
`weights loaded X,`); un marker `===== start` (riavvio) lo azzera. Le righe con timestamp iniziale
(`YYYY-MM-DD HH:MM:SS`, aggiunto da start-basalt.ps1) permettono --since e --by-day; quelle senza
(log vecchi) contano solo senza filtri di data.
"""
import argparse
import collections
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TS = re.compile(r"^(\d{4}-\d{2}-\d{2}) \d{2}:\d{2}:\d{2} ")
MODEL = re.compile(r"swap: (\S+) ready|weights\s+loaded (\S+),")
DONE = re.compile(r"s1 done\s+pp=(\d+)/\d+c\s+([\d.]+)s.*?tg=(\d+) ([\d.]+)t/s.*?end=(\w+)")
PREFILL_MIN = 2000


def parse(paths, since):
    rows = []  # (day, model, pp, pp_s, tg, tps, end)
    for p in paths:
        cur = None
        for line in open(p, encoding="utf-8", errors="replace"):
            m = TS.match(line)
            day = m.group(1) if m else None
            if "===== start" in line:
                cur = None
                continue
            m = MODEL.search(line)
            if m:
                cur = m.group(1) or m.group(2)
                continue
            m = DONE.search(line)
            if not m:
                continue
            if since and (day is None or day < since):
                continue
            rows.append((day or "?", cur or "?", int(m[1]), float(m[2]), int(m[3]), float(m[4]), m[5]))
    return rows


def report(rows, title):
    print(f"\n{title}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r[1]].append(r)
    for model, v in sorted(by.items()):
        ok = [r for r in v if r[6] != "error" and r[4] > 0 and r[5] > 0]
        err = len(v) - len(ok)
        if not ok:
            print(f"  {model}: {len(v)} richieste, {err} errore")
            continue
        tg = sum(r[4] for r in ok)
        t = sum(r[4] / r[5] for r in ok)
        print(f"  {model}: {len(v)} richieste ({err} errore) | decode pesata {tg / t:.1f} tok/s, "
              f"media semplice {sum(r[5] for r in ok) / len(ok):.1f}, min {min(r[5] for r in ok):.1f} "
              f"max {max(r[5] for r in ok):.1f} | token generati {tg}")
        big = [r for r in ok if r[2] >= PREFILL_MIN and r[3] > 0]
        if big:
            print(f"    prefill (prompt >= {PREFILL_MIN}, {len(big)} req): "
                  f"{sum(r[2] for r in big) / sum(r[3] for r in big):.0f} tok/s, prompt max {max(r[2] for r in big)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", default=[str(ROOT / "ops" / "run" / "serve.log")])
    ap.add_argument("--since", help="YYYY-MM-DD (solo righe con timestamp)")
    ap.add_argument("--by-day", action="store_true")
    a = ap.parse_args()
    rows = parse(a.log, a.since)
    if not rows:
        print("nessuna richiesta trovata", file=sys.stderr)
        return 1
    report(rows, f"Totale ({len(rows)} richieste)")
    if a.by_day:
        for day in sorted({r[0] for r in rows}):
            report([r for r in rows if r[0] == day], f"Giorno {day}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
