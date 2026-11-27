# Prototyp klasyfikatora spamu — Laboratorium 3

Lokalny, działający offline prototyp rozpoznawania spamu zaimplementowany zgodnie z planem z Laboratorium 2 (`sprawozdanie_lab2.md`). Narzędzie nie łączy się ze skrzynką pocztową i nie usuwa wiadomości.

## Architektura rozwiązania

- **Dane wejściowe (`data/`):** oryginalne, niemodyfikowane pliki z korpusu Apache SpamAssassin o 3 kolumnach (`message_id`, `text`, `label`):
  - `data/train.csv` — 180 wiadomości (`120 ham`, `60 spam`) używanych wyłącznie do dopasowania skalera i modelu,
  - `data/validation.csv` — 60 wiadomości (`40 ham`, `20 spam`) odłożonych do predykcji i oceny,
  - `data/manifest.json` — sumy kontrolne SHA-256 i pochodzenie wiadomości (weryfikowane przed każdym uruchomieniem).
- **Reprezentacja tekstu (`src/features.py`):** 6 cech liczbowych wyliczanych bezpośrednio z surowej kolumny `text` przez transformer `SpamFeatureExtractor`:
  - `free_rate`, `money_rate`, `remove_rate` — liczba wystąpień pełnego słowa ASCII (bez rozróżniania wielkości liter) podzielona przez liczbę słów ASCII `[A-Za-z]+` (`0.0`, gdy brak słów),
  - `exclamation_rate`, `dollar_rate` — liczba znaków `!` albo `$` podzielona przez długość tekstu w znakach (`0.0`, gdy tekst pusty),
  - `capital_run_mean` — średnia długość ciągów kolejnych wielkich liter `[A-Z]+` (`0.0`, gdy brak).
- **Model (`train.py`):** jeden obiekt `sklearn.pipeline.Pipeline` łączący `SpamFeatureExtractor -> StandardScaler -> LogisticRegression(C=0.01, solver="lbfgs", max_iter=2000, random_state=2026)`, zapisywany do `model.joblib`. Próg klasyfikacji: `p_spam >= 0.5` → `spam`, w przeciwnym razie `ham`.

## Wymagane zależności i konfiguracja środowiska

Sprawdzone na **Python 3.12.10** (Windows). Instalacja zależności w środowisku wirtualnym (uruchamiaj komendy z katalogu `project/`):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jeśli wymagane biblioteki (`scikit-learn`, `numpy`, `joblib`, `pytest`) są już zainstalowane w globalnym Pythonie, możesz użyć bezpośrednio `python`.

## Uruchomienie całego przebiegu

Skrypty celowo **nie nadpisują** istniejących wyników. Aby odtworzyć pełny przebieg od zera, wskaż nowy katalog wyjściowy (np. `runs/repro`; gotowy przebieg referencyjny znajduje się w `runs/baseline/`):

```powershell
# 1. Trening (ekstrakcja cech + StandardScaler + LogisticRegression wyłącznie na train.csv)
python train.py --data train --out runs/repro

# 2. Predykcja na validation.csv po ponownym wczytaniu zapisanego model.joblib (bez etykiet)
python predict.py --run runs/repro --data validation

# 3. Ewaluacja przez złączenie predictions.csv z etykietami validation.csv po message_id
python evaluate.py --run runs/repro --reference validation

# 4. Audyt spójności hashy SHA-256, braku wycieku danych i zgodności metryk
python check_run.py --run runs/repro
```

## Ponowne użycie zapisanego modelu bez uczenia

Zapisany plik `runs/baseline/model.joblib` zawiera zarówno ekstraktor 6 cech, jak i dopasowany `StandardScaler` oraz klasyfikator. Możesz wywołać predykcję dla dowolnych nowych wiadomości tekstowych bez powtarzania treningu:

```powershell
python -c "from pathlib import Path; from predict import predict_raw_texts; print(predict_raw_texts(Path('runs/baseline'), ['Hello, see you at the meeting tomorrow.', 'FREE MONEY!!! CLICK TO REMOVE $$$ NOW!!!']))"
```

## Uruchomienie testów

```powershell
python -m pytest -v
```

Testy weryfikują poprawność ekstrakcji 6 cech (w tym przypadki brzegowe i zgodność z referencją z Labu 2), ignorowanie `label`/`message_id`, ponowne wczytanie modelu w osobnym procesie bez uczenia, wyliczanie `Precision`/`Recall`, wykrywanie modyfikacji plików oraz wykrywanie wycieku danych przez `check_run.py`.

## Lokalizacje zapisanych wyników (`runs/baseline/`)

| Plik | Zawartość |
|---|---|
| `runs/baseline/model.joblib` | Zapisany potok (`SpamFeatureExtractor` + `StandardScaler` + `LogisticRegression`) gotowy do ponownego wczytania. |
| `runs/baseline/config.json` | Zapisana konfiguracja cech, regularyzacji (`C=0.01`), progu (`0.5`) i ziarna losowania. |
| `runs/baseline/metadata.json` | Metadane treningu, wersje środowiska oraz sumy kontrolne SHA-256 danych, modelu i kodu. |
| `runs/baseline/predictions.csv` | Przewidywania dla wszystkich 60 wiadomości z `validation.csv` (`message_id`, `p_spam`, `prediction`). |
| `runs/baseline/prediction-metadata.json` | Metadane etapu predykcji wraz z sumami SHA-256. |
| `runs/baseline/metrics.json` | Wyliczone miary oceny: `n`, `tp`, `tn`, `fp`, `fn`, `errors`, `precision`, `recall`. |
| `runs/baseline/evaluation-metadata.json` | Metadane ewaluacji i suma kontrolna zbioru referencyjnego. |
| `runs/baseline/source/` | Kopia plików źródłowych użytych podczas uruchomienia. |
