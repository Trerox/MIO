# Sprawozdanie — Laboratorium 4: Przegląd i odbiór rozwiązania

**Link do repozytorium:** https://github.com/Trerox/MIO  
**Aplikacja, model i poziom rozumowania:** Antigravity · Gemini 4 Neon · High  
**Zapisy sesji:** [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)

---

## 1. Cel i oceniany rezultat

Oceniane rozwiązanie to lokalny, działający offline prototyp klasyfikatora spamu (bez łączenia ze skrzynką pocztową i bez usuwania wiadomości), przygotowany na podstawie:
- **planu z Labu 2:** [Lab2/sprawozdanie.md](../Lab2/sprawozdanie.md),
- **delegacji i sprawozdania z Labu 3:** [Lab3/sprawozdanie.md](../Lab3/sprawozdanie.md),
- **gotowego projektu:** [Lab3/project/](../Lab3/project/) ([README.md](../Lab3/project/README.md), kod źródłowy, testy i artefakty przebiegu [runs/baseline/](../Lab3/project/runs/baseline/)).

Uzgodnione kluczowe zachowania rozwiązania:
1. Ekstrakcja 6 cech liczbowych (`free_rate`, `money_rate`, `remove_rate`, `exclamation_rate`, `dollar_rate`, `capital_run_mean`) bezpośrednio z surowej kolumny `text` w niemodyfikowanych zbiorach `train.csv` (180 wierszy) i `validation.csv` (60 wierszy).
2. Rozdzielenie uczenia i oceny — dopasowanie `StandardScaler` i `LogisticRegression(C=0.01, L2)` wyłącznie na `train.csv`, zapisanie całego potoku w jednym pliku `model.joblib`.
3. Ponowne użycie zapisanego modelu bez uczenia i bez dostępu do kolumny `label` (predykcja z progiem `p_spam >= 0.5`).
4. Ewaluacja na odłożonym `validation.csv` przez łączenie po `message_id` i wyliczenie macierzy pomyłek (`TP`, `TN`, `FP`, `FN`, `errors`), `Precision` i `Recall` (przy świadomym priorytecie unikania `FP`).
5. Audyt spójności i braku wycieku danych (`check_run.py`) oraz odtwarzalność całego przebiegu według `README.md`.

---

## 2. Ustalenia code review

W Labie 3 nie wykonano wcześniej osobnego przeglądu kodu, a ostatni commit (`0f12a96`) zmienił `.gitattributes` już po zakończeniu testów. Przegląd w Labie 4 wykonano najpierw w trybie tylko do odczytu, rozdzielając potwierdzone problemy od podejrzeń.

### A. Potwierdzony błąd blokujący odbiór (usunięty i zweryfikowany w trakcie Labu 4)

1. **Niezgodność końców linii `CRLF` vs `LF` w `write_json()` i zapisanym `runs/baseline/config.json` zrywająca odtwarzalność po `git clone`**
   - **Podstawa wniosku:**
     - W [src/components.py](../Lab3/project/src/components.py#L94-L97) funkcja `write_json()` otwierała plik bez parametru `newline="\n"`, więc na Windowsie zapisywała JSON z końcami linii `CRLF`.
     - W pierwotnym `runs/baseline/metadata.json` zapisano `config_sha256` dla pliku `CRLF` (`54d6738d...`), natomiast Git w commicie `4be8d4f` znormalizował `runs/baseline/config.json` w indeksie do `LF` (`3800db7c...`). Późniejszy commit `0f12a96` dodał `*.json -text` do [.gitattributes](../Lab3/project/.gitattributes) bez ponownego zapisu artefaktów (`git ls-files --eol` pokazywał rozjazd `i/lf w/crlf attr/-text`).
   - **Skutek:** Na lokalnej kopii roboczej wszystko przechodziło, ale po świeżym `git clone` (na Windowsie, Linuxie i macOS) zarówno `python check_run.py --run runs/baseline`, jak i komenda ponownego użycia modelu z [README.md](../Lab3/project/README.md#L51) kończyły się błędem `ValueError: Model or configuration changed after training.` ([src/components.py](../Lab3/project/src/components.py#L107-L108)).
   - **Zastosowana poprawka i skutek:** Dodano `newline="\n"` w `write_json()` ([src/components.py](../Lab3/project/src/components.py#L94-L97)), dopisano asercje regresyjne sprawdzające brak `\r\n` w [test_part1_features_and_train.py](../Lab3/project/tests/test_part1_features_and_train.py#L63-L71) oraz odtworzono `runs/baseline/` od zera. Po poprawce wszystkie pliki JSON/CSV/PY mają `i/lf w/lf attr/-text`, `config_sha256` odpowiada wersji `LF` (`3800db7c...`), a `model.joblib`, `predictions.csv` i `metrics.json` pozostały identyczne co do wyniku.

### B. Potwierdzone drobne usterki i ograniczenia techniczne (nieblokujące odbioru)

2. **Powiązanie `predict_raw_texts()` z obecnością `train.csv` i niezmienionych źródeł** — [predict.py](../Lab3/project/predict.py#L17-L20) korzysta z audytowego `load_model()` ([src/components.py](../Lab3/project/src/components.py#L104-L125)), które każdorazowo sprawdza hash `data/train.csv` i skryptów w `ROOT/`. Utrudnia to przeniesienie samej funkcji pomocniczej poza projekt, choć samo `joblib.load("runs/baseline/model.joblib")` działa niezależnie.
3. **Brak obsługi pustej listy tekstów w `predict_raw_texts()`** — dla `raw_texts=[]` ekstraktor [src/features.py](../Lab3/project/src/features.py#L73-L74) zwraca macierz `(0, 6)`, którą odrzuca `StandardScaler.transform` (`ValueError`).
4. **Drobna nieścisłość nazwy pliku w dokumentacji** — [README.md](../Lab3/project/README.md#L3) wskazuje nazwę `sprawozdanie_lab2.md` zamiast ścieżki `Lab2/sprawozdanie.md`.

### C. Nierozstrzygnięte podejrzenia

- **Przenośność `model.joblib` między wersjami `scikit-learn`:** Model zapisano na `scikit-learn 1.9.0` ([metadata.json](../Lab3/project/runs/baseline/metadata.json#L14)), a [requirements.txt](../Lab3/project/requirements.txt#L2) dopuszcza `scikit-learn>=1.5.0`. Wczytanie gotowego pliku `.joblib` w starszej wersji biblioteki może wywołać ostrzeżenie lub błąd deserializacji (nie sprawdzono poza 1.9.0; trening od zera na innej wersji nie jest tym zagrożony).
- **Brak jawnej asercji `prediction-metadata.json["threshold"]` w `check_run.py`:** Skrypt audytowy sprawdza decyzje w `predictions.csv` bezpośrednio względem stałej `THRESHOLD = 0.5` ([check_run.py](../Lab3/project/check_run.py#L69-L70)), nie porównuje jednak samego wpisu w `prediction-metadata.json`. Nie wpływa to na poprawność oceny decyzji.

---

## 3. Zgodność z celem i dowody

| Wymagane zachowanie | Konkretny wynik sprawdzenia | Co potwierdza | Czego nie obejmuje |
|---|---|---|---|
| **Ekstrakcja 6 cech z surowego tekstu** zgodnie z definicją z Labu 2 | [test_part1_features_and_train.py](../Lab3/project/tests/test_part1_features_and_train.py#L15-L53) (`PASSED` w Lab 3 i w [weryfikacja-poprawki.txt](weryfikacja-poprawki.txt)) | Zgodność numeryczną `< 1e-12` na wszystkich 180+60 wiadomościach względem danych z Labu 2 oraz obsługę przypadków brzegowych (pusty tekst, brak słów, `freedom` ≠ `free`). | Nie weryfikuje jawnie kolejności `message_id` między plikami Lab 2 i Lab 3; przy braku katalogu `Lab2/project/data/` test porównawczy jest pomijany (`pytest.skip`). |
| **Rozdzielenie uczenia i oceny oraz brak wycieku danych** | [train.py](../Lab3/project/train.py#L50-L84), [metadata.json](../Lab3/project/runs/baseline/metadata.json), [check_run.py](../Lab3/project/check_run.py#L40-L53), [test_part3_audit_and_e2e.py](../Lab3/project/tests/test_part3_audit_and_e2e.py#L33-L40) | `StandardScaler` i `LogisticRegression(C=0.01)` dopasowano wyłącznie na 180 wierszach `train.csv` (`n_samples_seen_ == 180`), zbiory są rozłączne po `message_id`, a test negatywny wykrywa ewaluację na `train`. | Nie wykrywa ewentualnych podobnych wątków lub zależności czasowych wewnątrz samego korpusu SpamAssassin. |
| **Predykcja bez etykiet i ponowne użycie zapisanego modelu bez uczenia** | [test_part2_predict_and_evaluate.py](../Lab3/project/tests/test_part2_predict_and_evaluate.py#L58-L90), [predict.py](../Lab3/project/predict.py#L17-L46), `RELOAD_CHECK` w [weryfikacja-poprawki.txt](weryfikacja-poprawki.txt) | Świeży proces Pythona wczytuje `model.joblib` bez zmiany jego SHA-256 i generuje 60 predykcji z samego `text` (z odcięciem `label` i `message_id`); `predict_raw_texts` działa dla nowych tekstów (`0.2089` dla ham, `1.0` dla spam). | Nie testowano ponownego wczytania `model.joblib` w środowisku bez katalogu `data/train.csv` (przez audytowe `load_model()`) ani w starszej wersji `scikit-learn`. |
| **Porównanie przewidywań z etykietami tych samych wiadomości i metryki** | [predictions.csv](../Lab3/project/runs/baseline/predictions.csv), [metrics.json](../Lab3/project/runs/baseline/metrics.json), [test_part2_predict_and_evaluate.py](../Lab3/project/tests/test_part2_predict_and_evaluate.py#L18-L55), [check_run.py](../Lab3/project/check_run.py#L60-L82) | Złączenie wyłącznie po `message_id` niezależnie od kolejności wierszy, poprawne wyliczenie `TP=6, TN=40, FP=0, FN=14, errors=14, Precision=1.0, Recall=0.3` oraz wykrywanie manipulacji w `predictions.csv` i `metrics.json`. | Dotyczy tylko 60 historycznych wiadomości z 2003 r.; nie mierzy skuteczności na współczesnej poczcie (dodatkowa inspekcja `predictions.csv` wykazała, że dla `ham` wartości `p_spam` mieszczą się w `[0.2089, 0.3623]`, czyli z zapasem ok. `0.14` do progu `0.5`). |
| **Odtwarzalność przebiegu i spójność repozytorium po poprawce** | [weryfikacja-poprawki.txt](weryfikacja-poprawki.txt) (`14 passed`, `check_run.py` → `PASS`, `git ls-files --eol` → `i/lf w/lf`) | Odtworzenie pełnego potoku od zera oraz zgodność sum SHA-256 w `runs/baseline/` z plikami w Git (`LF`), w tym naprawionego `config.json`. | Sprawdzono lokalnie na Windows 11 i Python 3.12.10; nie uruchomiono testu na maszynie z Linuxem/macOS. |

### Wyjaśnienie kluczowego dowodu (`python check_run.py --run runs/baseline` po poprawce)

Wynik `PASS` z [check_run.py](../Lab3/project/check_run.py) pozwala uznać za spełnione kluczowe wymagania poprawności oceny i ponownego użycia modelu, ponieważ skrypt nie ufa zapisanym wcześniej liczbom, lecz niezależnie je odtwarza: weryfikuje sumy SHA-256 danych wejściowych, kodu źródłowego i artefaktów, sprawdza rozłączność zbiorów `train.csv` i `validation.csv` po `message_id`, następnie **ponownie ładuje zapisany `model.joblib` bez uczenia**, przelicza prawdopodobieństwa `p_spam` z surowego tekstu i porównuje je z dokładnością do `1e-12` z [predictions.csv](../Lab3/project/runs/baseline/predictions.csv) oraz z przeliczonymi metrykami w [metrics.json](../Lab3/project/runs/baseline/metrics.json). Jednocześnie sam ten dowód **nie wystarczał** w pierwotnym stanie z Labu 3 do zagwarantowania odtwarzalności po pobraniu repozytorium z GitHuba, bo działał na lokalnej kopii z końcami linii `CRLF`, nie wykrywając niezgodności z indeksem Git (`LF`) — dopiero połączenie go ze sprawdzeniem `git ls-files --eol` i poprawką w `write_json()` zamknęło tę lukę.

---

## 4. Decyzja z uzasadnieniem

**Decyzja: Przyjmuję rozwiązanie w uzgodnionym zakresie lokalnego prototypu (po wykonaniu i zweryfikowaniu poprawki `write_json` / `runs/baseline`).**

**Uzasadnienie:**
- Wszystkie wymagane w planie z Labu 2 i delegacji z Labu 3 zachowania zostały potwierdzone spójnymi dowodami: ekstrakcja 6 cech jest zgodna z referencją (`< 1e-12`), uczenie i skalowanie odbywają się wyłącznie na `train.csv`, zapisany `model.joblib` przewiduje bez ponownego uczenia i bez dostępu do etykiet, a ewaluacja poprawnie łączy przewidywania z etykietami po `message_id` (`Precision = 1.0`, `FP = 0`, `Recall = 0.3`).
- Jedyny potwierdzony błąd blokujący (zapisywanie `config.json` z `CRLF` przez `write_json()` powodujące niezgodność SHA-256 po sklonowaniu repozytorium) został naprawiony, zabezpieczony testem regresyjnym i potwierdzony ponownym przebiegiem od zera.

**Nowe wyniki i pliki zaktualizowane podczas przeglądu:**
- Zapis pełnej weryfikacji po poprawce: [Lab4/weryfikacja-poprawki.txt](weryfikacja-poprawki.txt) (`14 passed`, `check_run.py` → `PASS`, `RELOAD_CHECK`, sprawdzenie `LF` i `git ls-files --eol`).
- Poprawka kodu i test regresyjny: [Lab3/project/src/components.py](../Lab3/project/src/components.py#L94-L97), [Lab3/project/tests/test_part1_features_and_train.py](../Lab3/project/tests/test_part1_features_and_train.py#L63-L71).
- Odtworzone spójne artefakty przebiegu (`LF`): [Lab3/project/runs/baseline/](../Lab3/project/runs/baseline/).

**Pozostające ograniczenia (zaakceptowane na etapie prototypu):**
- Prototyp nie jest gotowy do obsługi rzeczywistej poczty — działa wyłącznie offline na historycznym, 60-elementowym zbiorze walidacyjnym SpamAssassin (2003), przy wysokim odsetku przeoczeń spamu (`FN = 14`, `Recall = 30%`).
- Nie testowano działania na Linuxie/macOS ani deserializacji `model.joblib` w innych wersjach `scikit-learn` niż `1.9.0`.
- Drobne uwagi nieblokujące (`load_model()` wymagające obecności `train.csv`, przypadek brzegowy pustej listy w `predict_raw_texts([])` oraz nazwa `sprawozdanie_lab2.md` w `README.md`) pozostawiono bez zmian jako niekrytyczne dla uzgodnionego zakresu.
