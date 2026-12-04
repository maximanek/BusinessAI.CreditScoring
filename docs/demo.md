# Scenariusz demo (3 minuty)

## Przed prezentacją

1. Zbuduj obraz dzień wcześniej, z internetem: `make up` (pierwszy build: instalacja pakietów
   i trening modeli, kilka minut). Później aplikacja startuje w kilka sekund i działa offline.
2. Na miejscu: `docker compose up`, otwórz http://localhost:8501.
3. Otwórz każdą zakładkę raz przed wystąpieniem (pierwsze wejście liczy i cache'uje wyniki).
4. Przygotuj plik `data/sample_applications.csv` do wgrania w zakładce Wsad.

## Przebieg

**Home (15 s).** Bank chce automatyzować decyzje kredytowe, ale według AI Act scoring to system
wysokiego ryzyka: decyzję trzeba umieć wyjaśnić i nie wolno dyskryminować. Dane: 30 000 klientów
kart kredytowych z Tajwanu. Płeć i wiek nie są wejściem modelu, służą tylko do audytu.

**Wniosek (60 s).**
- „Przykładowy dobry klient”: reguły i LightGBM udzielają kredytu, prawdopodobieństwo spłaty
  ok. 98%, trzy powody po polsku (regularne spłaty całego rachunku, terminowość).
- „Przykładowy ryzykowny klient”: obie strony odmawiają. Reguły podają złamane reguły
  (opóźnienie ≥ 2 mies., zaległość, niski limit), a model trzy główne powody z SHAP
  (opóźnienia, niski limit, niskie wpłaty). Spłata ok. 24%.
- Puenta: model daje tę samą decyzję, ale z wynikiem liczbowym i powodami zrozumiałymi dla klienta.

**Porównanie (45 s).**
- AUC: reguły 0,73, regresja logistyczna 0,75, LightGBM 0,78.
- Koszt błędów na 1 000 wniosków (udzielenie kredytu komuś, kto nie spłaci = 5, odmowa dobremu
  klientowi = 1): reguły 608, regresja 605, LightGBM 565, czyli o 7% mniej.
- Przesuń próg: widać, jak zmienia się odsetek akceptacji i koszt. Proporcja kosztów 5:1 to
  założenie, które można zmienić w panelu bocznym.

**Fairness (45 s).**
- Płeć, reguły: disparate impact 0,90, reguła 80% spełniona.
- Grupa wieku, LightGBM: disparate impact 0,71, reguła 80% niespełniona. Model nie widzi wieku,
  ale limit kredytowy i historia spłat działają jak cechy pośrednie (proxy).
- Włącz „Model z korektą Fairlearn”. Porównanie dotyczy tego samego modelu bazowego: regresja
  logistyczna ma DI 0,82 (na granicy), a z korektą 0,93. AUC spada z 0,753 do 0,747, czyli
  o 0,005. Kompromis trafność–sprawiedliwość jest pokazany liczbami.
- Jeśli padnie pytanie o LightGBM: najlepszy w AUC, ale nie spełnia reguły 80% dla wieku. Na
  potrzeby demo korekta działa na regresji, bo jest szybsza do trenowania (ADR-005).

**Wsad (15 s).** Wgraj `sample_applications.csv`: 20 decyzji z powodami. Pobierz wynik jako CSV.

## Pytania, które mogą paść

- **Dlaczego nie German Credit?** W tym zbiorze płci nie da się odczytać (pole łączy płeć ze
  stanem cywilnym, Grömping 2019). Ma też tylko 1 000 rekordów. Szczegóły w ADR-002.
- **Skoro model nie widzi płci i wieku, skąd różnice?** Z cech pośrednich. Dlatego mierzymy
  wyniki per grupa, a nie tylko wejścia modelu.
- **Czemu nie osobne progi dla grup?** To byłoby jawne nierówne traktowanie (disparate
  treatment). Korekta Fairlearn używa wieku tylko przy trenowaniu, nigdy przy decyzji (ADR-005).
- **Czy SHAP to dokładne wyjaśnienie?** Nie. To przybliżenie wkładu cech, a nie związek
  przyczynowy (napis na zakładce Wniosek).
- **Ograniczenia:** dane z 2005 r., to klienci kart, a nie nowe wnioski, nie ma kolumny z
  dochodem (zastępuje go limit), a koszt 5:1 jest założeniem.
