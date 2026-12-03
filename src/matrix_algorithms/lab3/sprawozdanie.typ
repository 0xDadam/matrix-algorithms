#set document(
  title: "Kompresja macierzy obrazów metodą SVD",
  author: "Zespół projektowy",
  date: datetime.today(),
)
#set page(paper: "a4", margin: 2cm)
#set text(font: "Libertinus Serif", lang: "pl", size: 10.5pt)
#set heading(numbering: "1.1")
#set par(justify: true, leading: 0.65em)

#align(center)[
  #text(size: 18pt, weight: "bold")[Kompresja macierzy obrazów metodą SVD]
  #v(0.7cm)
  #text(size: 13pt)[Rekurencyjny podział macierzy i aproksymacja niskiego rzędu]
  #v(1.2cm)
  Laboratorium z algorytmów macierzowych
  #v(0.3cm)
  #datetime.today().display("[day].[month].[year]")
]

= Cel i zakres

Celem pierwszej części zadania jest przygotowanie kolorowego obrazu jako
trzech macierzy liczbowych oraz implementacja rekurencyjnej kompresji
bloków przez obcięty rozkład SVD. Wynikiem kompresji jest drzewo, którego
liście przechowują czynniki aproksymacji niskiego rzędu, a węzły
wewnętrzne odpowiadają podziałowi bloku na cztery kwadranty.

W tej części raportu opisano algorytm, implementację, wejściowy obraz
i widma osobliwe jego kanałów H, S i V. Wizualizacje drzewa, porównanie
wariantów parametrów oraz eksperymenty kompresji należą do kolejnej części.

= Obraz i macierze kanałów

Jako dane wejściowe wykorzystano obraz `resources/zdjecie_macierz2.png`.
Obraz ma rozmiar $512 times 512$ pikseli, a więc $N=2^9$. Wejściowy plik
zawiera kanał alfa o stałej wartości $255$. Zachowano oryginał RGB,
a do analizy obraz przekształcono z RGB do HSV. Kanały H, S i V są
macierzami $512 times 512$ zapisanymi w 8-bitowym zakresie $[0,255]$.
W kanale H ten zakres koduje cykliczną barwę, natomiast S i V oznaczają
odpowiednio nasycenie i jasność.

#figure(
  image("generated/original_rgb.png", width: 72%),
  caption: [Oryginalny obraz RGB przed konwersją do HSV.],
)

#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 8pt,
    image("generated/channel_H.png", width: 100%),
    image("generated/channel_S.png", width: 100%),
    image("generated/channel_V.png", width: 100%),
  ),
  caption: [Wizualizacje kanałów H, S i V.],
)

Kanał H przedstawiono jako odcienie z nasyceniem pochodzącym z obrazu
i pełną jasnością. Dzięki temu piksele o zerowym nasyceniu nie otrzymują
sztucznego, widocznego odcienia. Kanały S i V są pokazane jako mapy
w skali szarości. Nie zmienia to danych macierzy używanych w analizie;
surowe płaszczyzny HSV zapisano również jako `channel_H_gray.png`,
`channel_S_gray.png` i `channel_V_gray.png`.

Kanały HSV są analizowane niezależnie. Dla każdej macierzy $A$ obliczono
wartości osobliwe $sigma_1 >= sigma_2 >= dots >= sigma_512$ za pomocą
`numpy.linalg.svd` z `compute_uv=False`. Wykresy wykorzystują skalę
logarytmiczną osi wartości, aby uwidocznić również mniejsze wartości.

#figure(
  image("generated/singular_values_H.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału H.],
)

#figure(
  image("generated/singular_values_S.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału S.],
)

#figure(
  image("generated/singular_values_V.png", width: 100%),
  caption: [Wartości osobliwe macierzy kanału V.],
)

Wybrane wartości z pełnych widm:

#table(
  columns: (1fr, 1fr, 1fr, 1fr),
  inset: 5pt,
  stroke: .5pt,
  table.header([Kanał], [$sigma_1$], [$sigma_256$], [$sigma_512$]),
  [H], [67717.1584], [88.5987], [$2.7883 times 10^(-2)$],
  [S], [28932.8252], [269.6750], [$1.1852 times 10^(-1)$],
  [V], [39817.5104], [134.5035], [$5.9770 times 10^(-3)$],
)

= Opis algorytmu

Dla bloku $B$ wyznaczane są wartości osobliwe i wektory osobliwe.
Jeżeli blok ma rozmiar większy niż $r$, sprawdzana jest wartość
$sigma_(r+1)$. Gdy $sigma_(r+1) < delta$, blok zostaje zapisany jako
aproksymacja rzędu co najwyżej $r$:

$ B approx U_r Sigma_r V_r^T. $

W przeciwnym razie blok jest dzielony na cztery równe kwadranty, a każdy
z nich jest przetwarzany rekurencyjnie. Jeżeli $r$ jest nie mniejsze niż
liczba dostępnych wartości osobliwych, blok jest reprezentowany dokładnie.
Zatrzymuje to rekurencję dla najmniejszych bloków. Równość
$sigma_(r+1) = delta$ nie spełnia warunku akceptacji i prowadzi do dalszego
podziału.

Liść przechowuje macierze $U_r$ oraz $Sigma_r V_r^T$ zamiast pełnej
macierzy bloku. Węzeł wewnętrzny przechowuje cztery poddrzewa w kolejności:
lewy górny, prawy górny, lewy dolny i prawy dolny blok.

Pseudokod:

```text
CreateTree(A, r, delta):
    sprawdź, czy A jest skończoną macierzą kwadratową
    sprawdź, czy rozmiar A jest dodatnią potęgą 2
    sprawdź, czy r >= 1 oraz delta >= 0
    zwróć CompressMatrix(A, r, delta)

CompressMatrix(B, r, delta):
    (U, sigma, Vt) := SVD(B)
    q := min(r, liczba wartości osobliwych)

    jeśli q = liczba wartości osobliwych
       lub sigma[r+1] < delta:
        zwróć liść (U[:, 1:q], diag(sigma[1:q]) * Vt[1:q, :])

    podziel B na B11, B12, B21, B22
    zwróć węzeł:
        CompressMatrix(B11, r, delta),
        CompressMatrix(B12, r, delta),
        CompressMatrix(B21, r, delta),
        CompressMatrix(B22, r, delta)
```

W implementacji indeksowanie tablic zaczyna się od zera, dlatego warunek
na $sigma_(r+1)$ odwołuje się do elementu o indeksie `r`.

= Implementacja

Funkcja `compress(matrix, rank, delta)` sprawdza założenia wejściowe
i zwraca obiekt `CompressionNode`. Rekurencyjna funkcja oblicza
zredukowany rozkład SVD bloku, zachowuje w liściu nie więcej niż `rank`
składowych, a w przeciwnym razie tworzy cztery poddrzewa.

```python
def _compress_block(block, rank, delta):
    rows, columns = block.shape
    left, singular_values, right = np.linalg.svd(
        block, full_matrices=False
    )
    retained_rank = min(rank, singular_values.size)

    if (
        retained_rank == singular_values.size
        or singular_values[rank] < delta
    ):
        return CompressionNode(
            shape=block.shape,
            left_factor=left[:, :retained_rank],
            right_factor=(
                singular_values[:retained_rank, None]
                * right[:retained_rank, :]
            ),
        )

    half_rows, half_columns = rows // 2, columns // 2
    children = (
        _compress_block(block[:half_rows, :half_columns], rank, delta),
        _compress_block(block[:half_rows, half_columns:], rank, delta),
        _compress_block(block[half_rows:, :half_columns], rank, delta),
        _compress_block(block[half_rows:, half_columns:], rank, delta),
    )
    return CompressionNode(shape=block.shape, children=children)
```

Funkcja NumPy oblicza zredukowany SVD dla każdego odwiedzanego bloku;
w liściu zapisywane są jedynie czynniki dla pierwszych `rank` składowych.
Pełne widmo kanałów na wykresach jest wyznaczane niezależnie od kompresji,
na oryginalnej macierzy kanału.

Pliki graficzne i zestawienie pełnych widm można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab3.generate_report_assets
```

= Wizualizacja drzewa i rekonstrukcja obrazu

Druga część implementacji (moduł `visualization.py` oraz skrypt
`run_experiments.py`) odpowiada za graficzną prezentację struktury
hierarchicznej macierzy, odtworzenie obrazu z drzewa oraz pomiar stopnia
kompresji i błędu aproksymacji.

Rysowacz macierzy hierarchicznej (`draw_compressed_matrix`) przechodzi
rekurencyjnie po węzłach drzewa i dla każdego liścia rysuje prostokąt
odpowiadający jego współrzędnym w macierzy $512 times 512$. Zgodnie
z wymaganiami projektowymi, grubość obramowania liścia koduje jego
efektywną rangę $k in {1, dots, r}$ (im większa liczba zachowanych wartości
osobliwych w bloku, tym grubsza ramka), natomiast bloki zerowe ($k = 0$)
wyróżniono jasnoszarym wypełnieniem.

Rekonstrukcja obrazu (`reconstruct_hsv_to_rgb`) wywołuje metodę
`reconstruct()` niezależnie dla drzew kanałów H, S oraz V, przycina
uzyskane wartości zmiennoprzecinkowe do przedziału $[0, 255]$ i przekształca
złożony obraz HSV z powrotem do przestrzeni RGB.

```python
def draw_compressed_matrix(
    root: CompressionNode,
    output_path: Path | None = None,
    max_rank: int | None = None,
    scale: int = 1,
    show_svd_strips: bool = True,
) -> Image.Image:
    size = root.shape[0]
    image = Image.new("RGB", (size * scale, size * scale), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    leaves = []

    def collect(node: CompressionNode, row0: int, col0: int) -> None:
        h, w = node.shape
        if node.is_leaf:
            leaves.append((row0, col0, h, w, leaf_effective_rank(node)))
            return
        half_h, half_w = h // 2, w // 2
        c_tl, c_tr, c_bl, c_br = node.children
        collect(c_tl, row0, col0)
        collect(c_tr, row0, col0 + half_w)
        collect(c_bl, row0 + half_h, col0)
        collect(c_br, row0 + half_h, col0 + half_w)

    collect(root, 0, 0)
    effective_max_rank = max(max_rank or max((rk for *_, rk in leaves), default=1), 1)

    for row0, col0, h, w, rank in leaves:
        x0, y0 = col0 * scale, row0 * scale
        x1, y1 = (col0 + w) * scale - 1, (row0 + h) * scale - 1
        line_width = _line_width_for_rank(rank, effective_max_rank, min(w, h) * scale)
        draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=line_width)

    return image
```

= Wyniki eksperymentów i porównanie wariantów

Przeprowadzono serię eksperymentów obejmującą sześć wariantów referencyjnych
($r in {1, 4}$ oraz $delta in {sigma_1, sigma_256, sigma_512}$ wyznaczone
niezależnie dla każdego kanału) oraz cztery warianty autorskie dobrane tak,
aby uwidocznić adaptacyjny podział quadtree.

#let experiment_panel(slug, title) = [
  === #title
  #figure(
    grid(
      columns: (1fr, 1fr, 1fr),
      gutter: 6pt,
      image("generated/experiments/" + slug + "/matrix_H.png", width: 100%),
      image("generated/experiments/" + slug + "/matrix_S.png", width: 100%),
      image("generated/experiments/" + slug + "/matrix_V.png", width: 100%),
      image("generated/experiments/" + slug + "/reconstructed_H.png", width: 100%),
      image("generated/experiments/" + slug + "/reconstructed_S.png", width: 100%),
      image("generated/experiments/" + slug + "/reconstructed_V.png", width: 100%),
    ),
    caption: [Podział blokowy (góra) oraz zrekonstruowane kanały H, S, V (dół) dla #title.],
  )
  #figure(
    image("generated/experiments/" + slug + "/reconstructed_rgb.png", width: 46%),
    caption: [Wynikowy obraz RGB po złożeniu kanałów dla #title.],
  )
]

== Warianty sugerowane w instrukcji ($delta in {sigma_1, sigma_256, sigma_512}$)

#experiment_panel("r1_sigma_1", [$r = 1, delta = sigma_1$])
#experiment_panel("r1_sigma_256", [$r = 1, delta = sigma_256$])
#experiment_panel("r1_sigma_512", [$r = 1, delta = sigma_512$])
#experiment_panel("r4_sigma_1", [$r = 4, delta = sigma_1$])
#experiment_panel("r4_sigma_256", [$r = 4, delta = sigma_256$])
#experiment_panel("r4_sigma_512", [$r = 4, delta = sigma_512$])

== Dobór własnych parametrów kompresji

Ponieważ progi skrajne ($delta = sigma_1$ oraz $delta = sigma_512$) prowadzą
odpowiednio do braku podziału (1 liść na kanał) lub niemal całkowitego
rozdrobnienia macierzy do pojedynczych pikseli, przetestowano cztery
pośrednie zestawy parametrów $(r, delta)$:

#experiment_panel("custom_r1_d2500", [$r = 1, delta = 2500$])
#experiment_panel("custom_r2_d1200", [$r = 2, delta = 1200$])
#experiment_panel("custom_r4_d1000", [$r = 4, delta = 1000$])
#experiment_panel("custom_r6_d600", [$r = 6, delta = 600$])

= Analiza rozmiaru po kompresji i wnioski

Nieskompresowany obraz o wymiarach $512 times 512$ i 3 kanałach składa się
łącznie z $3 times 512^2 = 786\,432$ elementów macierzy. W reprezentacji
skompresowanej każdy liść o wymiarach $h times w$ i randze $k$ wymaga
przechowania czynników $U_k in RR^(h times k)$ oraz
$Sigma_k V_k^T in RR^(k times w)$, co daje $k(h + w)$ liczb zmiennoprzecinkowych
na liść. Współczynnik kompresji (CR) zdefiniowano jako stosunek liczby
elementów wejściowych do liczby zapisanych wartości w liściach drzew.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 4.5pt,
    stroke: .5pt,
    align: (left, right, right, right, right, right),
    table.header(
      [Wariant], [Liście (H+S+V)], [Zapisane liczby], [CR], [Redukcja], [PSNR (RGB)]
    ),
    [$r=1, delta=sigma_1$], [3], [3 072], [256.00$times$], [99.61%], [13.98 dB],
    [$r=1, delta=sigma_256$], [13 614], [154 558], [5.09$times$], [80.35%], [27.09 dB],
    [$r=1, delta=sigma_512$], [562 452], [1 200 768], [0.65$times$], [-52.69%], [60.50 dB],
    [$r=4, delta=sigma_1$], [3], [12 288], [64.00$times$], [98.44%], [16.02 dB],
    [$r=4, delta=sigma_256$], [2 316], [297 536], [2.64$times$], [62.17%], [33.51 dB],
    [$r=4, delta=sigma_512$], [41 139], [1 359 040], [0.58$times$], [-72.81%], [60.50 dB],
    [$r=1, delta=2500$ (własny)], [204], [23 296], [33.76$times$], [97.04%], [17.34 dB],
    [$r=2, delta=1200$ (własny)], [324], [59 008], [13.33$times$], [92.50%], [20.08 dB],
    [$r=4, delta=1000$ (własny)], [186], [91 648], [8.58$times$], [88.35%], [22.00 dB],
    [$r=6, delta=600$ (własny)], [231], [148 992], [5.28$times$], [81.05%], [25.16 dB],
  ),
  caption: [Porównanie liczby liści, rozmiaru po kompresji oraz jakości rekonstrukcji PSNR.],
)

== Najważniejsze obserwacje

1. *Skrajne wartości progowe z widma całej macierzy:* Ustawienie $delta = sigma_1$
   sprawia, że warunek $sigma_(r+1) < delta$ zachodzi już dla całej macierzy
   $512 times 512$ (ponieważ $sigma_1 >= sigma_2 >= dots$). W efekcie żaden
   kanał nie zostaje podzielony (po 1 liściu na kanał), a cały obraz
   sprowadza się do globalnej aproksymacji rzędu $r$ (iloczynu zewnętrznego
   wektorów osobliwych $sum_(k=1)^r sigma_k u_k v_k^T$, co daje charakterystyczny
   wzór kraty). Z kolei $delta = sigma_512$ ($approx 10^(-2)$) wymusza podział
   aż do bloków $1 times 1$ i $2 times 2$, przez co przechowywanie czynników
   $U_k$ i $Sigma_k V_k^T$ zajmuje więcej pamięci niż surowa bitmapa ($"CR" < 1$).
2. *Adaptacyjny podział w przestrzeni HSV:* Na wykresach podziału blokowego
   dla parametrów pośrednich (np. $r=4, delta=1000$ lub $r=6, delta=600$)
   wyraźnie widać, że kanał nasycenia S oraz jednorodne obszary tła
   w kanale H są pokrywane dużymi kwadratami niskiego rzędu, podczas gdy
   kanał jasności V zagęszcza podział wzdłuż krawędzi kosy, fałd szaty
   i sylwetek w tle.
3. *Kompromis między stopniem kompresji a jakością:* Wariant $r=4, delta=sigma_256$
   osiąga bardzo wysoką jakość rekonstrukcji ($"PSNR" = 33.51 "dB"$) przy
   redukcji liczby danych o $62.17\%$. Z kolei wariant własny $r=6, delta=600$
   pozwala zredukować rozmiar danych ponad pięciokrotnie ($"CR" = 5.28times$,
   oszczędność $81.05\%$) przy zachowaniu wszystkich kluczowych detali obrazu.

Wyniki można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab3.run_experiments
```
