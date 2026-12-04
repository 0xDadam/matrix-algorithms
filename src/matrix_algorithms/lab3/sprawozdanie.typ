#set document(
  title: "Kompresja macierzy obrazów metodą SVD",
  author: "Adam Janiczek, Hubert Myśliwiec",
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

  Adam Janiczek, Hubert Myśliwiec
  #v(0.3cm)
  #datetime.today().display("[day].[month].[year]")
]

= Cel i zakres

Celem zadania jest przygotowanie kolorowego obrazu w przestrzeni HSV (zgodnie
z dodatkowym poleceniem laboratoryjnym) jako trzech macierzy liczbowych oraz
implementacja rekurencyjnej kompresji bloków przez częściowy rozkład SVD
(ang. _truncated SVD_). Wynikiem kompresji jest drzewo czwórkowe (H-macierz),
którego liście przechowują czynniki aproksymacji niskiego rzędu (lub znacznik
bloku zerowego), a węzły wewnętrzne odpowiadają podziałowi bloku na cztery
kwadranty.

Raport obejmuje opis algorytmu i jego implementacji, charakterystykę obrazu
wejściowego oraz widm osobliwych kanałów H, S i V, wizualizacje struktury
drzewa, zrekonstruowane obrazy dla wariantów referencyjnych i autorskich oraz
porównanie rozmiaru w bajtach i jakości rekonstrukcji (PSNR).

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

Dla bloku $B$ najpierw sprawdzane jest, czy składa się wyłącznie z zer — w takim
przypadku od razu zwracany jest liść zerowy o randze $0$ bez wyznaczania SVD
i bez alokowania czynników. W przeciwnym razie wyznaczane jest pierwsze
$min(r + 1, k)$ składowych osobliwych za pomocą częściowego rozkładu SVD
(`truncated_svd`, złożoność $O(k^2 r)$ dla dużych bloków zamiast pełnego $O(k^3)$).

Jeżeli rozmiar bloku nie przekracza $r$ lub zachodzi warunek dopuszczalności
$sigma_(r+1) < delta$, blok zostaje zapisany jako liść z aproksymacją rzędu
co najwyżej $r$:

$ B approx U_q Sigma_q V_q^T, quad q <= r. $

W przeciwnym razie blok jest dzielony na cztery równe kwadranty, a każdy
z nich jest przetwarzany rekurencyjnie. Warunek $k <= r$ zatrzymuje rekurencję
dla najmniejszych bloków z reprezentacją dokładną. Równość $sigma_(r+1) = delta$
nie spełnia warunku akceptacji i prowadzi do dalszego podziału.

Niezerowy liść przechowuje macierze $U_q$ oraz $Sigma_q V_q^T$ (z pominięciem
numerycznie zerowych składowych) zamiast pełnej macierzy bloku. Węzeł
wewnętrzny przechowuje cztery poddrzewa w kolejności: lewy górny, prawy górny,
lewy dolny i prawy dolny blok.

Pseudokod:

```text
CreateTree(B, r, delta):
    jeśli B zawiera wyłącznie zera:
        zwróć liść zerowy (rank = 0)

    k := min(liczba wierszy B, liczba kolumn B)
    (U, sigma, Vt) := TruncatedSVD(B, min(r + 1, k))

    jeśli k <= r lub sigma[r+1] < delta:
        zwróć CompressMatrix(B.shape, U, sigma, Vt, r)

    podziel B na B11, B12, B21, B22
    zwróć węzeł:
        CreateTree(B11, r, delta),
        CreateTree(B12, r, delta),
        CreateTree(B21, r, delta),
        CreateTree(B22, r, delta)

CompressMatrix(shape, U, sigma, Vt, r):
    q := liczba wartości osobliwych w sigma[1:min(r, len(sigma))]
         większych niż 1e-12 * sigma[1]
    jeśli q = 0:
        zwróć liść zerowy (rank = 0)
    zwróć liść (rank = q, U[:, 1:q], diag(sigma[1:q]) * Vt[1:q, :])
```

W implementacji indeksowanie tablic zaczyna się od zera, dlatego warunek
na $sigma_(r+1)$ odwołuje się do elementu o indeksie `r`.

= Implementacja

Funkcja `create_tree(matrix, rank, delta)` (oraz jej aliasy `compress`
i `compress_matrix`) sprawdza założenia wejściowe (skończona macierz kwadratowa
o rozmiarze będącym potęgą dwójki, $r >= 1$, $delta >= 0$) i zwraca obiekt
`CompressionNode`. Częściowy rozkład `truncated_svd` realizuje zrandomizowany
algorytm Halko–Martinssona–Troppa z nadpróbkowaniem (`oversampling = 8`)
i dwoma iteracjami potęgowymi (`n_iter = 2`) w złożoności $O(k^2 r)$, przechodząc
na dokładne SVD z NumPy dla małych bloków, gdzie rzutowanie nie daje zysku.

```python
def truncated_svd(block, target_rank, *, oversampling=8, n_iter=2):
    rows, cols = block.shape
    min_dim = min(rows, cols)
    k = min(target_rank, min_dim)
    subspace_dim = k + oversampling

    if subspace_dim * 2 >= min_dim:
        left, singular_values, right = np.linalg.svd(
            block, full_matrices=False
        )
        return left[:, :k], singular_values[:k], right[:k, :]

    rng = np.random.default_rng(0)
    omega = rng.standard_normal((cols, subspace_dim))
    q, _ = np.linalg.qr(block @ omega, mode="reduced")

    for _ in range(n_iter):
        q, _ = np.linalg.qr(block.T @ q, mode="reduced")
        q, _ = np.linalg.qr(block @ q, mode="reduced")

    projected = q.T @ block
    u_small, singular_values, right = np.linalg.svd(
        projected, full_matrices=False
    )
    left = q @ u_small
    return left[:, :k], singular_values[:k], right[:k, :]


def _create_tree(block, rank, delta):
    if not np.any(block):
        return CompressionNode(shape=block.shape, rank=0)

    rows, columns = block.shape
    min_dim = min(rows, columns)
    left, singular_values, right = truncated_svd(
        block, min(rank + 1, min_dim)
    )

    if min_dim <= rank or singular_values[rank] < delta:
        return _compress_leaf(block.shape, left, singular_values, right, rank)

    half_rows, half_columns = rows // 2, columns // 2
    children = (
        _create_tree(block[:half_rows, :half_columns], rank, delta),
        _create_tree(block[:half_rows, half_columns:], rank, delta),
        _create_tree(block[half_rows:, :half_columns], rank, delta),
        _create_tree(block[half_rows:, half_columns:], rank, delta),
    )
    return CompressionNode(shape=block.shape, children=children)
```

Pełne widmo kanałów na wykresach jest wyznaczane niezależnie od kompresji,
na oryginalnej macierzy kanału.

Pliki graficzne i zestawienie pełnych widm można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab3.generate_report_assets
```

= Wizualizacja drzewa i rekonstrukcja obrazu

Druga część implementacji (moduł `visualization.py` oraz skrypt
`run_experiments.py`) odpowiada za graficzną prezentację struktury
hierarchicznej macierzy, odtworzenie obrazu z drzewa oraz pomiar rozmiaru
kompresji w bajtach i błędu aproksymacji.

Rysowacz macierzy hierarchicznej (`draw_compressed_matrix`) przechodzi
rekurencyjnie po węzłach drzewa i dla każdego liścia rysuje prostokąt
odpowiadający jego współrzędnym w macierzy $512 times 512$. Każdy niezerowy
liść przedstawiany jest z ciemnymi paskami SVD wzdłuż lewej krawędzi ($U_q$)
i górnej krawędzi ($Sigma_q V_q^T$) o grubości proporcjonalnej do jego rangi
$q in {1, dots, r}$, natomiast bloki zerowe ($q = 0$) wyróżniono jasnoszarym
wypełnieniem.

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
    _ = max_rank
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

    for row0, col0, h, w, rank in leaves:
        x0, y0 = col0 * scale, row0 * scale
        x1, y1 = (col0 + w) * scale - 1, (row0 + h) * scale - 1
        block_px = min(w * scale, h * scale)

        if rank == 0:
            if block_px >= 3:
                draw.rectangle(
                    [x0, y0, x1, y1],
                    fill=(235, 235, 235),
                    outline=(140, 140, 140),
                    width=1,
                )
            else:
                draw.rectangle([x0, y0, x1, y1], fill=(220, 220, 220))
            continue

        if show_svd_strips and block_px >= 6:
            strip = min(max(1, rank * scale), max(1, block_px // 3))
            draw.rectangle([x0, y0, x0 + strip - 1, y1], fill=(25, 25, 25))
            draw.rectangle([x0, y0, x1, y0 + strip - 1], fill=(25, 25, 25))

        if block_px >= 3:
            draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=1)
        else:
            draw.rectangle([x0, y0, x1, y1], outline=(110, 110, 110), width=1)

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

Surowy obraz $512 times 512$ o 3 kanałach w formacie 8-bitowym (`uint8`, 1 B na
piksel i kanał) zajmuje dokładnie $3 times 512^2 times 1 "B" = 786\,432 "B"$
($768 "KiB"$). Po konwersji do macierzy zmiennoprzecinkowych podwójnej precyzji
(`float64`, 8 B na element) nieskompresowane dane wejściowe zajmują
$3 times 512^2 times 8 "B" = 6\,291\,456 "B"$ ($6\,144 "KiB"$).

W reprezentacji skompresowanej każdy niezerowy liść o wymiarach $h times w$
i randze $q$ przechowuje czynniki $U_q in RR^(h times q)$ oraz
$Sigma_q V_q^T in RR^(q times w)$ typu `float64`, co daje $8 q (h + w)$ bajtów
na liść; liście zerowe ($q = 0$) nie alokują czynników ($0 "B"$). W tabeli
podano rzeczywisty rozmiar zapisanych czynników w bajtach (bez narzutu wskaźników
struktury drzewa) oraz dwa współczynniki kompresji:
- *CR (f64)* — względem nieskompresowanych macierzy `float64` ($6\,291\,456 "B"$,
  równoważny stosunkowi liczby elementów macierzy $N^2$ do $sum q(h+w)$),
- *CR (u8)* — względem surowej bitmapy 8-bitowej `uint8` ($786\,432 "B"$).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 4.5pt,
    stroke: .5pt,
    align: (left, right, right, right, right, right),
    table.header(
      [Wariant], [Liście (zera)], [Rozmiar [B]], [CR (f64)], [CR (u8)], [PSNR (RGB)]
    ),
    [$r=1, delta=sigma_1$], [3 (0)], [24 576 B], [256.00$times$], [32.00$times$], [13.98 dB],
    [$r=1, delta=sigma_256$], [13 614 (882)], [1 236 464 B], [5.09$times$], [0.64$times$], [27.09 dB],
    [$r=1, delta=sigma_512$], [562 452 (3 694)], [9 606 144 B], [0.65$times$], [0.08$times$], [60.50 dB],
    [$r=4, delta=sigma_1$], [3 (0)], [98 304 B], [64.00$times$], [8.00$times$], [16.02 dB],
    [$r=4, delta=sigma_256$], [2 316 (30)], [2 356 032 B], [2.67$times$], [0.33$times$], [33.51 dB],
    [$r=4, delta=sigma_512$], [41 139 (311)], [9 829 440 B], [0.64$times$], [0.08$times$], [60.50 dB],
    [$r=1, delta=2500$ (własny)], [204 (1)], [186 368 B], [33.76$times$], [4.22$times$], [17.34 dB],
    [$r=2, delta=1200$ (własny)], [324 (3)], [472 064 B], [13.33$times$], [1.67$times$], [20.08 dB],
    [$r=4, delta=1000$ (własny)], [186 (2)], [733 184 B], [8.58$times$], [1.07$times$], [22.00 dB],
    [$r=6, delta=600$ (własny)], [231 (2)], [1 191 936 B], [5.28$times$], [0.66$times$], [25.16 dB],
  ),
  caption: [Porównanie liczby liści (w tym zerowych), rozmiaru czynników w bajtach, współczynników kompresji (wobec macierzy `float64` oraz bitmapy `uint8`) i jakości rekonstrukcji PSNR.],
)

== Najważniejsze obserwacje

1. *Skrajne wartości progowe z widma całej macierzy:* Ustawienie $delta = sigma_1$
   sprawia, że warunek $sigma_(r+1) < delta$ zachodzi już dla całej macierzy
   $512 times 512$ (ponieważ $sigma_1 >= sigma_2 >= dots$). W efekcie żaden
   kanał nie zostaje podzielony (po 1 liściu na kanał), co zmniejsza rozmiar
   do $24\,576 "B"$ dla $r=1$ ($32times$ mniej niż surowa bitmapa `uint8`), ale
   daje charakterystyczny wzór kraty ($"PSNR" = 13.98 "dB"$). Z kolei
   $delta = sigma_512$ ($approx 10^(-2)$) wymusza podział aż do najmniejszych
   bloków, przez co czynniki SVD zajmują ponad $9.6 "MB"$ ($"CR (f64)" < 1$).
   Skończona wartość $"PSNR" = 60.50 "dB"$ przy niemal bezstratnej kompresji
   macierzy wynika z kwantyzacji 8-bitowej konwersji przestrzeni barw
   $"RGB" -> "HSV" -> "RGB"$.
2. *Różnica między rozmiarem w bajtach a liczbą elementów:* Przechowywanie
   czynników SVD w arytmetyce `float64` (8 B) wprowadza $8$-krotny narzut
   względem jednobajtowych pikseli `uint8`. Dlatego warianty o bardzo dobrym
   współczynniku macierzowym (np. $r=4, delta=sigma_256$ z $"CR (f64)" = 2.67times$
   i $"PSNR" = 33.51 "dB"$) w bajtach są nadal większe od surowej bitmapy
   `uint8` ($2\,356\,032 "B"$ wobec $786\,432 "B"$). Realną oszczędność bajtów
   względem surowej bitmapy `uint8` osiągają warianty własne do $r=4, delta=1000$
   ($733\,184 "B"$, $"CR (u8)" = 1.07times$, redukcja $6.77\%$), a zmiana typu
   składowania czynników z `float64` na `float32` (4 B) zmniejszyłaby rozmiar
   wszystkich drzew dwukrotnie.
3. *Adaptacyjny podział w przestrzeni HSV i liście zerowe:* Na wykresach
   podziału blokowego dla parametrów pośrednich (np. $r=4, delta=1000$ lub
   $r=6, delta=600$) wyraźnie widać, że kanał nasycenia S oraz jednorodne
   obszary tła w kanale H pokrywane są dużymi blokami niskiego rzędu (oraz
   liśćmi zerowymi o zerowym koszcie pamięciowym), podczas gdy kanał jasności V
   zagęszcza podział wzdłuż krawędzi i szczegółów obrazu.

Wyniki można odtworzyć poleceniem:

```text
uv run python -m src.matrix_algorithms.lab3.run_experiments
```
